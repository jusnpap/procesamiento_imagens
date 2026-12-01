"""
RutaAccesible - Aplicación Interactiva en Streamlit.
Análisis Visual de Obstáculos en Aceras y Estimación de Ancho Libre Peatonal.
Carrera de Computación - 6to Semestre - Procesamiento Digital de Imágenes.
"""

import os
import io
import time
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import importlib
from PIL import Image

import src.config
import src.preprocessing
import src.detector_edges
import src.detector_color
import src.path_analyzer
import src.evaluation
import src.report_generator
import src.pavement_classifier
import src.groq_vision

importlib.reload(src.config)
importlib.reload(src.preprocessing)
importlib.reload(src.detector_edges)
importlib.reload(src.detector_color)
importlib.reload(src.path_analyzer)
importlib.reload(src.evaluation)
importlib.reload(src.report_generator)
importlib.reload(src.pavement_classifier)
importlib.reload(src.groq_vision)

from src.config import (
    AccessibilityNorms, PreprocessingDefaults,
    EdgeMethodDefaults, ColorMethodDefaults, COLORS_RGB
)
from src.preprocessing import (
    apply_noise_reduction, enhance_contrast,
    apply_roi_mask, get_default_perspective_points,
    apply_perspective_transform, inverse_perspective_transform,
    restore_image, estimate_sharpness
)
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer
from src.evaluation import MethodComparator
from src.report_generator import ObservationReportGenerator
from src.pavement_classifier import PavementClassifier, standardize_image
from src.groq_vision import analyze_image_with_groq, draw_groq_detections


@st.cache_data(show_spinner=False)
def get_groq_analysis(img_bytes: bytes) -> dict:
    """Ejecuta inferencia de visión multimodal con Groq Vision (Qwen 3.8-27B) con caché de sesión."""
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return analyze_image_with_groq(img)


@st.cache_data(show_spinner=False, max_entries=12)
def load_dataset_image(path: str, modified_ns: int) -> np.ndarray | None:
    """Lee y normaliza una imagen del dataset una vez por versión del archivo."""
    image = cv2.imread(path)
    if image is None:
        return None
    return standardize_image(image, max_dim=1280)[0]


@st.cache_data(show_spinner=False, max_entries=3)
def get_cached_edge_result(
    image: np.ndarray,
    roi_mask: np.ndarray,
    canny_low: int,
    canny_high: int,
    adaptive_block: int,
    adaptive_c: int,
    morph_ksize: int,
    min_area: int,
    filter_flush_covers: bool
) -> dict:
    detector = EdgeObstacleDetector(
        canny_low=canny_low,
        canny_high=canny_high,
        adaptive_block=adaptive_block,
        adaptive_c=adaptive_c,
        morph_ksize=morph_ksize,
        min_area=min_area,
        filter_flush_covers=filter_flush_covers
    )
    return detector.detect(image, roi_mask)


@st.cache_data(show_spinner=False, max_entries=3)
def get_cached_color_result(
    image: np.ndarray,
    roi_mask: np.ndarray,
    lab_tol_l: int,
    lab_tol_a: int,
    lab_tol_b: int,
    sat_min: int,
    morph_ksize: int,
    min_area: int,
    filter_flush_covers: bool,
    sample_pos: tuple[float, float] | None
) -> dict:
    detector = ColorRegionObstacleDetector(
        lab_tolerance_l=lab_tol_l,
        lab_tolerance_a=lab_tol_a,
        lab_tolerance_b=lab_tol_b,
        sat_min=sat_min,
        morph_ksize=morph_ksize,
        min_area=min_area,
        filter_flush_covers=filter_flush_covers
    )
    return detector.detect(image, roi_mask, sample_pos_pct=sample_pos)

# Configuración de página de Streamlit
st.set_page_config(
    page_title="RutaAccesible - Visión Artificial Peatonal",
    page_icon="🚶‍♂️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("RutaAccesible")
st.caption("Análisis de obstáculos y ancho libre de paso en aceras.")

# ----------------- BARRA LATERAL (CONFIGURACIÓN) -----------------
dataset_dir = os.path.join("data", "dataset_37_aceras")
dataset_photo_files = sorted(
    filename for filename in os.listdir(dataset_dir)
    if filename.lower().endswith((".jpg", ".jpeg", ".png"))
) if os.path.isdir(dataset_dir) else []

with st.sidebar:
    st.header("Configuración del análisis")

    # Selección de imagen
    source_choice = st.radio(
        "Origen de la imagen:",
        [
            f"Dataset Calibrado ({len(dataset_photo_files)} Fotografías Reales)",
            "Dataset de Prueba Sintético (5 Casos)",
            "Subir Imagen Propia"
        ],
        index=0
    )

    image_bgr = None
    image_name = ""
    image_is_standardized = False

    if source_choice.startswith("Dataset Calibrado"):
        cat_csv = os.path.join(dataset_dir, "catalogo_calibrado.csv")
        if os.path.exists(cat_csv):
            df_cat = pd.read_csv(cat_csv)
            dataset_options = {}
            for _, r in df_cat.iterrows():
                filename = str(r["filename"])
                sample_path = os.path.join(dataset_dir, filename)
                if os.path.isfile(sample_path):
                    label = f"{int(r['id']):02d}. {filename[:26]} ({str(r['profile_name'])[:22]})"
                    dataset_options[label] = sample_path
            if dataset_options:
                selected_ds = st.selectbox("Seleccione fotografía del dataset:", list(dataset_options.keys()), index=min(1, len(dataset_options) - 1))
                sample_path = dataset_options[selected_ds]
                image_bgr = load_dataset_image(sample_path, os.stat(sample_path).st_mtime_ns)
                image_is_standardized = image_bgr is not None
                image_name = selected_ds
            else:
                st.warning("El catálogo no contiene fotos disponibles. Regenera el catálogo del dataset.")
        else:
            if dataset_photo_files:
                selected_file = st.selectbox("Seleccione fotografía:", dataset_photo_files, index=0)
                sample_path = os.path.join(dataset_dir, selected_file)
                image_bgr = load_dataset_image(sample_path, os.stat(sample_path).st_mtime_ns)
                image_is_standardized = image_bgr is not None
                image_name = selected_file
            else:
                st.warning("No hay fotos en el dataset calibrado.")

    elif source_choice == "Dataset de Prueba Sintético (5 Casos)":
        sample_files = {
            "1. Acera Despejada (Accesible)": "data/samples/01_acera_despejada_accesible.jpg",
            "2. Poste Metálico en el Centro (Bloqueo)": "data/samples/02_acera_poste_bloqueo.jpg",
            "3. Baches y Desniveles Profundos (Precaución)": "data/samples/03_acera_baches_desnivel.jpg",
            "4. Residuos y Bolsas de Basura (Paso reducido)": "data/samples/04_acera_basura_escombros.jpg",
            "5. Sombras Complejas de Árboles (Desafío)": "data/samples/05_acera_sombras_complejas.jpg",
        }
        selected_sample = st.selectbox("Seleccione caso urbano:", list(sample_files.keys()), index=1)
        sample_path = sample_files[selected_sample]
        if os.path.exists(sample_path):
            image_bgr = load_dataset_image(sample_path, os.stat(sample_path).st_mtime_ns)
            image_is_standardized = image_bgr is not None
            image_name = selected_sample
    else:
        uploaded_file = st.file_uploader("Cargar fotografía de acera (JPG/PNG):", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            image_name = uploaded_file.name

    if image_bgr is not None and not image_is_standardized:
        image_bgr, scale_used = standardize_image(image_bgr, max_dim=1280)

    st.markdown("---")
    st.subheader("🛠️ Parámetros de Procesamiento")

    active_method = st.selectbox(
        "Método de Detección Activo:",
        [
            "Método 1: Bordes y Gradientes (Canny + Adaptativo)",
            "Método 2: Colorimetría y Regiones (CIE L*a*b* + HSV)",
            "Ensamble (Fusión Lógica OR de Ambos Métodos)"
        ],
        index=0
    )

    with st.expander("Filtros Espaciales y Preprocesamiento"):
        filter_type = st.selectbox("Filtro de Ruido:", ["Bilateral (Bordes nítidos)", "Gaussiano", "Mediana"], index=0)
        use_clahe = st.checkbox("Realce de Contraste CLAHE (sombras)", value=True)
        roi_mode = st.selectbox(
            "Ubicación y Delimitación de la Acera (ROI):",
            [
                "Auto-Detección Geométrica (Adaptativa)",
                "👈 Acera Lateral Izquierda (Vereda a la izquierda, Calzada a la derecha)",
                "🚶 Acera Central (Paso peatonal centrado)",
                "👉 Acera Lateral Derecha (Vereda a la derecha, Calzada a la izquierda)",
                "Personalizado (Ajuste Manual de Márgenes)",
                "Desactivar ROI (Analizar Toda la Imagen)"
            ],
            index=0,
            help="El modo automático usa la misma geometría con o sin IA. Para fijar el lado, selecciona izquierda, centro o derecha."
        )
        custom_polygon = None
        if roi_mode.startswith("Personalizado"):
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                marg_left = st.slider("Margen Izquierdo (Bordillo/Calle) %:", 5, 45, 18, 1)
                marg_top = st.slider("Límite Superior (Horizonte) %:", 30, 70, 52, 2)
            with col_m2:
                marg_right = st.slider("Margen Derecho (Pared/Reja) %:", 55, 95, 82, 1)
                fuga_width = st.slider("Ancho en Fuga %:", 5, 40, 16, 1)

    # 🤖 Copiloto IA (Groq Vision) y Diagnóstico Automático
    groq_diag = None
    if image_bgr is not None:
        try:
            _, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with st.spinner("🤖 Groq Vision analizando calidad y obstáculos..."):
                groq_diag = get_groq_analysis(buf.tobytes())
        except Exception:
            groq_diag = None

    cur_sharpness = estimate_sharpness(image_bgr) if image_bgr is not None else 120.0

    # Diagnóstico automático de desenfoque por IA
    ai_blurry = False
    ai_psf = "gaussian"
    ai_reason = "Imagen nítida"
    if groq_diag and groq_diag.get("success"):
        ai_blurry = bool(groq_diag.get("borrosa", False))
        tipo_blur = str(groq_diag.get("tipo_desenfoque", "optico")).lower()
        ai_psf = "motion" if "movimiento" in tipo_blur else "gaussian"
        ai_reason = f"Desenfoque {tipo_blur.capitalize()} diagnosticado por Groq Vision"
    else:
        ai_blurry = cur_sharpness < 100.0
        ai_reason = f"Nitidez Laplaciana baja ({cur_sharpness:.1f} < 100)"

    st.markdown("### 🤖 Copiloto Inteligente")
    auto_ai_mode = st.toggle(
        "⚡ Auto-Restauración y Clasificación IA",
        value=True,
        help="Groq Vision diagnostica automáticamente la calidad de imagen, activa la restauración PDI óptima y clasifica semánticamente los obstáculos (bolardos, postes, baches, mesas)."
    )

    restoration_method = "wiener"
    psf_type = "gaussian"
    psf_ksize = 5
    wiener_K = 0.08
    motion_angle = 0.0

    if auto_ai_mode:
        enable_restoration = ai_blurry
        psf_type = ai_psf
        psf_ksize = 5 if psf_type == "gaussian" else 9
        wiener_K = 0.08
        if ai_blurry:
            st.success(f"✨ **Auto-Restauración PDI Activa:** {ai_reason} → Filtro de Wiener ({'Gaussiano' if psf_type == 'gaussian' else 'Movimiento'}) aplicado automáticamente.")
        else:
            st.caption("✅ **Imagen Nítida:** Calidad óptima, no requiere restauración de bordes.")
    else:
        with st.expander("🔬 Ajustes Manuales de Restauración PDI", expanded=True):
            enable_restoration = st.checkbox("Activar Restauración Manual", value=ai_blurry)
            r_tech = st.selectbox("Técnica de Restauración:", ["Filtro de Wiener (MMSE - Slide 15)", "Filtro Inverso (Inestable - Slide 13)"], index=0)
            restoration_method = "wiener" if "Wiener" in r_tech else "inverse"
            deg_choice = st.selectbox("Modelo de Degradación h(x,y):", ["Desenfoque Óptico / Gaussiano (Fuera de Foco)", "Desenfoque por Movimiento (Motion Blur)"], index=0 if psf_type == "gaussian" else 1)
            psf_type = "motion" if "Movimiento" in deg_choice else "gaussian"
            c_r1, c_r2 = st.columns(2)
            with c_r1:
                psf_ksize = st.slider("Tamaño PSF h(x,y):", 3, 21, 5, 2)
                wiener_K = st.slider("Constante K de Wiener:", 0.02, 0.30, 0.08, 0.01)
            with c_r2:
                if psf_type == "motion":
                    motion_angle = st.slider("Ángulo de Movimiento (°):", 0, 180, 0, 5)

    with st.expander("Parámetros Método 1 (Bordes)"):
        canny_low = st.slider("Canny Umbral Inferior:", 10, 150, EdgeMethodDefaults.CANNY_LOW_THRESH, 5)
        canny_high = st.slider("Canny Umbral Superior:", 50, 300, EdgeMethodDefaults.CANNY_HIGH_THRESH, 5)
        adapt_block = st.slider("Bloque Adaptativo:", 3, 35, EdgeMethodDefaults.ADAPTIVE_BLOCK_SIZE, 2)
        adapt_c = st.slider("Constante C Adaptativa:", 1, 15, EdgeMethodDefaults.ADAPTIVE_C, 1)
        morph_ksize_1 = st.slider("Kernel Morfológico M1:", 3, 11, EdgeMethodDefaults.MORPH_KERNEL_SIZE, 2)
        min_area_1 = st.slider("Área Mínima de Obstáculo M1 (px):", 100, 2000, EdgeMethodDefaults.MIN_CONTOUR_AREA, 50)
        filter_flush_covers = st.checkbox(
            "Filtrar Tapas de Registro a Nivel (Transitables)",
            value=False,
            help="Distingue tapas de alcantarilla o registros que van al mismo nivel que la acera y las clasifica como transitables en lugar de obstáculos."
        )

    with st.expander("Parámetros Método 2 (Color)"):
        sample_mode = st.selectbox(
            "Muestreo de Referencia de Acera:",
            ["Automático Inteligente (Detectar zona transitable)", "Manual (Ajustar ubicación X / Y)"],
            index=0
        )
        sample_pos = None
        if sample_mode.startswith("Manual"):
            samp_x = st.slider("Posición Horizontal de Muestra (X %):", 10, 90, 70, 5)
            samp_y = st.slider("Posición Vertical de Muestra (Y %):", 50, 95, 85, 5)
            sample_pos = (samp_x / 100.0, samp_y / 100.0)

        lab_tol_l = st.slider("Tolerancia L* (Luminancia):", 10, 80, ColorMethodDefaults.LAB_L_TOLERANCE, 5)
        lab_tol_a = st.slider("Tolerancia a* (Verde-Rojo):", 5, 50, ColorMethodDefaults.LAB_A_TOLERANCE, 5)
        lab_tol_b = st.slider("Tolerancia b* (Azul-Amarillo):", 5, 50, ColorMethodDefaults.LAB_B_TOLERANCE, 5)
        sat_min = st.slider("Saturación Mínima HSV:", 20, 150, ColorMethodDefaults.HSV_SAT_MIN_OBSTACLE, 5)
        morph_ksize_2 = st.slider("Kernel Morfológico M2:", 3, 11, ColorMethodDefaults.MORPH_KERNEL_SIZE, 2)
        min_area_2 = st.slider("Área Mínima M2 (px):", 100, 2000, ColorMethodDefaults.MIN_CONTOUR_AREA, 50)

    with st.expander("Normativa de Accesibilidad (INEN 2243)"):
        sidewalk_nominal_w = st.number_input("Ancho de Referencia Acera (m):", 1.0, 4.0, AccessibilityNorms.STANDARD_SIDEWALK_WIDTH, 0.1)
        min_clear_norm = st.number_input("Ancho Mínimo Silla de Ruedas (m):", 0.70, 1.50, AccessibilityNorms.MIN_CLEAR_WIDTH_METERS, 0.05)


if image_bgr is None:
    st.info("👋 Por favor seleccione una imagen de prueba o cargue una fotografía para iniciar.")
    st.stop()


# ----------------- PROCESAMIENTO CENTRAL -----------------
h_orig, w_orig = image_bgr.shape[:2]

# 0. Restauración de imagen degradada (Modelo del Sistema: g = f*h + η)
restoration_info = None
image_unrestored = None
if enable_restoration:
    image_unrestored = image_bgr.copy()
    image_bgr, psf_used, restoration_info = restore_image(
        image_bgr,
        method=restoration_method,
        psf_type=psf_type,
        ksize=psf_ksize,
        K=wiener_K,
        angle=motion_angle
    )

# 1. Definir ROI de la acera según orientación detectada o seleccionada
if roi_mode.startswith("Auto-Detección") or roi_mode.startswith("Automático"):
    if source_choice == "Dataset de Prueba Sintético (5 Casos)":
        _, roi_mask = apply_roi_mask(image_bgr, mode="center")
    else:
        _, roi_mask = apply_roi_mask(image_bgr, mode="adaptive")
elif "Izquierda" in roi_mode:
    _, roi_mask = apply_roi_mask(image_bgr, mode="left")
elif "Derecha" in roi_mode:
    _, roi_mask = apply_roi_mask(image_bgr, mode="right")
elif "Central" in roi_mode or "Trapecio" in roi_mode:
    _, roi_mask = apply_roi_mask(image_bgr, mode="center")
elif roi_mode.startswith("Personalizado"):
    h_i, w_i = image_bgr.shape[:2]
    cx = int(w_i * 0.50)
    hw = int(w_i * (fuga_width / 200.0))
    pts_custom = np.array([
        [int(w_i * (marg_left / 100.0)), h_i],
        [int(w_i * (marg_right / 100.0)), h_i],
        [min(w_i - 10, cx + hw), int(h_i * (marg_top / 100.0))],
        [max(10, cx - hw), int(h_i * (marg_top / 100.0))]
    ], dtype=np.int32)
    _, roi_mask = apply_roi_mask(image_bgr, polygon=pts_custom)
else:
    roi_mask = np.ones((h_orig, w_orig), dtype=np.uint8) * 255

# 2. Ejecutar detectores con caché independiente por método
res_edge = get_cached_edge_result(
    image_bgr,
    roi_mask,
    canny_low=canny_low,
    canny_high=canny_high,
    adaptive_block=adapt_block,
    adaptive_c=adapt_c,
    morph_ksize=morph_ksize_1,
    min_area=min_area_1,
    filter_flush_covers=filter_flush_covers
)
res_color = get_cached_color_result(
    image_bgr,
    roi_mask,
    lab_tol_l=lab_tol_l,
    lab_tol_a=lab_tol_a,
    lab_tol_b=lab_tol_b,
    sat_min=sat_min,
    morph_ksize=morph_ksize_2,
    min_area=min_area_2,
    filter_flush_covers=filter_flush_covers,
    sample_pos=sample_pos
)

# Selección del resultado según el método activo
if active_method.startswith("Método 1"):
    active_res = res_edge
    active_mask = res_edge["obstacle_mask"]
elif active_method.startswith("Método 2"):
    active_res = res_color
    active_mask = res_color["obstacle_mask"]
else:  # Ensamble OR
    active_mask = cv2.bitwise_or(res_edge["obstacle_mask"], res_color["obstacle_mask"])
    # Generar anotaciones combinadas con clasificación geométrica
    annotated_ensemble = image_bgr.copy()
    gray_img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h_ens, w_ens = image_bgr.shape[:2]
    contours_ens, _ = cv2.findContours(active_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obs_list = []
    for cnt in contours_ens:
        area = cv2.contourArea(cnt)
        if area >= min_area_1:
            x, y, bw, bh = cv2.boundingRect(cnt)
            info = src.config.classify_obstacle(cnt, (x, y, bw, bh), (h_ens, w_ens), gray_image=gray_img, color_image=image_bgr)
            cx, cy = info["centroid"]

            cv2.rectangle(annotated_ensemble, (x, y), (x + bw, y + bh), src.config.COLORS_BGR["OBSTACLE_BOX"], 2)
            cv2.drawContours(annotated_ensemble, [cnt], -1, src.config.COLORS_BGR["CONTOUR"], 2)
            cv2.circle(annotated_ensemble, (cx, cy), 4, (0, 255, 255), -1)

            label = f"#{len(obs_list) + 1} {info['short_type']}"
            src.config.draw_obstacle_tag(annotated_ensemble, (x, y, bw, bh), label, color_bgr=src.config.COLORS_BGR["OBSTACLE_BOX"])

            obs_list.append({
                "id": len(obs_list) + 1,
                "bbox": (x, y, bw, bh),
                "area": area,
                "type": info["type"],
                "short_type": info["short_type"],
                "description": info["description"],
                "location": info["location"],
                "approx_size_cm": info["approx_size_cm"],
                "approx_w_cm": info["approx_w_cm"],
                "approx_h_cm": info["approx_h_cm"],
                "aspect_ratio": info["aspect_ratio"],
                "centroid": (cx, cy),
                "contour": cnt
            })

    active_res = {
        "method": "Ensamble (Fusión OR: Bordes + Colorimetría)",
        "obstacles": obs_list,
        "obstacle_count": len(obs_list),
        "obstacle_mask": active_mask,
        "annotated_image": annotated_ensemble,
        "elapsed_ms": round(res_edge["elapsed_ms"] + res_color["elapsed_ms"], 2)
    }

# 4. Analizar Corredor y Ancho Libre
path_analyzer = SidewalkPathAnalyzer(
    sidewalk_width_meters=sidewalk_nominal_w,
    min_clear_meters=min_clear_norm
)
path_res = path_analyzer.analyze(
    image_bgr,
    active_mask,
    roi_mask,
    obstacles=active_res.get("obstacles", [])
)

# 5. Generar Ficha Técnica
report_data = {
    "status": path_res["status"],
    "status_text": path_res["status_text"],
    "min_clear_meters": path_res["min_clear_meters"],
    "min_clear_ratio": path_res["min_clear_ratio"],
    "obstacle_count": active_res["obstacle_count"],
    "method_name": active_res["method"],
    "elapsed_ms": active_res["elapsed_ms"],
    "obstacles": active_res["obstacles"],
    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
}

composite_image = ObservationReportGenerator.generate_composite_image(
    original_bgr=image_bgr,
    detection_bgr=active_res["annotated_image"],
    corridor_bgr=path_res["corridor_overlay"],
    mask_bgr=active_mask,
    report_data=report_data
)

# ----------------- PESTAÑAS PRINCIPALES -----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Análisis",
    "Comparación",
    "Perspectiva",
    "Informe",
    "Fundamentos"
])

# ----------------- TAB 1: ANÁLISIS EN VIVO -----------------
with tab1:
    st.subheader(f"Caso en análisis: {image_name}")
    semantic_detections = groq_diag.get("detecciones", []) if groq_diag and groq_diag.get("success") else []
    ai_objects = [item.get("tipo", "") for item in semantic_detections]
    if not ai_objects and groq_diag and groq_diag.get("success"):
        ai_objects = groq_diag.get("obstaculos", [])
    ai_objects = list(dict.fromkeys(str(item).strip() for item in ai_objects if str(item).strip()))

    # Banner de Estado Superior
    col_status_1, col_status_2, col_status_3, col_status_4, col_status_5 = st.columns([1.3, 1, 1, 1.3, 0.9])

    with col_status_1:
        st.write("**Dictamen asistido**")
        if path_res["status"] == "ACCESIBLE":
            st.success("ACCESIBLE")
        elif path_res["status"] == "PRECAUCION":
            st.warning("PRECAUCIÓN")
        else:
            st.error("BLOQUEADO")

    with col_status_2:
        st.metric("Ancho Mínimo de Paso", f"{path_res['min_clear_meters']} m", delta=f"{round((path_res['min_clear_meters'] - min_clear_norm), 2)} m vs norma")

    with col_status_3:
        st.metric("Obstáculos Detectados", f"{active_res['obstacle_count']} elementos")

    with col_status_4:
        st.metric("Objetos reconocidos por IA", len(ai_objects))
        st.caption(", ".join(ai_objects) if ai_objects else "Sin objetos identificados")

    with col_status_5:
        st.metric("Latencia PDI", f"{active_res['elapsed_ms']} ms")

    # Tarjeta de Diagnóstico Inteligente Groq Vision (Qwen 3.8-27B Multimodal)
    if groq_diag and groq_diag.get("success"):
        ai_blur_text = "⚠️ Desenfoque Óptico detectado → Restauración Wiener aplicada automáticamente" if groq_diag.get("borrosa") and str(groq_diag.get("tipo_desenfoque")).lower() == "optico" else ("⚠️ Desenfoque de Movimiento detectado → Restauración Wiener aplicada" if groq_diag.get("borrosa") else "✅ Imagen nítida (sin desenfoque crítico)")
        st.info(
            f"**Reconocimiento visual con IA:** {', '.join(ai_objects) if ai_objects else 'No se identificaron objetos.'}  \n"
            f"**Calidad:** {ai_blur_text}  \n"
            f"**Entorno:** {groq_diag.get('resumen', '')}  \n"
            f"**Tiempo de IA:** {groq_diag.get('elapsed_ms', 0)} ms"
        )
        if semantic_detections:
            with st.expander("Ver ubicación aproximada de cada objeto reconocido"):
                semantic_image = draw_groq_detections(image_bgr, semantic_detections)
                st.image(cv2.cvtColor(semantic_image, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.caption("Las cajas y su confianza son estimaciones de la IA; revísalas visualmente. La máscara PDI es un análisis separado.")

    # Perfil Estadístico del Pavimento calibrado con las imágenes disponibles.
    classifier = PavementClassifier()
    pavement_prof = res_color.get("pavement_profile", {})
    mean_lab = pavement_prof.get("mean_lab", [128, 128, 128])
    ref_sat = pavement_prof.get("ref_sat", 50)
    pavement_info = classifier.classify(mean_lab, ref_sat)

    st.info(
        f"🎯 **Perfil de Pavimento Identificado (Modelo Entrenado):** "
        f"**{pavement_info['profile_name']}** (Confianza: {pavement_info['confidence_pct']}%)  \n"
        f"• **Firma Cromática:** $L^* = {mean_lab[0]}$, $a^* = {mean_lab[1]}$, $b^* = {mean_lab[2]}$ | Saturación HSV: ${ref_sat}$  \n"
        f"• **Tolerancias Óptimas Calibradas:** $\\Delta L = {pavement_info['calibrated_params']['lab_tol_l']}$, "
        f"$\\Delta a = {pavement_info['calibrated_params']['lab_tol_a']}$, "
        f"$\\Delta b = {pavement_info['calibrated_params']['lab_tol_b']}$ | "
        f"Canny: $({pavement_info['calibrated_params']['canny_low']}, {pavement_info['calibrated_params']['canny_high']})$"
    )

    if restoration_info is not None:
        st.success(
            f"🔬 **Restauración por Modelo del Sistema Aplicada ({restoration_info['method']}):**  \n"
            f"• Degradación compensada: **{restoration_info['psf_type']}** (PSF $h(x,y)$ de {restoration_info['ksize']}x{restoration_info['ksize']} px, $K={restoration_info['K']}$)  \n"
            f"• Nitidez de entrada: **{restoration_info['sharpness_before']}** $\\to$ Nitidez restaurada: **{restoration_info['sharpness_after']}** "
            f"(**+{restoration_info['improvement_pct']}%** de nitidez recuperada) | Cómputo FFT 2D: {restoration_info['elapsed_ms']} ms"
        )
        with st.expander("🖼️ Ver Comparativa: Imagen Degradada vs. Restaurada (Filtro de Wiener)"):
            c_deg1, c_deg2 = st.columns(2)
            with c_deg1:
                st.markdown("**Imagen de Entrada (Degradada / Borrosa)**")
                st.image(cv2.cvtColor(image_unrestored, cv2.COLOR_BGR2RGB), use_container_width=True)
            with c_deg2:
                st.markdown(f"**Imagen Restaurada ({restoration_info['method']})**")
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.markdown("---")

    # Galería de 4 Cuadrantes
    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        st.markdown("**1. Imagen Original**")
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    with row1_c2:
        st.markdown("**2. Máscara Binaria de Segmentación**")
        st.image(active_mask, use_container_width=True, clamp=True)
        if np.count_nonzero(active_mask) == 0:
            st.caption("🟢 **Vía 100% Despejada:** 0 obstáculos en el corredor. En PDI la máscara negra (valores en 0) indica que no hay barreras físicas.")

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        st.markdown(f"**3. Zonas Anotadas ({active_res['method'].split(':')[0]})**")
        st.image(cv2.cvtColor(active_res["annotated_image"], cv2.COLOR_BGR2RGB), use_container_width=True)
        if active_res["obstacle_count"] == 0:
            if groq_diag and groq_diag.get("success") and groq_diag.get("obstaculos"):
                st.caption(f"💡 La IA identificó {', '.join(groq_diag.get('obstaculos'))} en los laterales de la escena, pero el corredor peatonal central está libre de obstáculos.")
            else:
                st.caption("ℹ️ No hay obstáculos detectados dentro del área analizada (acera/calzada libre).")

    with row2_c2:
        st.markdown("**4. Corredor Transitable y Cuello de Botella**")
        st.image(cv2.cvtColor(path_res["corridor_overlay"], cv2.COLOR_BGR2RGB), use_container_width=True)
        st.caption(f"🛣️ **{path_res['status']}:** Ancho libre {path_res['min_clear_meters']} m. (Haz scroll hacia abajo para ver el corredor verde trazado sobre el pavimento).")

    # Gráfico del perfil de ancho libre
    st.markdown("#### 📊 Perfil de Ancho Libre Peatonal a lo Largo de la Acera")
    df_profile = pd.DataFrame({
        "Distancia en Y (Píxeles)": path_res["scan_ys"],
        "Ancho Libre Estimado (metros)": path_res["clear_meters"],
        "Umbral Mínimo INEN (0.90 m)": [min_clear_norm] * len(path_res["scan_ys"])
    })
    st.line_chart(df_profile.set_index("Distancia en Y (Píxeles)"))


# ----------------- TAB 2: EVALUACIÓN EXPERIMENTAL -----------------
with tab2:
    st.subheader("🔬 Comparación Experimental Cuantitativa (Método 1 vs Método 2)")
    st.markdown(
        """
        Para cumplir con la rúbrica de evaluación (*"Comparación de al menos dos técnicas o configuraciones, 
        con métricas apropiadas, resultados visuales y análisis de errores"*), se contrastan:
        - **Método 1:** Bordes y Geometría (Canny + Umbralización Adaptativa + Morfología).
        - **Método 2:** Colorimetría y Regiones (Espacio CIE L*a*b* + HSV + Segmentación Suelo vs Anomalías).
        """
    )

    comparison = MethodComparator.compare(res_edge, res_color, roi_mask)

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        st.metric("Índice Jaccard / IoU", f"{comparison['iou']:.4f}", help="Intersección sobre Unión entre ambas máscaras")
    with col_m2:
        st.metric("Coeficiente Dice (F1 Espacial)", f"{comparison['dice_coefficient']:.4f}", help="2*|A ∩ B| / (|A| + |B|)")
    with col_m3:
        st.metric("Diferencia de Latencia", f"{abs(comparison['method1_time_ms'] - comparison['method2_time_ms']):.1f} ms")

    # Tabla comparativa de métricas
    st.markdown("#### 📋 Matriz Comparativa de Desempeño")
    df_metrics = pd.DataFrame({
        "Criterio / Métrica": [
            "Técnica Base",
            "Tiempo de Cómputo (ms)",
            "Obstáculos Detectados",
            "Área Total Obstruida (px²)",
            "Porcentaje de Acera Obstruido (%)",
            "Robustez ante Sombras",
            "Sensibilidad a Textura Granular"
        ],
        "Método 1 (Bordes y Gradientes)": [
            "Canny + Sobel + Adaptativo",
            f"{comparison['method1_time_ms']} ms",
            comparison["method1_obstacles"],
            f"{comparison['method1_area_px']:,}",
            f"{comparison['method1_area_ratio_pct']}%",
            "Alta (Inmune a cambios cromáticos leves)",
            "Media (Requiere filtro bilateral)"
        ],
        "Método 2 (Colorimetría y Región)": [
            "CIE L*a*b* + HSV",
            f"{comparison['method2_time_ms']} ms",
            comparison["method2_obstacles"],
            f"{comparison['method2_area_px']:,}",
            f"{comparison['method2_area_ratio_pct']}%",
            "Sensible a sombras intensas",
            "Alta precisión en objetos de color vivo"
        ]
    })
    st.table(df_metrics)

    # Visualización lado a lado de máscaras y discrepancia
    st.markdown("#### 🗺️ Mapa de Discrepancia Cromática")
    st.caption("🟢 **Verde:** Ambos métodos coinciden en obstáculo | 🔵 **Azul:** Detectado solo por Método 1 | 🔴 **Rojo:** Detectado solo por Método 2")
    
    col_c1, col_c2, col_c3 = st.columns(3)
    with col_c1:
        st.markdown("**Máscara Método 1 (Bordes)**")
        st.image(res_edge["obstacle_mask"], use_container_width=True, clamp=True)
    with col_c2:
        st.markdown("**Máscara Método 2 (Color)**")
        st.image(res_color["obstacle_mask"], use_container_width=True, clamp=True)
    with col_c3:
        st.markdown("**Mapa de Discrepancia**")
        st.image(cv2.cvtColor(comparison["discrepancy_map"], cv2.COLOR_BGR2RGB), use_container_width=True)

    # Benchmark global del dataset calibrado actual.
    st.markdown("---")
    st.markdown("#### 📊 Benchmark Global del Dataset Calibrado")
    cat_csv_path = "data/dataset_37_aceras/catalogo_calibrado.csv"
    if os.path.exists(cat_csv_path):
        df_bench = pd.read_csv(cat_csv_path)
        col_b1, col_b2, col_b3, col_b4 = st.columns(4)
        with col_b1:
            st.metric("Total Muestras", f"{len(df_bench)} fotos")
        with col_b2:
            st.metric("Latencia Promedio", f"{df_bench['latency_ms'].mean():.1f} ms")
        with col_b3:
            st.metric("Muestras Bloqueadas", f"{np.sum(df_bench['ens_status'] == 'BLOQUEADO')}")
        with col_b4:
            st.metric("Clusters Cromáticos", "4 Perfiles")

        with st.expander(f"Ver Catálogo Completo de Métricas del Dataset ({len(df_bench)} Fotografías)"):
            st.dataframe(df_bench[[
                "id", "filename", "profile_name", "confidence_pct",
                "m1_obs", "m2_obs", "m1_meters", "m2_meters", "ens_meters", "ens_status", "latency_ms"
            ]], use_container_width=True)


# ----------------- TAB 3: CORRECCIÓN DE PERSPECTIVA -----------------
with tab3:
    st.subheader("📐 Corrección de Perspectiva (Bird's Eye View / Homografía)")
    st.markdown(
        """
        En visión artificial para movilidad urbana, las fotografías sufren de **distorsión proyectiva**: 
        los objetos lejanos lucen más pequeños y las líneas paralelas de la acera convergen hacia el punto de fuga.
        Mediante una **transformación homográfica proyectiva** $\\mathbf{H}$, transformamos la acera en una vista cenital ortogonal.
        """
    )

    src_pts, dst_pts, out_size = get_default_perspective_points(h_orig, w_orig)
    warped_view, H_matrix = apply_perspective_transform(image_bgr, src_pts, dst_pts, out_size)

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("**Perspectiva Original con Trapecio Peatonal**")
        poly_vis = image_bgr.copy()
        cv2.polylines(poly_vis, [src_pts.astype(np.int32)], True, (0, 255, 255), 3)
        st.image(cv2.cvtColor(poly_vis, cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_p2:
        st.markdown("**Vista Cenital Ortogonal ('Bird's Eye View')**")
        st.image(cv2.cvtColor(warped_view, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.markdown("#### Matriz de Homografía Calculada $H_{3 \\times 3}$:")
    st.code(str(H_matrix), language="python")


# ----------------- TAB 4: FICHA TÉCNICA DE OBSERVACIÓN -----------------
with tab4:
    st.subheader("📑 Ficha Técnica de Observación para Revisión Humana")
    st.markdown(
        """
        *Requisito docente:* Generar un reporte formal con zonas sospechosas y advertencia explícita 
        de que la herramienta es asistencial y no sustituye la inspección humana.
        """
    )

    # Botones de Descarga
    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        # Buffer de imagen compuesta PNG
        is_success, buffer_img = cv2.imencode(".png", composite_image)
        if is_success:
            st.download_button(
                label="📥 Descargar Ficha Mosaico 4-Vistas (PNG)",
                data=buffer_img.tobytes(),
                file_name=f"RutaAccesible_Ficha_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png"
            )

    with col_dl2:
        md_report = ObservationReportGenerator.generate_markdown_report(report_data)
        st.download_button(
            label="📄 Descargar Informe Técnico Completo (Markdown)",
            data=md_report,
            file_name=f"RutaAccesible_Reporte_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown"
        )

    # 📋 Inventario y Descripción Detallada de Obstáculos (Requisito de Informe)
    st.markdown("### 📋 Inventario y Descripción Detallada de Obstáculos Detectados")
    obstacles = active_res.get("obstacles", [])
    if obstacles:
        obs_rows = []
        for o in obstacles:
            x, y, bw, bh = o.get("bbox", (0, 0, 0, 0))
            area_val = int(o.get("area", bw * bh))
            sev = "🔴 Crítica (Bloqueo Severo)" if area_val > 1500 else ("🟡 Moderada (Paso Reducido)" if area_val > 300 else "🟢 Leve (Maniobrable)")
            obs_rows.append({
                "#": f"#{o.get('id', 1)}",
                "Tipo de Obstáculo": o.get("type", "Obstáculo"),
                "Descripción Técnica": o.get("description", "Elemento físico sobre superficie de acera"),
                "Ubicación en Acera": o.get("location", "Lateral"),
                "Tamaño Aprox (cm)": o.get("approx_size_cm", f"{bw} × {bh} px"),
                "Dimensiones (px)": f"{bw} × {bh} px",
                "Área (px²)": f"{area_val:,}",
                "Severidad INEN 2243": sev
            })
        df_obs_table = pd.DataFrame(obs_rows)
        st.dataframe(df_obs_table, use_container_width=True, hide_index=True)
    else:
        st.success("✅ **Vía Completamente Accesible:** 0 obstáculos físicos detectados en la franja peatonal analizada.")

    st.markdown("---")
    st.markdown("#### 🖼️ Mosaico Gráfico de Observación Multipanel (4 Vistas)")
    st.image(cv2.cvtColor(composite_image, cv2.COLOR_BGR2RGB), use_container_width=True)

    with st.expander("Ver Texto del Informe Técnico Generado (Markdown)"):
        st.markdown(md_report)


# ----------------- TAB 5: FUNDAMENTOS Y TESIS -----------------
with tab5:
    st.subheader("📚 Fundamentos Matemáticos y Formulación de Proyecto de Titulación")

    st.markdown(r"""
    ### 1. Fundamentos Matemáticos del Procesamiento Digital de Imágenes
    
    #### A. Transformación Proyectiva (Homografía)
    La relación entre un punto en la imagen oblicua $(x, y)$ y el plano cenital $(x', y')$ se modela mediante:
    $$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} \sim \mathbf{H} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & h_{33} \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$
    
    #### B. Filtro Bilateral Espacio-Rango
    A diferencia del filtro Gaussiano estándar, el filtro bilateral combina proximidad espacial y similitud fotométrica para suavizar el concreto sin degradar los bordes de los obstáculos:
    $$I^{\text{filtered}}(p) = \frac{1}{W_p} \sum_{q \in \Omega} I(q) \cdot \exp\left(-\frac{\|p-q\|^2}{2\sigma_s^2}\right) \cdot \exp\left(-\frac{\|I(p)-I(q)\|^2}{2\sigma_r^2}\right)$$
    
    #### C. Operadores Morfológicos
    Para sellar discontinuidades en los contornos de postes o grietas:
    - **Clausura (Closing):** $A \bullet B = (A \oplus B) \ominus B$
    - **Apertura (Opening):** $A \circ B = (A \ominus B) \oplus B$

    #### D. Modelo de Degradación y Restauración del Sistema (Msc. Vantroy Jiménez)
    Cuando las fotografías peatonales presentan desenfoque por movimiento (*motion blur*) o fuera de foco, se modela el sistema físico de adquisición como:
    $$g(x,y) = f(x,y) * h(x,y) + \eta(x,y) \iff G(u,v) = F(u,v) \cdot H(u,v) + N(u,v)$$
    donde $h(x,y)$ es la Función de Dispersión de Punto (PSF) y $\eta(x,y)$ es el ruido aditivo de los sensores.

    - **Filtro Inverso (Slide 13):**
      $$\hat{F}(u,v) = \frac{G(u,v)}{H(u,v)} = F(u,v) + \frac{N(u,v)}{H(u,v)}$$
      *Limitación:* Es inestable; cuando $H(u,v) \to 0$ a frecuencias altas, amplifica masivamente el ruido.

    - **Filtro de Wiener (Mínimo Error Cuadrático Medio - MMSE, Slide 15):**
      $$W(u,v) = \frac{H^*(u,v)}{|H(u,v)|^2 + K}$$
      donde $K = \frac{S_\eta(u,v)}{S_f(u,v)}$ es la relación inversa de señal a ruido (SNR). Permite recuperar la nitidez del pavimento y bordes sin generar artefactos de ruido incontrolado.

    - **Matriz Comparativa: Suavizado vs. Restauración (Slide 18):**
      | Característica | Suavizado (Filtro Espacial) | Restauración (Modelo del Sistema) |
      | :--- | :--- | :--- |
      | **Objetivo** | Reducir variaciones locales y ruido | Estimar la imagen original no degradada $f(x,y)$ |
      | **Modelo de degradación** | No requiere conocerlo (heurístico) | Modela explícitamente $h(x,y)$ y la estadística del ruido |
      | **Técnicas** | Promedio, Gaussiano, Mediana, Bilateral | Wiener, Filtro Inverso, Regularización de Tikhonov |
      | **Resultado** | Imagen más uniforme | Recuperación de bordes y nitidez estructural |
      | **Dificultad** | Básica a intermedia | Intermedia a avanzada (Fourier 2D) |

    ---

    ### 2. Propuesta de Pregunta de Investigación para Titulación / Tesis
    > **Pregunta de Investigación:**  
    > *¿En qué medida la combinación de visión clásica por corrección homográfica y segmentación en espacios perceptuales (CIE L\*a\*b\*) permite estimar el ancho libre transitable en aceras con una tasa de error inferior al 10% bajo condiciones de sombra urbana compleja?*

    #### Hipótesis:
    La normalización de luminancia mediante CLAHE acoplada a la corrección de perspectiva ortogonal reduce significativamente los falsos positivos producidos por sombras arbóreas, permitiendo una cuantificación métrica precisa del ancho transitable.
    """)

