"""
Configuración global y parámetros por defecto para RutaAccesible.
Incluye constantes de procesamiento de imagen y umbrales de accesibilidad.
"""

from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List
import cv2
import numpy as np

@dataclass
class AccessibilityNorms:
    """Normativas técnicas de accesibilidad peatonal (Ref. INEN 2243 / ADA Standard)."""
    MIN_CLEAR_WIDTH_METERS: float = 0.90      # Ancho libre mínimo indispensable (silla de ruedas individual)
    COMFORT_CLEAR_WIDTH_METERS: float = 1.20  # Ancho deseable de circulación
    DUAL_CLEAR_WIDTH_METERS: float = 1.80     # Ancho para cruce simultáneo de dos personas/sillas
    STANDARD_SIDEWALK_WIDTH: float = 1.80     # Ancho típico de referencia de acera en metros
    
    # Umbrales porcentuales de paso libre
    RATIO_ACCESSIBLE: float = 0.70    # >= 70% despejado -> Accesible (Verde)
    RATIO_CAUTION: float = 0.45       # 45% - 70% despejado -> Precaución / Paso Reducido (Amarillo)
                                      # < 45% despejado -> Bloqueado / Crítico (Rojo)

@dataclass
class PreprocessingDefaults:
    GAUSSIAN_KERNEL: int = 5
    GAUSSIAN_SIGMA: float = 1.2
    BILATERAL_D: int = 9
    BILATERAL_SIGMA_COLOR: float = 75.0
    BILATERAL_SIGMA_SPACE: float = 75.0
    CLAHE_CLIP_LIMIT: float = 2.0
    CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)

@dataclass
class EdgeMethodDefaults:
    CANNY_LOW_THRESH: int = 40
    CANNY_HIGH_THRESH: int = 120
    SOBEL_KERNEL_SIZE: int = 3
    ADAPTIVE_BLOCK_SIZE: int = 15
    ADAPTIVE_C: int = 4
    MORPH_KERNEL_SIZE: int = 5
    MORPH_ITERATIONS: int = 2
    MIN_CONTOUR_AREA: int = 300
    MAX_CONTOUR_AREA_RATIO: float = 0.65  # Ignorar si ocupa más del 65% (fondo completo)

@dataclass
class ColorMethodDefaults:
    # Parámetros para segmentar suelo vs anomalías en espacio Lab / HSV
    LAB_L_TOLERANCE: int = 45
    LAB_A_TOLERANCE: int = 20
    LAB_B_TOLERANCE: int = 20
    HSV_SAT_MIN_OBSTACLE: int = 60  # Obstáculos suelen tener mayor saturación que el asfalto gris
    HSV_VAL_MIN_OBSTACLE: int = 30
    MORPH_KERNEL_SIZE: int = 5
    MORPH_ITERATIONS: int = 2
    MIN_CONTOUR_AREA: int = 350

# Paleta de colores para visualización en OpenCV (formato BGR)
COLORS_BGR = {
    "ACCESSIBLE": (0, 200, 0),       # Verde
    "CAUTION": (0, 215, 255),        # Amarillo
    "BLOCKED": (0, 0, 230),          # Rojo
    "OBSTACLE_BOX": (0, 69, 255),    # Naranja rojizo
    "CONTOUR": (255, 0, 128),        # Rosa/Morado
    "PATH_CORRIDOR": (255, 200, 0),  # Cian / Celeste
    "SIDEWALK_ROI": (255, 255, 0),   # Amarillo cian
}

# Paleta de colores para visualización en Streamlit / Matplotlib (formato RGB)
COLORS_RGB = {
    "ACCESSIBLE": (0, 200, 0),
    "CAUTION": (255, 215, 0),
    "BLOCKED": (230, 0, 0),
    "OBSTACLE_BOX": (255, 69, 0),
    "CONTOUR": (128, 0, 255),
    "PATH_CORRIDOR": (0, 200, 255),
    "SIDEWALK_ROI": (0, 255, 255),
}


def classify_obstacle(
    cnt: np.ndarray,
    bbox: Tuple[int, int, int, int],
    image_shape: Tuple[int, int],
    gray_image: Optional[np.ndarray] = None,
    color_image: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Clasificador geométrico y fotométrico riguroso de obstáculos en aceras (PDI).
    Determina de forma precisa el tipo de anomalía u obstáculo:
    - 'Tapa de Registro / Alcantarilla'
    - 'Poste / Bolardo Vertical'
    - 'Vehículo / Invasión Lateral'
    - 'Grieta / Fisura Estructural'
    - 'Bache / Hundimiento'
    - 'Barrera / Objeto Voluminoso'
    - 'Objeto / Residuo en Vía'
    """
    x, y, bw, bh = bbox
    h, w = image_shape[:2]
    aspect_ratio = float(bw) / bh if bh > 0 else 1.0
    area = float(cv2.contourArea(cnt))

    # Centroide mediante momentos de imagen
    M = cv2.moments(cnt)
    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else x + bw // 2
    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else y + bh // 2
    loc_x = "Borde Izquierdo" if cx < (w * 0.35) else ("Borde Derecho" if cx > (w * 0.65) else "Centro de Acera")

    # Estimación de escala métrica según perspectiva Y
    depth_factor = max(0.2, (cy / float(h)))
    px_per_meter = 220.0 * depth_factor
    approx_w_cm = round(max(5.0, (bw / px_per_meter) * 100.0), 1)
    approx_h_cm = round(max(5.0, (bh / px_per_meter) * 100.0), 1)
    approx_size_cm = f"{approx_w_cm:.0f} × {approx_h_cm:.0f} cm"

    # Descriptores geométricos
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.035 * peri, True) if peri > 0 else []
    rect = cv2.minAreaRect(cnt)
    box_w, box_h = rect[1]
    box_area = max(1.0, box_w * box_h)
    rect_fill = area / box_area  # Proporción que cubre del rectángulo rotado mínimo

    circularity = (4.0 * np.pi * area / (peri * peri)) if peri > 0 else 0.0

    # Detección de tapa de registro o losa de servicio (cuadrilátero regular o circular)
    is_quad = (len(approx) in [4, 5, 6]) and (rect_fill >= 0.58)
    is_circle = (circularity > 0.68) and (0.75 <= aspect_ratio <= 1.35)

    # Análisis fotométrico de parche
    mean_lum = 128.0
    if gray_image is not None and y < h and x < w:
        patch = gray_image[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)]
        if patch.size > 0:
            mean_lum = float(np.mean(patch))

    # Reglas de clasificación jerárquica
    if (is_quad or is_circle) and (0.60 <= aspect_ratio <= 2.6) and (bh < h * 0.35) and (bw < w * 0.55) and (approx_w_cm <= 180):
        obs_type = "Tapa de Registro / Alcantarilla"
        short_type = "Tapa de Registro"
        obs_desc = f"Marco o losa cuadrangular de registro ({approx_size_cm})"
    elif aspect_ratio < 0.60 and bh >= 35:
        obs_type = "Poste / Bolardo Vertical"
        short_type = "Poste / Bolardo"
        obs_desc = f"Estructura vertical delimitadora ({approx_size_cm})"
    elif ("Borde" in loc_x) and (area > 1800 or approx_w_cm > 75) and (bh > 40):
        obs_type = "Vehículo / Invasión Lateral"
        short_type = "Vehículo / Moto"
        obs_desc = f"Invasión de acera en {loc_x.lower()} ({approx_size_cm})"
    elif (aspect_ratio > 3.0 and bh < 45) or (bh / max(1, bw) > 3.0 and bw < 45):
        obs_type = "Grieta / Fisura Estructural"
        short_type = "Grieta / Fisura"
        obs_desc = f"Discontinuidad o fisura longitudinal ({approx_w_cm:.0f} cm de extensión)"
    elif (mean_lum < 70 and rect_fill < 0.65) or (mean_lum < 50):
        obs_type = "Bache / Hundimiento"
        short_type = "Bache / Desnivel"
        obs_desc = f"Depresión o hueco en pavimento ({approx_size_cm})"
    elif area > 1800:
        obs_type = "Barrera / Objeto Voluminoso"
        short_type = "Barrera / Objeto"
        obs_desc = f"Bloqueo volumétrico de gran área ({approx_size_cm})"
    else:
        obs_type = "Objeto / Residuo en Vía"
        short_type = "Objeto / Residuo"
        obs_desc = f"Elemento físico sobre pavimento ({approx_size_cm})"

    return {
        "type": obs_type,
        "short_type": short_type,
        "description": obs_desc,
        "approx_size_cm": approx_size_cm,
        "approx_w_cm": approx_w_cm,
        "approx_h_cm": approx_h_cm,
        "location": loc_x,
        "aspect_ratio": round(aspect_ratio, 2),
        "centroid": (cx, cy),
        "is_quad": is_quad,
        "is_circle": is_circle,
        "rect_fill": round(rect_fill, 2)
    }


def draw_obstacle_tag(
    annotated: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    color_bgr: Tuple[int, int, int] = (0, 69, 255)
):
    """
    Dibuja una etiqueta legible con caja de fondo oscuro y borde contrastado
    para garantizar máxima legibilidad en escenas diurnas o nocturnas.
    """
    x, y, bw, bh = bbox
    h_img, w_img = annotated.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    thick = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)

    ty1 = y - 6 if (y - th - 10) > 5 else y + th + 14
    tx1 = max(4, min(x, w_img - tw - 12))
    tx2 = tx1 + tw + 8
    ty_box_top = ty1 - th - 4
    ty_box_bot = ty1 + 4

    # Caja de fondo oscura sólida
    cv2.rectangle(annotated, (tx1, ty_box_top), (tx2, ty_box_bot), (15, 15, 15), -1)
    cv2.rectangle(annotated, (tx1, ty_box_top), (tx2, ty_box_bot), color_bgr, 1)
    cv2.putText(annotated, label, (tx1 + 4, ty1 - 2), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


