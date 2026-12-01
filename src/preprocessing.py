9*9*"""
Módulo de Preprocesamiento de Imágenes para RutaAccesible.
Incluye reducción de ruido, ecualización adaptativa, definición de ROI
y corrección de perspectiva geométrica (Bird's Eye View / Homografía).
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List
from .config import PreprocessingDefaults


def apply_noise_reduction(
    image: np.ndarray,
    method: str = "bilateral",
    gaussian_ksize: int = PreprocessingDefaults.GAUSSIAN_KERNEL,
    gaussian_sigma: float = PreprocessingDefaults.GAUSSIAN_SIGMA,
    bilateral_d: int = PreprocessingDefaults.BILATERAL_D,
    bilateral_sigma_color: float = PreprocessingDefaults.BILATERAL_SIGMA_COLOR,
    bilateral_sigma_space: float = PreprocessingDefaults.BILATERAL_SIGMA_SPACE
) -> np.ndarray:
    """
    Aplica filtros de suavizado espacial para reducir el ruido granulado del pavimento
    sin eliminar los bordes estructurales de obstáculos.
    """
    if method == "gaussian":
        k = gaussian_ksize if gaussian_ksize % 2 == 1 else gaussian_ksize + 1
        return cv2.GaussianBlur(image, (k, k), gaussian_sigma)
    elif method == "bilateral":
        # El filtro bilateral preserva los bordes mientras homogeneiza la textura del suelo
        if len(image.shape) == 2:
            return cv2.bilateralFilter(image, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
        return cv2.bilateralFilter(image, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
    elif method == "median":
        k = gaussian_ksize if gaussian_ksize % 2 == 1 else gaussian_ksize + 1
        return cv2.medianBlur(image, k)
    return image.copy()


def enhance_contrast(
    gray_image: np.ndarray,
    clip_limit: float = PreprocessingDefaults.CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = PreprocessingDefaults.CLAHE_TILE_GRID_SIZE
) -> np.ndarray:
    """
    Aplica CLAHE (Contrast Limited Adaptive Histogram Equalization) para compensar
    sombras producidas por árboles o postes y sobreexposición solar en aceras.
    """
    if len(gray_image.shape) == 3:
        gray = cv2.cvtColor(gray_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_image
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


# -------------------------------------------------------------
# RESTAURACIÓN DE IMÁGENES DIGITALES – MODELO DEL SISTEMA (Msc. Vantroy Jiménez)
# g(x,y) = f(x,y) * h(x,y) + eta(x,y)  <=>  G(u,v) = F(u,v)*H(u,v) + N(u,v)
# -------------------------------------------------------------

def estimate_sharpness(image_bgr: np.ndarray) -> float:
    """
    Calcula la métrica de nitidez espacial mediante la varianza del operador Laplaciano:
    Var(Delta I). Valores < 100 indican degradación por desenfoque o movimiento.
    """
    if len(image_bgr.shape) == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def create_motion_psf(length: int = 9, angle: float = 0.0) -> np.ndarray:
    """
    Construye la Función de Dispersión de Punto h(x,y) para desenfoque por movimiento lineal (Slide 10):
    Modela el desplazamiento angular de la cámara o peatón durante el tiempo de exposición.
    """
    length = max(3, int(length))
    psf = np.zeros((length, length), dtype=np.float32)
    center = (length - 1) / 2.0
    rad = np.deg2rad(angle)
    dx = np.cos(rad)
    dy = np.sin(rad)

    for i in range(length):
        offset = i - center
        x = int(round(center + offset * dx))
        y = int(round(center + offset * dy))
        if 0 <= x < length and 0 <= y < length:
            psf[y, x] = 1.0

    total = np.sum(psf)
    if total > 0:
        psf /= total
    else:
        psf[int(center), int(center)] = 1.0
    return psf


def create_gaussian_psf(ksize: int = 9, sigma: Optional[float] = None) -> np.ndarray:
    """
    Construye la PSF h(x,y) para desenfoque gaussiano y fuera de foco (Slides 9 y 11):
    h(x,y) = (1 / 2*pi*sigma^2) * exp(-(x^2 + y^2)/(2*sigma^2))
    """
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    if sigma is None:
        sigma = max(0.5, ksize / 3.0)
    k = cv2.getGaussianKernel(ksize, sigma)
    psf = np.outer(k, k).astype(np.float32)
    return psf / np.sum(psf)


def edgetaper(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """
    Aplica una atenuación suave (tapering) en los bordes de la imagen convolucionando
    con la PSF para eliminar el efecto ringing de Gibbs y artefactos de frontera de la FFT 2D.
    """
    h_i, w_i = img.shape[:2]
    m = max(psf.shape) * 2
    m = min(m, min(h_i, w_i) // 4)
    if m < 2:
        return img.astype(np.float32)

    wx = np.ones(w_i, dtype=np.float32)
    wy = np.ones(h_i, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, m)))
    wx[:m] = ramp
    wx[-m:] = ramp[::-1]
    wy[:m] = ramp
    wy[-m:] = ramp[::-1]
    W = np.outer(wy, wx)

    blurred = cv2.filter2D(img, -1, psf)
    return img.astype(np.float32) * W + blurred.astype(np.float32) * (1.0 - W)


def wiener_filter_2d(channel: np.ndarray, psf: np.ndarray, K: float = 0.08) -> np.ndarray:
    """
    Filtro de Wiener en el dominio de Fourier (Slide 15):
    W(u,v) = H*(u,v) / (|H(u,v)|^2 + K)
    Donde K = S_eta(u,v) / S_f(u,v) es la relación ruido/señal inversa.
    Equilibra la reducción del ruido con la recuperación de bordes finos.
    """
    h_img, w_img = channel.shape[:2]
    kh, kw = psf.shape[:2]

    psf_padded = np.zeros((h_img, w_img), dtype=np.float32)
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -(kh // 2), axis=0)
    psf_padded = np.roll(psf_padded, -(kw // 2), axis=1)

    H = np.fft.fft2(psf_padded)
    H_sq = np.abs(H) ** 2
    H_conj = np.conj(H)

    # Constante K de regularización SNR para evitar amplificación indebida de ruido
    K_val = max(0.01, float(K))
    W = H_conj / (H_sq + K_val)

    # Aplicar edgetaper para evitar discontinuidades periódicas
    tapered = edgetaper(channel, psf)
    G = np.fft.fft2(tapered)
    F_hat = G * W

    restored = np.real(np.fft.ifft2(F_hat))
    return np.clip(restored, 0, 255).astype(np.uint8)


def inverse_filter_2d(channel: np.ndarray, psf: np.ndarray, d0_ratio: float = 0.35) -> np.ndarray:
    """
    Filtro Inverso en el dominio de Fourier (Slide 13):
    F_hat(u,v) = G(u,v) / H(u,v)
    Incorpora corte radial de Butterworth para evitar la explosión de ruido de alta frecuencia
    cuando H(u,v) -> 0 (Slide 14).
    """
    h_img, w_img = channel.shape[:2]
    kh, kw = psf.shape[:2]

    psf_padded = np.zeros((h_img, w_img), dtype=np.float32)
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -(kh // 2), axis=0)
    psf_padded = np.roll(psf_padded, -(kw // 2), axis=1)

    H = np.fft.fft2(psf_padded)

    # Corte radial para limitar la banda de amplificación de ruido (Slide 14)
    u = np.fft.fftfreq(h_img)
    v = np.fft.fftfreq(w_img)
    U, V = np.meshgrid(v, u)
    D = np.sqrt(U**2 + V**2)
    D0 = float(d0_ratio)
    H_bl = 1.0 / (1.0 + (D / max(1e-4, D0))**8)

    eps = 0.05
    H_mag = np.abs(H)
    H_inv = np.where(H_mag > eps, 1.0 / np.where(H_mag == 0, eps, H), 1.0 / eps)
    W = H_inv * H_bl

    tapered = edgetaper(channel, psf)
    G = np.fft.fft2(tapered)
    F_hat = G * W

    restored = np.real(np.fft.ifft2(F_hat))
    return np.clip(restored, 0, 255).astype(np.uint8)


def restore_image(
    image_bgr: np.ndarray,
    method: str = "wiener",
    psf_type: str = "gaussian",
    ksize: int = 7,
    K: float = 0.08,
    angle: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Restaura la imagen degradada aplicando el modelo R[g(x,y)] sobre el canal de luminancia
    para evitar artefactos de color y optimizar la latencia en tiempo real.
    Retorna (imagen_restaurada_bgr, psf, metricas_de_restauracion).
    """
    if psf_type == "motion":
        psf = create_motion_psf(ksize, angle)
    else:
        psf = create_gaussian_psf(ksize)

    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    t0 = cv2.getTickCount()
    if method == "inverse":
        y_restored = inverse_filter_2d(y, psf)
    else:
        y_restored = wiener_filter_2d(y, psf, K=K)
    t_ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0

    restored_ycrcb = cv2.merge([y_restored, cr, cb])
    restored_bgr = cv2.cvtColor(restored_ycrcb, cv2.COLOR_YCrCb2BGR)

    var_before = estimate_sharpness(image_bgr)
    var_after = estimate_sharpness(restored_bgr)

    info = {
        "method": "Filtro de Wiener (MMSE)" if method == "wiener" else "Filtro Inverso",
        "psf_type": "Movimiento" if psf_type == "motion" else "Gaussiano / Fuera de Foco",
        "ksize": ksize,
        "K": K,
        "sharpness_before": round(var_before, 1),
        "sharpness_after": round(var_after, 1),
        "improvement_pct": round(((var_after - var_before) / max(1e-3, var_before)) * 100.0, 1),
        "elapsed_ms": round(t_ms, 2)
    }
    return restored_bgr, psf, info


def get_default_perspective_points(h: int, w: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """
    Genera puntos fuente trapezoidales típicos para perspectiva peatonal en acera
    y puntos destino rectangulares ortogonales.
    """
    # Trapecio en perspectiva: base ancha abajo, más angosto cerca del punto de fuga
    src = np.array([
        [int(w * 0.15), h],            # Abajo izquierda
        [int(w * 0.85), h],            # Abajo derecha
        [int(w * 0.65), int(h * 0.45)], # Arriba derecha (fuga)
        [int(w * 0.35), int(h * 0.45)]  # Arriba izquierda (fuga)
    ], dtype=np.float32)

    dst_w, dst_h = 400, 600
    dst = np.array([
        [0, dst_h],
        [dst_w, dst_h],
        [dst_w, 0],
        [0, 0]
    ], dtype=np.float32)

    return src, dst, (dst_w, dst_h)


def apply_perspective_transform(
    image: np.ndarray,
    src_points: np.ndarray,
    dst_points: np.ndarray,
    output_size: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calcula y aplica la matriz homográfica H para transformar la vista oblicua
    en una vista cenital ortogonal (Bird's-Eye View) donde las distancias son lineales.
    Retorna la imagen corregida y la matriz de transformación H.
    """
    H = cv2.getPerspectiveTransform(src_points, dst_points)
    warped = cv2.warpPerspective(image, H, output_size, flags=cv2.INTER_LINEAR)
    return warped, H


def inverse_perspective_transform(
    warped_mask: np.ndarray,
    H: np.ndarray,
    original_shape: Tuple[int, int]
) -> np.ndarray:
    """
    Aplica la inversa de la homografía (H^-1) para proyectar máscaras o detecciones
    cenitales de vuelta al punto de vista original de la cámara.
    """
    H_inv = np.linalg.inv(H)
    h_orig, w_orig = original_shape[:2]
    unwarped = cv2.warpPerspective(warped_mask, H_inv, (w_orig, h_orig), flags=cv2.INTER_NEAREST)
    return unwarped


def auto_detect_sidewalk_roi(image_bgr: np.ndarray, orientation: str = "auto") -> np.ndarray:
    """
    Detecta automáticamente o delimita los límites laterales de la acera
    según la orientación de la toma (Lateral Izquierda, Central o Lateral Derecha)
    descartando la calzada vehicular, autos y fachadas.
    """
    h, w = image_bgr.shape[:2]

    if orientation == "left":
        # Acera Lateral Izquierda (Vereda a la izquierda, Calzada a la derecha)
        return np.array([
            [0, h],
            [int(w * 0.48), h],
            [int(w * 0.35), int(h * 0.38)],
            [0, int(h * 0.38)]
        ], dtype=np.int32)

    if orientation == "right":
        # Acera Lateral Derecha (Vereda a la derecha, Calzada a la izquierda)
        return np.array([
            [int(w * 0.52), h],
            [w, h],
            [w, int(h * 0.38)],
            [int(w * 0.65), int(h * 0.38)]
        ], dtype=np.int32)

    if orientation == "center":
        # La perspectiva de las muestras centradas converge a 25%-75% en el horizonte.
        return np.array([
            [int(w * 0.15), h],
            [int(w * 0.85), h],
            [int(w * 0.75), int(h * 0.35)],
            [int(w * 0.25), int(h * 0.35)]
        ], dtype=np.int32)

    # Modo Auto Adaptativo: Análisis colorimétrico por perfiles
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    sample_y1, sample_y2 = int(h * 0.85), int(h * 0.96)
    sample_x1, sample_x2 = int(w * 0.40), int(w * 0.60)
    ref_color = np.median(lab[sample_y1:sample_y2, sample_x1:sample_x2], axis=(0, 1))

    color_diff = np.linalg.norm(lab.astype(np.float32) - ref_color, axis=2)
    color_diff_blur = cv2.GaussianBlur(color_diff, (25, 25), 0)

    center_x = int(w * 0.50)

    y_base = int(h * 0.90)
    row_base = color_diff_blur[y_base, :]

    x_left_base = int(w * 0.16)
    for x in range(center_x, int(w * 0.05), -4):
        if row_base[x] > 38.0:
            x_left_base = max(int(w * 0.08), x + 8)
            break

    x_right_base = int(w * 0.84)
    for x in range(center_x, int(w * 0.95), 4):
        if row_base[x] > 38.0:
            x_right_base = min(int(w * 0.92), x - 8)
            break

    y_mid = int(h * 0.55)
    row_mid = color_diff_blur[y_mid, :]

    x_left_top = max(int(w * 0.28), int(center_x - (center_x - x_left_base) * 0.45))
    x_right_top = min(int(w * 0.72), int(center_x + (x_right_base - center_x) * 0.45))

    for x in range(center_x, int(w * 0.20), -4):
        if row_mid[x] > 38.0:
            x_left_top = max(int(w * 0.22), x + 8)
            break

    for x in range(center_x, int(w * 0.80), 4):
        if row_mid[x] > 38.0:
            x_right_top = min(int(w * 0.78), x - 8)
            break

    if (x_right_base - x_left_base) < int(w * 0.35):
        x_left_base = int(w * 0.16)
        x_right_base = int(w * 0.84)
    if (x_right_top - x_left_top) < int(w * 0.15):
        x_left_top = int(w * 0.40)
        x_right_top = int(w * 0.60)

    return np.array([
        [x_left_base, h],
        [x_right_base, h],
        [x_right_top, y_mid],
        [x_left_top, y_mid]
    ], dtype=np.int32)


def apply_roi_mask(
    image: np.ndarray,
    polygon: Optional[np.ndarray] = None,
    mode: str = "adaptive",
    orientation: str = "auto"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aplica una máscara poligonal para concentrar el análisis exclusivamente
    en la superficie de la acera (corredor peatonal) descartando cielo, pista o fachadas.
    """
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if polygon is not None:
        pts = polygon.astype(np.int32)
    elif mode in ["left", "right", "center"]:
        pts = auto_detect_sidewalk_roi(image, orientation=mode)
    elif mode == "adaptive":
        pts = auto_detect_sidewalk_roi(image, orientation=orientation)
    else:
        pts = auto_detect_sidewalk_roi(image, orientation="center")

    cv2.fillPoly(mask, [pts], 255)
    masked_image = cv2.bitwise_and(image, image, mask=mask)
    return masked_image, mask

