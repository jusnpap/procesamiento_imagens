import cv2
import numpy as np

def create_motion_psf(length: int = 9, angle: float = 0.0) -> np.ndarray:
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

def create_gaussian_psf(ksize: int = 7, sigma: float = None) -> np.ndarray:
    ksize = ksize if ksize % 2 == 1 else ksize + 1
    if sigma is None:
        sigma = max(0.5, ksize / 3.0)
    k = cv2.getGaussianKernel(ksize, sigma)
    psf = np.outer(k, k).astype(np.float32)
    return psf / np.sum(psf)

def edgetaper(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Tapering de bordes para eliminar los artefactos de Gibbs / ringing de la FFT."""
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
    """Filtro de Wiener (Slide 15): W(u,v) = H*(u,v) / (|H(u,v)|^2 + K)."""
    h_img, w_img = channel.shape[:2]
    kh, kw = psf.shape[:2]
    psf_padded = np.zeros((h_img, w_img), dtype=np.float32)
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -kh // 2, axis=0)
    psf_padded = np.roll(psf_padded, -kw // 2, axis=1)

    H = np.fft.fft2(psf_padded)
    H_sq = np.abs(H) ** 2
    H_conj = np.conj(H)

    # K regulado para evitar amplificación indebida de ruido
    K_val = max(0.01, float(K))
    W = H_conj / (H_sq + K_val)

    # Aplicar con edgetaper
    tapered = edgetaper(channel, psf)
    G = np.fft.fft2(tapered)
    F_hat = G * W
    restored = np.real(np.fft.ifft2(F_hat))
    return np.clip(restored, 0, 255).astype(np.uint8)

def inverse_filter_2d(channel: np.ndarray, psf: np.ndarray, d0_ratio: float = 0.35) -> np.ndarray:
    """
    Filtro Inverso con corte en frecuencia (Butterworth / corte radial)
    para demostrar la limitación matemática (Slide 13 y 14) sin romper la imagen en estática pura.
    """
    h_img, w_img = channel.shape[:2]
    kh, kw = psf.shape[:2]
    psf_padded = np.zeros((h_img, w_img), dtype=np.float32)
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -kh // 2, axis=0)
    psf_padded = np.roll(psf_padded, -kw // 2, axis=1)

    H = np.fft.fft2(psf_padded)
    
    # Corte radial de frecuencia (filtro pasa bajas para evitar explosión de alta frecuencia en H -> 0)
    u = np.fft.fftfreq(h_img)
    v = np.fft.fftfreq(w_img)
    U, V = np.meshgrid(v, u)
    D = np.sqrt(U**2 + V**2)
    # Butterworth low-pass cut-off de orden 4
    D0 = float(d0_ratio)
    H_bl = 1.0 / (1.0 + (D / max(1e-4, D0))**8)
    
    # Inversión segura con corte
    eps = 0.05
    H_mag = np.abs(H)
    H_inv = np.where(H_mag > eps, 1.0 / np.where(H_mag == 0, eps, H), 1.0 / eps)
    W = H_inv * H_bl

    tapered = edgetaper(channel, psf)
    G = np.fft.fft2(tapered)
    F_hat = G * W
    restored = np.real(np.fft.ifft2(F_hat))
    return np.clip(restored, 0, 255).astype(np.uint8)

# Test both on WhatsApp image
img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
from src.pavement_classifier import standardize_image
img, _ = standardize_image(img, 1280)
ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
y, cr, cb = cv2.split(ycrcb)

psf = create_gaussian_psf(7)
y_w = wiener_filter_2d(y, psf, K=0.08)
y_i = inverse_filter_2d(y, psf)

img_w = cv2.cvtColor(cv2.merge([y_w, cr, cb]), cv2.COLOR_YCrCb2BGR)
img_i = cv2.cvtColor(cv2.merge([y_i, cr, cb]), cv2.COLOR_YCrCb2BGR)

from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

_, roi = apply_roi_mask(img_w, mode='adaptive')
de = EdgeObstacleDetector(filter_flush_covers=True)
pa = SidewalkPathAnalyzer()

# Test detection on Wiener
re_w = de.detect(img_w, roi)
p_w = pa.analyze(img_w, re_w['obstacle_mask'], roi)

# Test detection on Inverse
re_i = de.detect(img_i, roi)
p_i = pa.analyze(img_i, re_i['obstacle_mask'], roi)

print(f"Wiener:  Obstaculos = {re_w['obstacle_count']}, Ancho = {p_w['min_clear_meters']} m, Estado = {p_w['status']}")
print(f"Inverso: Obstaculos = {re_i['obstacle_count']}, Ancho = {p_i['min_clear_meters']} m, Estado = {p_i['status']}")

