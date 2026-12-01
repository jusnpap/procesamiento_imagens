import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]

# Let's inspect the edgetaper and Wiener implementation
def edgetaper(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Suaviza los bordes perimetrales de la imagen para eliminar el efecto ringing de Gibbs de la FFT."""
    h_i, w_i = img.shape[:2]
    # Crear ventana de ponderación que decae suavemente en los bordes
    wx = np.ones(w_i, dtype=np.float32)
    wy = np.ones(h_i, dtype=np.float32)
    m = max(psf.shape) * 2
    
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, m)))
    wx[:m] = ramp
    wx[-m:] = ramp[::-1]
    wy[:m] = ramp
    wy[-m:] = ramp[::-1]
    
    W = np.outer(wy, wx)
    blurred = cv2.filter2D(img, -1, psf)
    return img.astype(np.float32) * W + blurred.astype(np.float32) * (1.0 - W)

def robust_wiener(img_bgr: np.ndarray, ksize: int = 7, K: float = 0.08) -> np.ndarray:
    """Filtro de Wiener 2D con edgetaper para eliminar el ruido de alta frecuencia y artefactos de Gibbs."""
    # PSF gaussiana
    k = cv2.getGaussianKernel(ksize, max(0.5, ksize / 3.0))
    psf = np.outer(k, k).astype(np.float32)
    psf /= np.sum(psf)
    
    h_i, w_i = img_bgr.shape[:2]
    kh, kw = psf.shape
    
    psf_padded = np.zeros((h_i, w_i), dtype=np.float32)
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -kh // 2, axis=0)
    psf_padded = np.roll(psf_padded, -kw // 2, axis=1)
    
    H = np.fft.fft2(psf_padded)
    H_sq = np.abs(H) ** 2
    H_conj = np.conj(H)
    
    # Wiener transfer function con K regulado
    W = H_conj / (H_sq + float(K))
    
    # Aplicar a canal Y en YCrCb
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    
    y_tapered = edgetaper(y, psf)
    Y_fft = np.fft.fft2(y_tapered)
    
    Y_restored = np.real(np.fft.ifft2(Y_fft * W))
    y_out = np.clip(Y_restored, 0, 255).astype(np.uint8)
    
    out_ycrcb = cv2.merge([y_out, cr, cb])
    return cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2BGR)

# Test detection on the restored image
restored = robust_wiener(img, ksize=7, K=0.08)
_, roi = apply_roi_mask(restored, mode="adaptive")

de = EdgeObstacleDetector(filter_flush_covers=True)
re = de.detect(restored, roi)

pa = SidewalkPathAnalyzer()
p = pa.analyze(restored, re['obstacle_mask'], roi)

print(f"Wiener Robusto: Obstaculos M1 = {re['obstacle_count']}, Ancho libre = {p['min_clear_meters']} m, Estado = {p['status']}")

