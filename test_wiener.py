import cv2
import numpy as np

def create_motion_psf(length: int = 9, angle: float = 0.0) -> np.ndarray:
    """Crea una función de dispersión de punto (PSF) de desenfoque por movimiento."""
    length = max(3, length)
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

def create_gaussian_psf(ksize: int = 9, sigma: float = 2.0) -> np.ndarray:
    """Crea una PSF de desenfoque gaussiano."""
    k = cv2.getGaussianKernel(ksize, sigma)
    psf = np.outer(k, k).astype(np.float32)
    return psf / np.sum(psf)

def wiener_filter_2d(channel: np.ndarray, psf: np.ndarray, K: float = 0.01) -> np.ndarray:
    """Aplica el Filtro de Wiener 2D en el dominio de Fourier: W(u,v) = H*(u,v) / (|H|^2 + K)."""
    h_img, w_img = channel.shape[:2]
    kh, kw = psf.shape[:2]
    
    psf_padded = np.zeros((h_img, w_img), dtype=np.float32)
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -kh // 2, axis=0)
    psf_padded = np.roll(psf_padded, -kw // 2, axis=1)
    
    H = np.fft.fft2(psf_padded)
    G = np.fft.fft2(channel.astype(np.float32))
    
    H_conj = np.conj(H)
    H_sq = np.abs(H) ** 2
    
    # Expresión formal del Filtro de Wiener (Slide 15)
    W = H_conj / (H_sq + K)
    F_hat = G * W
    
    restored = np.real(np.fft.ifft2(F_hat))
    return np.clip(restored, 0, 255).astype(np.uint8)

def inverse_filter_2d(channel: np.ndarray, psf: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Aplica el Filtro Inverso 2D (Slide 13): F_hat(u,v) = G(u,v) / H(u,v)."""
    h_img, w_img = channel.shape[:2]
    kh, kw = psf.shape[:2]
    
    psf_padded = np.zeros((h_img, w_img), dtype=np.float32)
    psf_padded[:kh, :kw] = psf
    psf_padded = np.roll(psf_padded, -kh // 2, axis=0)
    psf_padded = np.roll(psf_padded, -kw // 2, axis=1)
    
    H = np.fft.fft2(psf_padded)
    G = np.fft.fft2(channel.astype(np.float32))
    
    # Filtro Inverso con umbral para evitar división por cero
    H_safe = np.where(np.abs(H) < eps, eps, H)
    F_hat = G / H_safe
    
    restored = np.real(np.fft.ifft2(F_hat))
    return np.clip(restored, 0, 255).astype(np.uint8)

def restore_image_wiener(image_bgr: np.ndarray, psf_type: str = "gaussian", ksize: int = 7, K: float = 0.02, angle: float = 0.0) -> np.ndarray:
    """Restaura una imagen BGR aplicando el filtro en el canal de luminancia (YCrCb)."""
    if psf_type == "motion":
        psf = create_motion_psf(ksize, angle)
    else:
        psf = create_gaussian_psf(ksize, sigma=max(0.5, ksize / 3.0))
        
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    
    y_restored = wiener_filter_2d(y, psf, K=K)
    restored_ycrcb = cv2.merge([y_restored, cr, cb])
    return cv2.cvtColor(restored_ycrcb, cv2.COLOR_YCrCb2BGR)

# Test with a blurred image
img = cv2.imread('data/samples/01_acera_despejada_accesible.jpg')
# Simulate motion blur
psf_sim = create_motion_psf(length=11, angle=45.0)
blurred = cv2.filter2D(img, -1, psf_sim)
restored = restore_image_wiener(blurred, psf_type="motion", ksize=11, K=0.01, angle=45.0)

var_blur = cv2.Laplacian(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
var_rest = cv2.Laplacian(cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

print(f"Nitidez imagen borrosa (Varianza Laplaciana): {var_blur:.1f}")
print(f"Nitidez imagen restaurada (Filtro Wiener):      {var_rest:.1f}")
print(f"Mejora de nitidez: +{(var_rest - var_blur) / var_blur * 100:.1f}%")

