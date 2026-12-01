import cv2
import numpy as np
from src.pavement_classifier import standardize_image

def auto_detect_sidewalk_roi(image_bgr: np.ndarray) -> np.ndarray:
    """
    Detecta automáticamente los límites laterales de la acera (bordillo a la izquierda,
    muro/reja a la derecha) y el punto de fuga en perspectiva para no incluir la calzada
    con autos ni fachadas privadas.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    
    # Muestra de pavimento en el tercio inferior central
    sample_y1, sample_y2 = int(h * 0.85), int(h * 0.95)
    sample_x1, sample_x2 = int(w * 0.40), int(w * 0.60)
    ref_color = np.median(lab[sample_y1:sample_y2, sample_x1:sample_x2], axis=(0, 1))
    
    # Distancia cromática euclidiana con respecto al pavimento de referencia
    color_diff = np.linalg.norm(lab.astype(np.float32) - ref_color, axis=2)
    
    # Suavizado para análisis de perfiles de fila
    color_diff_blur = cv2.GaussianBlur(color_diff, (21, 21), 0)
    
    # 1. Encontrar bordes laterales en la base (y = 0.90 * h)
    y_base = int(h * 0.90)
    row_base = color_diff_blur[y_base, :]
    
    center_x = int(w * 0.50)
    # Escanear hacia la izquierda desde el centro para encontrar el bordillo / inicio de calzada
    x_left_base = int(w * 0.15)
    for x in range(center_x, int(w * 0.05), -5):
        if row_base[x] > 40.0: # Cambio drástico de color/asfalto/bordillo
            x_left_base = max(int(w * 0.10), x + 10)
            break
            
    # Escanear hacia la derecha para encontrar la pared / reja
    x_right_base = int(w * 0.85)
    for x in range(center_x, int(w * 0.95), 5):
        if row_base[x] > 40.0:
            x_right_base = min(int(w * 0.90), x - 10)
            break
            
    # 2. Encontrar bordes laterales en la zona media-alta (y = 0.55 * h)
    y_mid = int(h * 0.55)
    row_mid = color_diff_blur[y_mid, :]
    
    x_left_top = max(int(w * 0.30), int(center_x - (center_x - x_left_base) * 0.45))
    x_right_top = min(int(w * 0.70), int(center_x + (x_right_base - center_x) * 0.45))
    
    # Ajustar según similitud en y_mid
    for x in range(center_x, int(w * 0.20), -5):
        if row_mid[x] > 40.0:
            x_left_top = max(int(w * 0.25), x + 10)
            break
    for x in range(center_x, int(w * 0.80), 5):
        if row_mid[x] > 40.0:
            x_right_top = min(int(w * 0.75), x - 10)
            break

    # Asegurar márgenes mínimos de seguridad
    if x_right_base - x_left_base < int(w * 0.40):
        x_left_base = int(w * 0.18)
        x_right_base = int(w * 0.82)
    if x_right_top - x_left_top < int(w * 0.15):
        x_left_top = int(w * 0.40)
        x_right_top = int(w * 0.60)
        
    pts = np.array([
        [x_left_base, h],
        [x_right_base, h],
        [x_right_top, y_mid],
        [x_left_top, y_mid]
    ], dtype=np.int32)
    
    return pts

# Probar en WhatsApp 1 y 2
for name in ['WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg', 'WhatsApp Image 2026-11-05 at 5.26.35 PM (1).jpeg']:
    img = cv2.imread('data/dataset_37_aceras/' + name)
    img, _ = standardize_image(img, 1280)
    pts = auto_detect_sidewalk_roi(img)
    print(f"File {name[:30]}: ROI Points ->")
    print(" ", pts.tolist())

