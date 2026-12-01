import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]

_, roi_mask = apply_roi_mask(img, mode="adaptive")

det_edge = EdgeObstacleDetector(filter_flush_covers=True)
det_color = ColorRegionObstacleDetector(filter_flush_covers=True)

res_edge = det_edge.detect(img, roi_mask)
res_color = det_color.detect(img, roi_mask)
mask_ens = cv2.bitwise_or(res_edge["obstacle_mask"], res_color["obstacle_mask"])

analyzer = SidewalkPathAnalyzer()
path_res_m1 = analyzer.analyze(img, res_edge["obstacle_mask"], roi_mask)
path_res_m2 = analyzer.analyze(img, res_color["obstacle_mask"], roi_mask)
path_res_ens = analyzer.analyze(img, mask_ens, roi_mask)

print("=== RESULTADOS TRAS LA CORRECCIÓN ===")
print(f"Método 1 (Bordes): Obstáculos={res_edge['obstacle_count']}, Ancho={path_res_m1['min_clear_meters']} m ({path_res_m1['status']})")
print(f"Método 2 (Color): Obstáculos={res_color['obstacle_count']}, Ancho={path_res_m2['min_clear_meters']} m ({path_res_m2['status']})")
print(f"Ensamble (OR): Obstáculos={len(cv2.findContours(mask_ens, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])}, Ancho={path_res_ens['min_clear_meters']} m ({path_res_ens['status']})")

