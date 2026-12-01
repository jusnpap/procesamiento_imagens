import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/pexels-gasparzaldo-8444109.jpg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]
_, roi = apply_roi_mask(img, mode='adaptive')

de = EdgeObstacleDetector(filter_flush_covers=True)
dc = ColorRegionObstacleDetector(filter_flush_covers=True)

re = de.detect(img, roi)
rc = dc.detect(img, roi)
mask_ens = cv2.bitwise_or(re['obstacle_mask'], rc['obstacle_mask'])

pa = SidewalkPathAnalyzer()
p1 = pa.analyze(img, re['obstacle_mask'], roi)
p2 = pa.analyze(img, rc['obstacle_mask'], roi)
p3 = pa.analyze(img, mask_ens, roi)

print("--- RESULTADOS IMAGEN 18 (Pexels Gasparzaldo) ---")
print(f"Método 1 (Bordes):  Obstáculos={re['obstacle_count']}, Ancho={p1['min_clear_meters']} m ({p1['status']})")
print(f"Método 2 (Color):   Obstáculos={rc['obstacle_count']}, Ancho={p2['min_clear_meters']} m ({p2['status']})")
print(f"Ensamble (Fusión):  Obstáculos={len(cv2.findContours(mask_ens, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])}, Ancho={p3['min_clear_meters']} m ({p3['status']})")

