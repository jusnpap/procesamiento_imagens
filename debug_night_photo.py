import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
img, scale = standardize_image(img, 1280)
h, w = img.shape[:2]
print(f"Standardized shape: {w}x{h}, scale: {scale}")

_, roi = apply_roi_mask(img)
de = EdgeObstacleDetector(filter_flush_covers=True)
re = de.detect(img, roi)

print(f"\n--- Method 1 (Edges) Obtsacles ({len(re['obstacles'])}) ---")
for o in re['obstacles']:
    x, y, bw, bh = o['bbox']
    print(f"ID {o['id']}: bbox=({x}, {y}, {bw}, {bh}), area={o['area']}, aspect={o['aspect_ratio']}, type={o['type']}")

dc = ColorRegionObstacleDetector(filter_flush_covers=True)
rc = dc.detect(img, roi)
print(f"\n--- Method 2 (Color) Obtsacles ({len(rc['obstacles'])}) ---")
for o in rc['obstacles']:
    x, y, bw, bh = o['bbox']
    print(f"ID {o['id']}: bbox=({x}, {y}, {bw}, {bh}), area={o['area']}, aspect={o['aspect_ratio']}, type={o['type']}")

pa = SidewalkPathAnalyzer()
p1 = pa.analyze(img, re['obstacle_mask'], roi)
print(f"\nPath M1: min_clear={p1['min_clear_meters']}m, status={p1['status']}, bottleneck_y={p1['bottleneck_y']}, ratio={p1['min_clear_ratio']}")

p2 = pa.analyze(img, rc['obstacle_mask'], roi)
print(f"Path M2: min_clear={p2['min_clear_meters']}m, status={p2['status']}, bottleneck_y={p2['bottleneck_y']}, ratio={p2['min_clear_ratio']}")

mask_ens = cv2.bitwise_or(re['obstacle_mask'], rc['obstacle_mask'])
p_ens = pa.analyze(img, mask_ens, roi)
print(f"Path ENS: min_clear={p_ens['min_clear_meters']}m, status={p_ens['status']}, bottleneck_y={p_ens['bottleneck_y']}, ratio={p_ens['min_clear_ratio']}")

