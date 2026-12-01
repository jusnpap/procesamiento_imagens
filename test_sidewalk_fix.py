import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]

# Test tighter/adaptive ROI that focuses strictly on the sidewalk:
# Sidewalk base: x=0.18*w to 0.82*w, y=h
# Sidewalk top: x=0.42*w to 0.58*w, y=0.52*h
pts_sidewalk = np.array([
    [int(w * 0.18), h],
    [int(w * 0.82), h],
    [int(w * 0.58), int(h * 0.52)],
    [int(w * 0.42), int(h * 0.52)]
], dtype=np.int32)

roi_sidewalk = np.zeros((h, w), dtype=np.uint8)
cv2.fillPoly(roi_sidewalk, [pts_sidewalk], 255)

# Test Method 1 with flush cover filter solidity < 0.30
de = EdgeObstacleDetector(filter_flush_covers=True)
re = de.detect(img, roi_sidewalk)

print(f"Obstacles in Sidewalk ROI: {len(re['obstacles'])}")
for o in re['obstacles']:
    print(f"  ID {o['id']}: bbox={o['bbox']}, area={o['area']}, aspect={o['aspect_ratio']}")

pa = SidewalkPathAnalyzer()
p = pa.analyze(img, re['obstacle_mask'], roi_sidewalk)
print(f"Path Result: min_clear={p['min_clear_meters']} m, status={p['status']}, ratio={p['min_clear_ratio']}")

