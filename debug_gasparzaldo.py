import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/pexels-gasparzaldo-8444109.jpg')
img, scale = standardize_image(img, 1280)
h, w = img.shape[:2]
print(f"Shape: {w}x{h}, scale: {scale}")

_, roi = apply_roi_mask(img, mode="adaptive")

de = EdgeObstacleDetector(filter_flush_covers=True)
re = de.detect(img, roi)
print(f"Method 1 (Edges) count: {re['obstacle_count']}")

dc = ColorRegionObstacleDetector(filter_flush_covers=True)
rc = dc.detect(img, roi)
print(f"Method 2 (Color) count: {rc['obstacle_count']}")
for o in rc['obstacles']:
    print(f"  M2 ID {o['id']}: bbox={o['bbox']}, area={o['area']}, aspect={o['aspect_ratio']}, type={o['type']}")

pa = SidewalkPathAnalyzer()
p1 = pa.analyze(img, re['obstacle_mask'], roi)
p2 = pa.analyze(img, rc['obstacle_mask'], roi)
print(f"Path M1: {p1['min_clear_meters']} m ({p1['status']})")
print(f"Path M2: {p2['min_clear_meters']} m ({p2['status']})")

# Let's inspect the sample box and mean_lab in M2
mean_lab = rc['pavement_profile']['mean_lab']
print(f"Pavement mean_lab: {mean_lab}")

# Check the pixel values inside the detected obstacle
for o in rc['obstacles']:
    x, y, bw, bh = o['bbox']
    patch = img[y:y+bh, x:x+bw]
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    patch_l = np.mean(patch_lab[:, :, 0])
    patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    print(f"Obstacle patch L* mean: {patch_l:.1f}, gray mean: {np.mean(patch_gray):.1f}")

