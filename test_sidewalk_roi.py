import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.detector_color import ColorRegionObstacleDetector

img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]

# Run Color detector to get pavement mask
dc = ColorRegionObstacleDetector(filter_flush_covers=True)
rc = dc.detect(img)
pave = rc['pavement_mask']

# Find connected components in pavement mask that touch the bottom (pedestrian zone)
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(pave)
bottom_labels = np.unique(labels[int(h * 0.85):h, int(w * 0.20):int(w * 0.80)])
bottom_labels = [l for l in bottom_labels if l > 0]

sidewalk_mask = np.zeros((h, w), dtype=np.uint8)
for l in bottom_labels:
    # Only keep large components (> 5% of image)
    if stats[l, cv2.CC_STAT_AREA] > (h * w * 0.05):
        sidewalk_mask[labels == l] = 255

print("Sidewalk mask pixels:", np.count_nonzero(sidewalk_mask))

# Morphological closing to bridge small gaps and smooth
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
sidewalk_smooth = cv2.morphologyEx(sidewalk_mask, cv2.MORPH_CLOSE, kernel)

# Check sidewalk width at different rows
for y in [600, 700, 800, 900, 1000, 1100]:
    cols = np.where(sidewalk_smooth[y, :] > 0)[0]
    if len(cols) > 0:
        print(f"y={y}: Sidewalk from x={cols[0]} to x={cols[-1]} (width={cols[-1]-cols[0]} px, {cols[-1]-cols[0]:.0f})")

