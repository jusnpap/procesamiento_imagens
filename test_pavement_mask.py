import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.detector_color import ColorRegionObstacleDetector
from src.preprocessing import apply_roi_mask

img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
img, scale = standardize_image(img, 1280)
h, w = img.shape[:2]
_, roi = apply_roi_mask(img)

dc = ColorRegionObstacleDetector(filter_flush_covers=True)
rc = dc.detect(img, roi)

pave = rc['pavement_mask']
print("Pavement mask nonzeros:", np.count_nonzero(pave))

# Check where pavement actually is at y = 600, 700, 800, 900, 1000
for y_test in [600, 700, 800, 900, 1000, 1100]:
    pave_cols = np.where(pave[y_test, :] > 0)[0]
    if len(pave_cols) > 0:
        print(f"y={y_test}: pavement from x={pave_cols[0]} to x={pave_cols[-1]} (width={pave_cols[-1]-pave_cols[0]})")
    else:
        print(f"y={y_test}: no pavement")

