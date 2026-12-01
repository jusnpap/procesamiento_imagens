import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector

img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]
_, roi = apply_roi_mask(img)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
smoothed = cv2.bilateralFilter(gray, 9, 75, 75)
edges = cv2.Canny(smoothed, 40, 120)
kernel_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
roi_eroded = cv2.erode(roi, kernel_roi)
edges_in_roi = cv2.bitwise_and(edges, edges, mask=roi_eroded)

kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
closed = cv2.morphologyEx(edges_in_roi, cv2.MORPH_CLOSE, kernel_morph, iterations=2)
cleaned_mask = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for idx, cnt in enumerate(contours):
    x, y, bw, bh = cv2.boundingRect(cnt)
    # Check if near the manhole cover (y ~ 900-1000, x ~ 400-650)
    if 850 <= y <= 1050 and 350 <= x <= 650:
        area = cv2.contourArea(cnt)
        bbox_area = bw * bh
        mask_c = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask_c, [cnt], -1, 255, thickness=cv2.FILLED)
        nonzeros = np.count_nonzero(mask_c)
        solidity = nonzeros / max(1, bbox_area)
        print(f"Contour near tapa: bbox=({x},{y},{bw},{bh}), area={area}, nonzeros={nonzeros}, bbox_area={bbox_area}, solidity={solidity:.3f}")

