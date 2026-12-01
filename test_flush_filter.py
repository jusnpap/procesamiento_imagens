import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]

pts_sidewalk = np.array([
    [int(w * 0.18), h],
    [int(w * 0.82), h],
    [int(w * 0.58), int(h * 0.52)],
    [int(w * 0.42), int(h * 0.52)]
], dtype=np.int32)
roi = np.zeros((h, w), dtype=np.uint8)
cv2.fillPoly(roi, [pts_sidewalk], 255)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
smoothed = cv2.bilateralFilter(gray, 9, 75, 75)
edges = cv2.Canny(smoothed, 40, 120)
roi_eroded = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
edges_in_roi = cv2.bitwise_and(edges, edges, mask=roi_eroded)

kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
closed = cv2.morphologyEx(edges_in_roi, cv2.MORPH_CLOSE, kernel_morph, iterations=2)
cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
obstacles = []
final_mask = np.zeros((h, w), dtype=np.uint8)

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 300:
        continue
    x, y, bw, bh = cv2.boundingRect(cnt)
    aspect_ratio = float(bw) / bh if bh > 0 else 0
    bbox_area = bw * bh
    mask_c = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask_c, [cnt], -1, 255, thickness=cv2.FILLED)
    nonzeros = np.count_nonzero(mask_c)
    solidity = nonzeros / max(1, bbox_area)

    # Filter flush covers with solidity < 0.30
    if solidity < 0.30 and min(bw, bh) >= 20 and bh < (h * 0.25):
        if 0.45 <= aspect_ratio <= 2.2:
            patch_gray = gray[y:y+bh, x:x+bw]
            if patch_gray.size > 0 and np.mean(patch_gray) > 70:
                print(f"FILTERED FLUSH COVER: bbox=({x},{y},{bw},{bh}), solidity={solidity:.3f}, aspect={aspect_ratio:.2f}")
                continue

    obstacles.append((x, y, bw, bh))
    cv2.drawContours(final_mask, [cnt], -1, 255, thickness=cv2.FILLED)

print(f"Remaining obstacles: {len(obstacles)}")
pa = SidewalkPathAnalyzer()
p = pa.analyze(img, final_mask, roi)
print(f"Path Result: min_clear={p['min_clear_meters']} m, status={p['status']}, ratio={p['min_clear_ratio']}")

