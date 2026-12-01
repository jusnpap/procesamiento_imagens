import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.path_analyzer import SidewalkPathAnalyzer
from test_auto_sidewalk_roi import auto_detect_sidewalk_roi

def test_full_pipeline(image_path):
    img = cv2.imread(image_path)
    img, _ = standardize_image(img, 1280)
    h, w = img.shape[:2]
    
    pts = auto_detect_sidewalk_roi(img)
    roi = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi, [pts], 255)
    
    # 1. Method 1 (Edges)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    smoothed = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(smoothed, 40, 120)
    roi_eroded = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    edges_in_roi = cv2.bitwise_and(edges, edges, mask=roi_eroded)
    closed = cv2.morphologyEx(edges_in_roi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m1_mask = np.zeros((h, w), dtype=np.uint8)
    m1_obs = []
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = float(bw) / bh if bh > 0 else 0
        mask_c = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask_c, [cnt], -1, 255, thickness=cv2.FILLED)
        solidity = np.count_nonzero(mask_c) / max(1, bw * bh)
        
        # Flush cover filter
        if solidity < 0.32 and min(bw, bh) >= 20 and bh < (h * 0.25):
            if 0.45 <= aspect <= 2.2:
                patch_gray = gray[y:y+bh, x:x+bw]
                if patch_gray.size > 0 and np.mean(patch_gray) > 70:
                    continue
                    
        # Exclude thin expansion joints
        if (bh <= 14 and aspect > 3.0) or (bw <= 14 and (bh / bw if bw > 0 else 0) > 3.0 and bh < 70):
            continue
            
        m1_obs.append((x, y, bw, bh))
        cv2.drawContours(m1_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        
    pa = SidewalkPathAnalyzer()
    res1 = pa.analyze(img, m1_mask, roi)
    print(f"[{image_path}]")
    print(f"  M1 Obstacles: {len(m1_obs)}")
    print(f"  M1 Ancho Libre: {res1['min_clear_meters']} m ({res1['status']})")
    return res1

test_full_pipeline('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg')
test_full_pipeline('data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM (1).jpeg')

