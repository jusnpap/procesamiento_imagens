import cv2
import numpy as np
from src.path_analyzer import SidewalkPathAnalyzer

p1 = r"C:\Users\juanp\Downloads\WhatsApp Image 2026-11-26 at 4.27.14 PM (1).jpeg"
p2 = r"C:\Users\juanp\Downloads\WhatsApp Image 2026-11-26 at 4.27.14 PM.jpeg"

pa = SidewalkPathAnalyzer()

for path, name in [(p1, "Image 1 (Green Mesh)"), (p2, "Image 2 (Sign Cortes)")]:
    im = cv2.imread(path)
    h, w = im.shape[:2]
    smoothed = cv2.bilateralFilter(im, 9, 75, 75)
    lab_img = cv2.cvtColor(smoothed, cv2.COLOR_BGR2LAB)
    hsv_img = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)
    ref_patch = lab_img[int(h*0.80):int(h*0.88), int(w*0.35):int(w*0.50)]
    mean_lab = np.mean(ref_patch, axis=(0, 1))
    std_lab = np.std(ref_patch, axis=(0, 1))
    ref_hsv = np.mean(hsv_img[int(h*0.80):int(h*0.88), int(w*0.35):int(w*0.50)], axis=(0, 1))
    
    tol_l = 45.0
    tol_a = max(20.0, float(std_lab[1]) * 1.5)
    tol_b = max(20.0, float(std_lab[2]) * 1.5)
    upper_tol_l = 70.0
    
    lower_lab = np.array([max(0, mean_lab[0] - tol_l), max(0, mean_lab[1] - tol_a), max(0, mean_lab[2] - tol_b)], dtype=np.uint8)
    upper_lab = np.array([min(255, mean_lab[0] + upper_tol_l), min(255, mean_lab[1] + tol_a), min(255, mean_lab[2] + tol_b)], dtype=np.uint8)
    
    pavement_mask = cv2.inRange(lab_img, lower_lab, upper_lab)
    anomaly_mask = cv2.bitwise_not(pavement_mask)
    
    a_ch = lab_img[:, :, 1].astype(np.float32)
    b_ch = lab_img[:, :, 2].astype(np.float32)
    chroma_dist = np.sqrt((a_ch - float(mean_lab[1]))**2 + (b_ch - float(mean_lab[2]))**2)
    shadow_mask = (lab_img[:, :, 0] < mean_lab[0]) & (chroma_dist < 8.0) & (hsv_img[:, :, 1] < max(50, int(ref_hsv[1] + 25)))
    anomaly_mask[shadow_mask] = 0
    
    sat_channel = hsv_img[:, :, 1]
    sat_threshold = max(60, int(ref_hsv[1] + 35))
    _, high_sat_mask = cv2.threshold(sat_channel, sat_threshold, 255, cv2.THRESH_BINARY)
    obstacle_candidates = cv2.bitwise_or(anomaly_mask, high_sat_mask)
    
    pts = np.array([
        [int(w * 0.18), h],
        [int(w * 0.94), h],
        [int(w * 0.70), int(h * 0.36)],
        [int(w * 0.42), int(h * 0.36)]
    ], dtype=np.int32)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [pts], 255)
    
    kernel_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    roi_eroded = cv2.erode(roi_mask, kernel_roi)
    obstacle_candidates = cv2.bitwise_and(obstacle_candidates, obstacle_candidates, mask=roi_eroded)
    
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    cleaned = cv2.morphologyEx(obstacle_candidates, cv2.MORPH_OPEN, kernel_open, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    res = pa.analyze(im, cleaned, roi_mask)
    print(f"=== {name} ===")
    print("Status:", res["status"])
    print("Min clear meters:", res["min_clear_meters"], "m")
    print(f"Min clear ratio: {res['min_clear_ratio']*100:.1f}%")
    print("Bottleneck y:", res["bottleneck_y"])
