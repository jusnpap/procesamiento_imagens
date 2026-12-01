import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/pexels-gasparzaldo-8444109.jpg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]
_, roi = apply_roi_mask(img, mode="adaptive")

# Test with illuminated pavement filter
dc = ColorRegionObstacleDetector(filter_flush_covers=True)
# Allow upper L* tolerance to reach 100 for illuminated pavement
dc.lab_tol_l = 65

# In detect, let's also test post-filtering illumination patches
res = dc.detect(img, roi)
print(f"Before illumination filter: obstacles = {res['obstacle_count']}")

# Filter obstacles that are simply illuminated pavement patches (delta a, b ~ 0, L > L_ref)
filtered_obs = []
final_mask = np.zeros((h, w), dtype=np.uint8)
ref_lab = res['pavement_profile']['mean_lab']

for o in res['obstacles']:
    x, y, bw, bh = o['bbox']
    patch = img[y:y+bh, x:x+bw]
    patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    patch_mean_lab = np.mean(patch_lab, axis=(0, 1))
    
    chroma_dist = np.sqrt((patch_mean_lab[1] - ref_lab[1])**2 + (patch_mean_lab[2] - ref_lab[2])**2)
    l_diff = patch_mean_lab[0] - ref_lab[0]
    
    # If the patch has identical chromaticity to the sidewalk (chroma_dist < 8)
    # and is brighter than the reference (l_diff > 0), it is a pool of light from a streetlight!
    if chroma_dist < 8.0 and l_diff > 15.0:
        print(f"FILTERED ILLUMINATION PATCH (Cono de luz de farola): bbox={o['bbox']}, chroma_dist={chroma_dist:.2f}, L_diff={l_diff:.1f}")
        continue
        
    filtered_obs.append(o)
    cv2.drawContours(final_mask, [o['contour']], -1, 255, thickness=cv2.FILLED)

print(f"After illumination filter: obstacles = {len(filtered_obs)}")
pa = SidewalkPathAnalyzer()
p = pa.analyze(img, final_mask, roi)
print(f"Path Result: min_clear = {p['min_clear_meters']} m, status = {p['status']}")

