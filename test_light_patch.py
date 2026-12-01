import cv2
import numpy as np
from src.pavement_classifier import standardize_image

img = cv2.imread('data/dataset_37_aceras/pexels-gasparzaldo-8444109.jpg')
img, _ = standardize_image(img, 1280)

# Patch of the false obstacle (306, 752, 226, 133)
x, y, bw, bh = 306, 752, 226, 133
patch_bgr = img[y:y+bh, x:x+bw]
patch_gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)
patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)

# Reference pavement (at bottom)
ref_patch = img[int(img.shape[0]*0.80):int(img.shape[0]*0.92), int(img.shape[1]*0.40):int(img.shape[1]*0.60)]
ref_lab = cv2.cvtColor(ref_patch, cv2.COLOR_BGR2LAB)
ref_hsv = cv2.cvtColor(ref_patch, cv2.COLOR_BGR2HSV)

mean_lab_ref = np.mean(ref_lab, axis=(0,1))
mean_lab_patch = np.mean(patch_lab, axis=(0,1))
mean_hsv_ref = np.mean(ref_hsv, axis=(0,1))
mean_hsv_patch = np.mean(patch_hsv, axis=(0,1))

print("Reference Lab:", mean_lab_ref)
print("Patch Lab:    ", mean_lab_patch)
print("Reference HSV:", mean_hsv_ref)
print("Patch HSV:    ", mean_hsv_patch)

# Chromatic distance (ignoring luminance)
chroma_dist = np.sqrt((mean_lab_patch[1] - mean_lab_ref[1])**2 + (mean_lab_patch[2] - mean_lab_ref[2])**2)
print(f"Chromatic Distance (delta a*, delta b*): {chroma_dist:.2f}")

# Canny edge density in patch
edges_patch = cv2.Canny(patch_gray, 40, 120)
edge_density = np.count_nonzero(edges_patch) / float(bw * bh)
print(f"Edge density in patch: {edge_density:.4f}")

# Also check Sobel gradient mean
sobelx = cv2.Sobel(patch_gray, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(patch_gray, cv2.CV_64F, 0, 1, ksize=3)
grad_mean = np.mean(np.sqrt(sobelx**2 + sobely**2))
print(f"Gradient mean in patch: {grad_mean:.2f}")

