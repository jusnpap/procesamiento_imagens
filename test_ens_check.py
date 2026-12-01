import cv2
import numpy as np
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer

img = cv2.imread('data/dataset_37_aceras/pexels-gasparzaldo-8444109.jpg')
img, _ = standardize_image(img, 1280)
h, w = img.shape[:2]
_, roi = apply_roi_mask(img, mode="adaptive")

de = EdgeObstacleDetector(filter_flush_covers=True)
re = de.detect(img, roi)

dc = ColorRegionObstacleDetector(filter_flush_covers=True)
# We will integrate the illumination patch filter into detector_color.py
# Let's see what re and dc produce when dc has the illumination patch filter:
# Let's test

