import cv2
import numpy as np
import unittest

from src.detector_edges import EdgeObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer
from src.pavement_classifier import standardize_image
from src.preprocessing import apply_roi_mask


def analyze_image(path: str, roi_mode: str) -> tuple[dict, dict, np.ndarray]:
    image = cv2.imread(path)
    assert image is not None, f"No se pudo leer la imagen: {path}"
    image, _ = standardize_image(image, max_dim=1280)
    _, roi_mask = apply_roi_mask(image, mode=roi_mode)
    detection = EdgeObstacleDetector().detect(image, roi_mask)
    path_result = SidewalkPathAnalyzer().analyze(image, detection["obstacle_mask"], roi_mask)
    return detection, path_result, roi_mask


class PavementTextureTests(unittest.TestCase):
    def test_rough_sidewalk_is_not_one_large_obstacle(self):
        detection, path_result, roi_mask = analyze_image(
            "data/dataset_37_aceras/pexels-alan-kabes-364775148-36499966.jpg",
            "adaptive"
        )

        largest_contour = max((item["area"] for item in detection["obstacles"]), default=0)
        self.assertLessEqual(largest_contour, np.count_nonzero(roi_mask) * 0.25)
        self.assertGreaterEqual(path_result["min_clear_meters"], 0.40)

    def test_real_sidewalk_case_two_keeps_previous_width(self):
        _, path_result, _ = analyze_image(
            "data/dataset_37_aceras/WhatsApp Image 2026-11-05 at 5.26.35 PM.jpeg",
            "adaptive"
        )

        self.assertGreaterEqual(path_result["min_clear_meters"], 0.90)

    def test_synthetic_post_remains_detected(self):
        detection, _, _ = analyze_image(
            "data/samples/02_acera_poste_bloqueo.jpg",
            "center"
        )

        post_mask = detection["obstacle_mask"][int(detection["obstacle_mask"].shape[0] * 0.50):int(detection["obstacle_mask"].shape[0] * 0.50) + 170,
                                                  int(detection["obstacle_mask"].shape[1] * 0.48):int(detection["obstacle_mask"].shape[1] * 0.48) + 26]
        self.assertGreater(np.mean(post_mask > 0), 0.50)


if __name__ == "__main__":
    unittest.main()
