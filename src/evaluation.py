"""
Módulo de Evaluación Experimental y Comparación de Métodos.
Permite contrastar cuantitativa y cualitativamente el Método 1 (Bordes/Geometría)
frente al Método 2 (Colorimetría/Regiones).
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple


class MethodComparator:
    """
    Compara dos métodos de segmentación de obstáculos calculando métricas de acuerdo,
    área obstruida, latencia y mapas de discrepancia visual.
    """

    @staticmethod
    def compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """
        Calcula la Intersección sobre la Unión (IoU / Jaccard Index) entre dos máscaras binarias:
        IoU = |A ∩ B| / |A ∪ B|
        """
        bin_a = (mask_a > 0).astype(np.uint8)
        bin_b = (mask_b > 0).astype(np.uint8)

        intersection = np.logical_and(bin_a, bin_b).sum()
        union = np.logical_or(bin_a, bin_b).sum()

        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        return float(intersection) / float(union)

    @staticmethod
    def compute_dice_coefficient(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """
        Calcula el Coeficiente de Coincidencia de Dice (F1-Score espacial):
        Dice = 2 * |A ∩ B| / (|A| + |B|)
        """
        bin_a = (mask_a > 0).astype(np.uint8)
        bin_b = (mask_b > 0).astype(np.uint8)

        intersection = np.logical_and(bin_a, bin_b).sum()
        total_elements = bin_a.sum() + bin_b.sum()

        if total_elements == 0:
            return 1.0
        return float(2.0 * intersection) / float(total_elements)

    @staticmethod
    def generate_discrepancy_map(
        mask1: np.ndarray,
        mask2: np.ndarray,
        label1: str = "Método 1",
        label2: str = "Método 2"
    ) -> np.ndarray:
        """
        Genera un mapa cromático de discrepancias entre ambos métodos:
        - Verde: Coincidencia (ambos detectan obstáculo).
        - Azul: Exclusivo de Método 1 (Bordes).
        - Rojo: Exclusivo de Método 2 (Color).
        - Negro: Ambos consideran vía libre.
        """
        h, w = mask1.shape[:2]
        discrepancy = np.zeros((h, w, 3), dtype=np.uint8)

        b1 = mask1 > 0
        b2 = mask2 > 0

        both = np.logical_and(b1, b2)
        only_1 = np.logical_and(b1, np.logical_not(b2))
        only_2 = np.logical_and(b2, np.logical_not(b1))

        discrepancy[both] = [0, 220, 0]      # Verde: Acuerdo pleno
        discrepancy[only_1] = [220, 100, 0]  # Azul/Cian: Solo Método 1
        discrepancy[only_2] = [0, 0, 220]    # Rojo: Solo Método 2

        return discrepancy

    @classmethod
    def compare(
        cls,
        result1: Dict[str, Any],
        result2: Dict[str, Any],
        roi_mask: np.ndarray = None
    ) -> Dict[str, Any]:
        """
        Ejecuta la evaluación experimental completa entre dos resultados de detección.
        """
        mask1 = result1["obstacle_mask"]
        mask2 = result2["obstacle_mask"]
        h, w = mask1.shape[:2]
        total_roi_px = np.count_nonzero(roi_mask) if roi_mask is not None else (h * w)

        iou = cls.compute_iou(mask1, mask2)
        dice = cls.compute_dice_coefficient(mask1, mask2)

        area_obs_1 = int(np.count_nonzero(mask1))
        area_obs_2 = int(np.count_nonzero(mask2))

        ratio_obs_1 = (area_obs_1 / total_roi_px) * 100.0 if total_roi_px > 0 else 0.0
        ratio_obs_2 = (area_obs_2 / total_roi_px) * 100.0 if total_roi_px > 0 else 0.0

        discrepancy_map = cls.generate_discrepancy_map(mask1, mask2)

        # Fusión por ensamble (Votación lógica OR o AND)
        ensemble_mask_or = cv2.bitwise_or(mask1, mask2)
        ensemble_mask_and = cv2.bitwise_and(mask1, mask2)

        return {
            "iou": round(iou, 4),
            "dice_coefficient": round(dice, 4),
            "method1_name": result1.get("method", "Método 1"),
            "method1_time_ms": result1.get("elapsed_ms", 0.0),
            "method1_obstacles": result1.get("obstacle_count", 0),
            "method1_area_px": area_obs_1,
            "method1_area_ratio_pct": round(ratio_obs_1, 2),
            "method2_name": result2.get("method", "Método 2"),
            "method2_time_ms": result2.get("elapsed_ms", 0.0),
            "method2_obstacles": result2.get("obstacle_count", 0),
            "method2_area_px": area_obs_2,
            "method2_area_ratio_pct": round(ratio_obs_2, 2),
            "discrepancy_map": discrepancy_map,
            "ensemble_mask_or": ensemble_mask_or,
            "ensemble_mask_and": ensemble_mask_and
        }

