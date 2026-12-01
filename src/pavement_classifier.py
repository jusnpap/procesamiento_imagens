"""
Módulo de Clasificación de Pavimento Peatonal y Carga del Modelo Calibrado.
Permite clasificar dinámicamente cualquier acera en uno de los 4 perfiles estadísticos entrenados
(Luz Día Neutro, Sodio Nocturno, Penumbra/Asfalto, Farolas Cálidas) y recuperar
los hiperparámetros óptimos calibrados con las imágenes disponibles del dataset real.
"""

import os
import json
import numpy as np
from typing import Dict, Any, Tuple, Optional


DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "pavement_model.json")


def standardize_image(image_bgr: np.ndarray, max_dim: int = 1280) -> Tuple[np.ndarray, float]:
    """
    Estandariza la resolución espacial máxima a 'max_dim' (1280px) preservando la relación de aspecto.
    Garantiza una latencia de cómputo en tiempo real (<150 ms) y consistencia física de kernels morfológicos.
    Retorna (imagen_estandarizada, factor_de_escala).
    """
    h, w = image_bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        import cv2
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale
    return image_bgr, 1.0


class PavementClassifier:
    """
    Clasificador estadístico de superficie peatonal entrenado sobre el dataset urbano disponible.
    """
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.model_data = self._load_model()
        self.mean_vec = np.array(self.model_data["normalization"]["mean"])
        self.std_vec = np.array(self.model_data["normalization"]["std"])
        self.clusters = self.model_data["clusters"]

    def _load_model(self) -> Dict[str, Any]:
        if not os.path.exists(self.model_path):
            # Modelo fallback en caso de ausencia del archivo json
            return {
                "normalization": {
                    "mean": [77.5, 134.8, 143.6, 95.8],
                    "std": [46.3, 11.2, 19.8, 69.4]
                },
                "clusters": [
                    {
                        "cluster_id": 0,
                        "profile_code": "DARK_SHADOW_ASPHALT",
                        "profile_name": "Pavimento en Penumbra / Asfalto Oscuro",
                        "description": "Pavimento en sombra o asfalto oscuro de baja luminancia.",
                        "centroid_norm": [-0.64, -0.56, -0.62, -0.56],
                        "calibrated_params": {
                            "lab_tol_l": 35, "lab_tol_a": 15, "lab_tol_b": 18,
                            "sat_mode": "low_sat_obstacle", "sat_param": 50,
                            "canny_low": 25, "canny_high": 85
                        }
                    },
                    {
                        "cluster_id": 1,
                        "profile_code": "NIGHT_SODIUM_HIGH",
                        "profile_name": "Iluminación Nocturna Intensa (Sodio Cálido)",
                        "description": "Pavimento con fuerte dominante amarillo/ámbar de lámparas de vapor de sodio nocturnas.",
                        "centroid_norm": [1.48, 2.29, 2.07, 1.79],
                        "calibrated_params": {
                            "lab_tol_l": 50, "lab_tol_a": 24, "lab_tol_b": 28,
                            "sat_mode": "sat_diff", "sat_param": 75,
                            "canny_low": 25, "canny_high": 90
                        }
                    },
                    {
                        "cluster_id": 2,
                        "profile_code": "DAYLIGHT_NEUTRAL_CONCRETE",
                        "profile_name": "Concreto Neutro Estándar (Luz Día)",
                        "description": "Acera de hormigón/cemento bajo iluminación natural diurna con alta reflectancia.",
                        "centroid_norm": [1.16, -0.58, -0.52, -0.96],
                        "calibrated_params": {
                            "lab_tol_l": 51, "lab_tol_a": 15, "lab_tol_b": 15,
                            "sat_mode": "low_sat_obstacle", "sat_param": 60,
                            "canny_low": 35, "canny_high": 115
                        }
                    },
                    {
                        "cluster_id": 3,
                        "profile_code": "WARM_URBAN_LIGHT",
                        "profile_name": "Iluminación Cálida Moderada / Farolas Urbanas",
                        "description": "Pavimento bajo alumbrado público mixto o adoquines con tonalidades ocres.",
                        "centroid_norm": [0.15, 0.39, 0.42, 0.94],
                        "calibrated_params": {
                            "lab_tol_l": 62, "lab_tol_a": 20, "lab_tol_b": 22,
                            "sat_mode": "sat_diff", "sat_param": 65,
                            "canny_low": 30, "canny_high": 100
                        }
                    }
                ]
            }

        with open(self.model_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def classify(self, mean_lab: Tuple[float, float, float], ref_sat: float) -> Dict[str, Any]:
        """
        Clasifica una muestra cromática (L*, a*, b*, S) en el perfil de pavimento más cercano
        mediante distancia euclidiana en el espacio normalizado.
        """
        x = np.array([float(mean_lab[0]), float(mean_lab[1]), float(mean_lab[2]), float(ref_sat)])
        x_norm = (x - self.mean_vec) / self.std_vec

        distances = []
        for cl in self.clusters:
            cent_norm = np.array(cl["centroid_norm"])
            d = float(np.linalg.norm(x_norm - cent_norm))
            distances.append(d)

        best_idx = int(np.argmin(distances))
        best_cluster = self.clusters[best_idx]

        # Calcular confianza mediante softmax inverso de distancias
        exp_neg_dists = np.exp(-np.array(distances))
        softmax_probs = exp_neg_dists / np.sum(exp_neg_dists)
        confidence_pct = round(float(softmax_probs[best_idx]) * 100.0, 1)

        return {
            "cluster_id": best_cluster["cluster_id"],
            "profile_code": best_cluster["profile_code"],
            "profile_name": best_cluster["profile_name"],
            "description": best_cluster["description"],
            "confidence_pct": confidence_pct,
            "calibrated_params": best_cluster["calibrated_params"],
            "centroid_denorm": best_cluster.get("centroid_denorm", {}),
            "distances": [round(float(d), 3) for d in distances]
        }
