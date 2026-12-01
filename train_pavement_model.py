"""
Entrenamiento y calibración del modelo de pavimento peatonal (RutaAccesible).
Dataset: imágenes reales disponibles (Pexels y WhatsApp).
Procesamiento Digital de Imágenes | Detección de Obstáculos en Aceras.

Calcula perfiles estadísticos cromáticos en espacios CIE L*a*b* y HSV,
agrupa en K=4 clusters de iluminación y pavimento urbano,
y calibra los umbrales óptimos para los detectores de Bordes (M1) y Color (M2).
"""

import os
import json
import time
import cv2
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple


def standardize_image(image_bgr: np.ndarray, max_dim: int = 1280) -> Tuple[np.ndarray, float]:
    """Escala la imagen manteniendo la relación de aspecto para estandarizar escala espacial y latencia."""
    h, w = image_bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale
    return image_bgr, 1.0


def extract_pavement_features(image_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Evalúa cuadrantes inferiores de la acera para seleccionar la muestra más homogénea y representativa,
    extrayendo estadísticas en CIE L*a*b*, HSV y gradientes espaciales.
    """
    h, w = image_bgr.shape[:2]
    best_patch = None
    best_box = None
    best_score = float("inf")

    # Evaluar 3 posiciones candidatas (Derecha, Centro, Izquierda) en el tercio inferior
    for x_c in [0.50, 0.70, 0.30]:
        bw, bh = int(w * 0.16), int(h * 0.12)
        bx1 = max(0, min(w - bw, int(w * x_c - bw / 2)))
        by1 = int(h * 0.80)
        bx2, by2 = bx1 + bw, by1 + bh
        patch = image_bgr[by1:by2, bx1:bx2]
        if patch.size == 0:
            continue
        patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
        std = np.std(patch_lab, axis=(0, 1))
        mean = np.mean(patch_lab, axis=(0, 1))
        brightness_pen = 60.0 if mean[0] < 30 else 0.0
        score = float(np.sum(std) + brightness_pen)
        if score < best_score:
            best_score = score
            best_patch = patch
            best_box = (bx1, by1, bw, bh)

    if best_patch is None:
        bx1, by1 = int(w * 0.40), int(h * 0.82)
        bw, bh = int(w * 0.20), int(h * 0.12)
        best_patch = image_bgr[by1:by1+bh, bx1:bx1+bw]
        best_box = (bx1, by1, bw, bh)

    lab = cv2.cvtColor(best_patch, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(best_patch, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    l_m, a_m, b_m = np.mean(lab, axis=(0, 1))
    l_s, a_s, b_s = np.std(lab, axis=(0, 1))
    h_m, s_m, v_m = np.mean(hsv, axis=(0, 1))
    h_s, s_s, v_s = np.std(hsv, axis=(0, 1))

    # Gradiente de Sobel en escala de grises
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobelx**2 + sobely**2)
    grad_med = float(np.median(grad_mag))
    grad_std = float(np.std(grad_mag))

    return {
        "box": best_box,
        "L_mean": float(l_m), "a_mean": float(a_m), "b_mean": float(b_m),
        "L_std": float(l_s), "a_std": float(a_s), "b_std": float(b_s),
        "H_mean": float(h_m), "S_mean": float(s_m), "V_mean": float(v_m),
        "H_std": float(h_s), "S_std": float(s_s), "V_std": float(v_s),
        "grad_med": grad_med, "grad_std": grad_std
    }


def train_pavement_clusters(dataset_dir: str, num_clusters: int = 4) -> Dict[str, Any]:
    """
    Ejecuta el entrenamiento estadístico no supervisado (K-Means en espacio normalizado L*a*b*S)
    y genera los parámetros de calibración óptimos para cada perfil.
    """
    files = sorted([f for f in os.listdir(dataset_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    print(f"--> Analizando {len(files)} imágenes en '{dataset_dir}'...")

    dataset_samples = []
    for idx, f in enumerate(files, 1):
        path = os.path.join(dataset_dir, f)
        img = cv2.imread(path)
        if img is None:
            print(f"Error cargando {f}")
            continue
        orig_h, orig_w = img.shape[:2]
        img_std, scale = standardize_image(img, max_dim=1280)
        feats = extract_pavement_features(img_std)
        feats["id"] = idx
        feats["filename"] = f
        feats["orig_w"] = orig_w
        feats["orig_h"] = orig_h
        dataset_samples.append(feats)

    # Matriz de características para clustering: [L_mean, a_mean, b_mean, S_mean]
    X = np.array([[s["L_mean"], s["a_mean"], s["b_mean"], s["S_mean"]] for s in dataset_samples])
    
    # Normalización z-score
    mean_vec = np.mean(X, axis=0)
    std_vec = np.std(X, axis=0)
    std_vec[std_vec == 0] = 1.0
    X_norm = (X - mean_vec) / std_vec

    # K-Means clustering con inicialización determinista (seed fija para reproducibilidad)
    np.random.seed(42)
    k = num_clusters
    indices = np.random.choice(len(X_norm), k, replace=False)
    centroids_norm = X_norm[indices].copy()

    labels = np.zeros(len(X_norm), dtype=int)
    for _ in range(100):
        dists = np.linalg.norm(X_norm[:, None, :] - centroids_norm[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        new_centroids = np.array([
            X_norm[new_labels == j].mean(axis=0) if np.sum(new_labels == j) > 0 else centroids_norm[j]
            for j in range(k)
        ])
        if np.allclose(centroids_norm, new_centroids, atol=1e-4):
            break
        centroids_norm = new_centroids
        labels = new_labels

    # Reconstrucción de centroides desnormalizados
    denorm_centroids = centroids_norm * std_vec + mean_vec

    # Definir nombres y parámetros de perfiles según características de los centroides
    cluster_definitions = []
    for j in range(k):
        c = denorm_centroids[j]
        c_l, c_a, c_b, c_s = c
        cluster_items = [dataset_samples[i] for i in range(len(dataset_samples)) if labels[i] == j]
        cluster_X = X[labels == j]
        cluster_std = np.std(cluster_X, axis=0) if len(cluster_items) > 1 else np.array([10.0, 5.0, 5.0, 15.0])
        cluster_grad_med = np.median([it["grad_med"] for it in cluster_items]) if cluster_items else 15.0

        # Reglas semánticas de identificación de perfil
        if c_s > 170 and c_b > 160:
            profile_name = "Iluminación Nocturna Intensa (Sodio Cálido)"
            profile_code = "NIGHT_SODIUM_HIGH"
            sat_mode = "sat_diff"
            sat_param = 75
            canny_low = 25
            canny_high = 90
            tol_l = max(50, int(round(cluster_std[0] * 2.2)))
            tol_a = max(24, int(round(cluster_std[1] * 2.0)))
            tol_b = max(28, int(round(cluster_std[2] * 2.0)))
            desc = "Pavimento con fuerte dominante amarillo/ámbar de lámparas de vapor de sodio nocturnas."
        elif c_s > 100 or c_b > 145:
            profile_name = "Iluminación Cálida Moderada / Farolas Urbanas"
            profile_code = "WARM_URBAN_LIGHT"
            sat_mode = "sat_diff"
            sat_param = 65
            canny_low = 30
            canny_high = 100
            tol_l = max(45, int(round(cluster_std[0] * 2.0)))
            tol_a = max(20, int(round(cluster_std[1] * 1.8)))
            tol_b = max(22, int(round(cluster_std[2] * 1.8)))
            desc = "Pavimento bajo alumbrado público mixto o adoquines con tonalidades ocres."
        elif c_l > 95 and c_s < 60:
            profile_name = "Concreto Neutro Estándar (Luz Día)"
            profile_code = "DAYLIGHT_NEUTRAL_CONCRETE"
            sat_mode = "low_sat_obstacle"
            sat_param = 60
            canny_low = 35
            canny_high = 115
            tol_l = max(40, int(round(cluster_std[0] * 1.6)))
            tol_a = max(15, int(round(cluster_std[1] * 1.5)))
            tol_b = max(15, int(round(cluster_std[2] * 1.5)))
            desc = "Acera de hormigón/cemento bajo iluminación natural diurna con alta reflectancia."
        else:
            profile_name = "Pavimento en Penumbra / Asfalto Oscuro"
            profile_code = "DARK_SHADOW_ASPHALT"
            sat_mode = "low_sat_obstacle"
            sat_param = 50
            canny_low = 25
            canny_high = 85
            tol_l = max(35, int(round(cluster_std[0] * 1.8)))
            tol_a = max(15, int(round(cluster_std[1] * 1.5)))
            tol_b = max(18, int(round(cluster_std[2] * 1.5)))
            desc = "Pavimento con baja luminancia, aceras en sombra profunda, atardecer o asfalto bituminoso."

        cluster_definitions.append({
            "cluster_id": j,
            "profile_code": profile_code,
            "profile_name": profile_name,
            "description": desc,
            "count": int(np.sum(labels == j)),
            "centroid_denorm": {
                "L_mean": round(float(c_l), 2),
                "a_mean": round(float(c_a), 2),
                "b_mean": round(float(c_b), 2),
                "S_mean": round(float(c_s), 2)
            },
            "centroid_norm": [round(float(v), 4) for v in centroids_norm[j]],
            "std_denorm": {
                "L_std": round(float(cluster_std[0]), 2),
                "a_std": round(float(cluster_std[1]), 2),
                "b_std": round(float(cluster_std[2]), 2),
                "S_std": round(float(cluster_std[3]), 2)
            },
            "calibrated_params": {
                "lab_tol_l": tol_l,
                "lab_tol_a": tol_a,
                "lab_tol_b": tol_b,
                "sat_mode": sat_mode,
                "sat_param": sat_param,
                "canny_low": canny_low,
                "canny_high": canny_high,
                "morph_ksize": 5,
                "morph_iters": 2,
                "min_contour_area": 300,
                "filter_flush_covers": True
            },
            "sample_files": [it["filename"] for it in cluster_items]
        })

    # Guardar modelo completo
    trained_model = {
        "dataset_name": f"Dataset Real {len(dataset_samples)} Aceras Urbanas",
        "total_images": len(dataset_samples),
        "trained_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "features_used": ["L_mean", "a_mean", "b_mean", "S_mean"],
        "normalization": {
            "mean": [round(float(v), 4) for v in mean_vec],
            "std": [round(float(v), 4) for v in std_vec]
        },
        "clusters": cluster_definitions,
        "samples_metadata": dataset_samples
    }

    out_path = os.path.join("data", "pavement_model.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(trained_model, f, indent=2, ensure_ascii=False)

    print(f"--> Modelo entrenado guardado exitosamente en '{out_path}'")
    return trained_model


if __name__ == "__main__":
    model = train_pavement_clusters("data/dataset_37_aceras", num_clusters=4)
    print("\n=== RESUMEN DE CLUSTERS ENTRENADOS ===")
    for c in model["clusters"]:
        cent = c["centroid_denorm"]
        params = c["calibrated_params"]
        print(f"\n[{c['profile_code']}] {c['profile_name']} (N={c['count']})")
        print(f"  Centroide: L*={cent['L_mean']}, a*={cent['a_mean']}, b*={cent['b_mean']}, S={cent['S_mean']}")
        print(f"  Calibrado: dL={params['lab_tol_l']}, da={params['lab_tol_a']}, db={params['lab_tol_b']} | Canny=({params['canny_low']}, {params['canny_high']}) | SatMode={params['sat_mode']}")
