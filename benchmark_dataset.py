"""
Benchmark y evaluación del dataset disponible de aceras urbanas.
Ejecuta los Detectores (M1: Bordes, M2: Color, Ensamble OR) y el Analizador de Paso Peatonal (INEN 2243)
sobre cada imagen real disponible, registrando métricas de rendimiento y verificación de paso.
"""

import os
import time
import json
import cv2
import numpy as np
import pandas as pd
from typing import Dict, Any, List

from src.pavement_classifier import PavementClassifier, standardize_image
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer
from src.preprocessing import apply_roi_mask


def run_benchmark():
    dataset_dir = os.path.join("data", "dataset_37_aceras")
    files = sorted([f for f in os.listdir(dataset_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    print(f"===============================================================")
    print(f"BENCHMARK COMPLETO: EVALUACIÓN DE {len(files)} FOTOGRAFÍAS REALES")
    print(f"===============================================================")

    classifier = PavementClassifier()
    analyzer = SidewalkPathAnalyzer()

    results = []
    
    for idx, filename in enumerate(files, 1):
        filepath = os.path.join(dataset_dir, filename)
        img_raw = cv2.imread(filepath)
        if img_raw is None:
            continue

        orig_h, orig_w = img_raw.shape[:2]
        
        # 1. Estandarizar resolución espacial (max 1280px)
        img_std, scale = standardize_image(img_raw, max_dim=1280)
        h, w = img_std.shape[:2]

        # 2. ROI
        _, roi_mask = apply_roi_mask(img_std)

        # 3. Detectores
        det_edge = EdgeObstacleDetector(filter_flush_covers=True)
        det_color = ColorRegionObstacleDetector(filter_flush_covers=True)

        t0 = time.perf_counter()
        res_edge = det_edge.detect(img_std, roi_mask)
        res_color = det_color.detect(img_std, roi_mask)
        
        # Ensamble OR
        mask_ens = cv2.bitwise_or(res_edge["obstacle_mask"], res_color["obstacle_mask"])
        
        # Analizador de paso peatonal
        path_res_m1 = analyzer.analyze(img_std, res_edge["obstacle_mask"], roi_mask)
        path_res_m2 = analyzer.analyze(img_std, res_color["obstacle_mask"], roi_mask)
        path_res_ens = analyzer.analyze(img_std, mask_ens, roi_mask)
        t_total = (time.perf_counter() - t0) * 1000.0

        pavement_prof = res_color.get("pavement_profile", {})
        mean_lab = pavement_prof.get("mean_lab", [128, 128, 128])
        ref_sat = pavement_prof.get("ref_sat", 50)
        classification = classifier.classify(mean_lab, ref_sat)

        row = {
            "id": idx,
            "filename": filename,
            "orig_res": f"{orig_w}x{orig_h}",
            "std_res": f"{w}x{h}",
            "profile_code": classification["profile_code"],
            "profile_name": classification["profile_name"],
            "confidence_pct": classification["confidence_pct"],
            "m1_obs": res_edge["obstacle_count"],
            "m2_obs": res_color["obstacle_count"],
            "m1_meters": path_res_m1["min_clear_meters"],
            "m2_meters": path_res_m2["min_clear_meters"],
            "ens_meters": path_res_ens["min_clear_meters"],
            "ens_status": path_res_ens["status"],
            "latency_ms": round(t_total, 1)
        }
        results.append(row)
        print(f"[{idx:02d}/{len(files):02d}] {filename[:28]:<28} | {classification['profile_name'][:24]:<24} | M1:{row['m1_meters']:4.2f}m M2:{row['m2_meters']:4.2f}m ENS:{row['ens_meters']:4.2f}m ({row['ens_status']}) | {t_total:5.1f}ms")

    df = pd.DataFrame(results)
    csv_path = os.path.join("data", "dataset_37_aceras", "catalogo_calibrado.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("\n===============================================================")
    print("RESUMEN ESTADÍSTICO DEL BENCHMARK:")
    print(f"Total imágenes evaluadas: {len(df)}")
    print(f"Latencia promedio por imagen: {df['latency_ms'].mean():.1f} ms")
    print(f"Distribución de Estados en Ensamble:")
    print(df['ens_status'].value_counts())
    print(f"Distribución de Perfiles de Pavimento Identificados:")
    print(df['profile_name'].value_counts())
    print(f"Catálogo guardado en: {csv_path}")
    print("===============================================================")


if __name__ == "__main__":
    run_benchmark()
