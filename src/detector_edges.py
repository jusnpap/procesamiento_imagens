"""
Método 1 de Detección: Basado en Gradientes, Bordes (Canny/Sobel) y Morfología Matemática.
Detecta discontinuidades geométricas abruptas producidas por obstáculos, desniveles,
postes, baches y basura sobre la superficie de la acera.
"""

import time
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from .config import EdgeMethodDefaults, COLORS_BGR, classify_obstacle, draw_obstacle_tag
from .preprocessing import apply_noise_reduction, enhance_contrast


class EdgeObstacleDetector:
    """
    Detector de obstáculos en aceras basado en gradientes espaciales y análisis morfológico.
    """
    def __init__(
        self,
        canny_low: int = EdgeMethodDefaults.CANNY_LOW_THRESH,
        canny_high: int = EdgeMethodDefaults.CANNY_HIGH_THRESH,
        adaptive_block: int = EdgeMethodDefaults.ADAPTIVE_BLOCK_SIZE,
        adaptive_c: int = EdgeMethodDefaults.ADAPTIVE_C,
        morph_ksize: int = EdgeMethodDefaults.MORPH_KERNEL_SIZE,
        morph_iters: int = EdgeMethodDefaults.MORPH_ITERATIONS,
        min_area: int = EdgeMethodDefaults.MIN_CONTOUR_AREA,
        max_area_ratio: float = EdgeMethodDefaults.MAX_CONTOUR_AREA_RATIO,
        filter_flush_covers: bool = True
    ):
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.adaptive_block = adaptive_block if adaptive_block % 2 == 1 else adaptive_block + 1
        self.adaptive_c = adaptive_c
        self.morph_ksize = morph_ksize
        self.morph_iters = morph_iters
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.filter_flush_covers = filter_flush_covers

    def detect(
        self,
        image_bgr: np.ndarray,
        roi_mask: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Ejecuta el pipeline de detección por gradientes y morfología matemática:
        1. Suavizado bilateral para preservar bordes eliminando ruido granular del asfalto.
        2. Detección de bordes de Canny.
        3. Enmascaramiento con ROI erosionado para evitar falsos positivos en el perímetro exterior.
        4. Morfología: Clausura (unir bordes de objetos sólidos) y Apertura (eliminar espurias).
        5. Extracción y catalogación de contornos por geometría.
        """
        t_start = time.perf_counter()
        h, w = image_bgr.shape[:2]
        total_roi_area = np.count_nonzero(roi_mask) if roi_mask is not None else (h * w)

        # 1. Preprocesamiento: escala de grises y suavizado bilateral
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        smoothed = apply_noise_reduction(gray, method="bilateral", bilateral_d=9, bilateral_sigma_color=75, bilateral_sigma_space=75)

        # 2. Detección de Bordes (Canny) y Umbralización Adaptativa
        edges = cv2.Canny(smoothed, self.canny_low, self.canny_high)
        adapt = cv2.adaptiveThreshold(
            smoothed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, self.adaptive_block, self.adaptive_c
        )
        combined_edges = cv2.bitwise_or(edges, adapt)

        # 3. Aplicar ROI con margen de seguridad
        if roi_mask is not None:
            kernel_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 8))
            roi_eroded = cv2.erode(roi_mask, kernel_roi)
            edges_in_roi = cv2.bitwise_and(combined_edges, combined_edges, mask=roi_eroded)
        else:
            edges_in_roi = combined_edges.copy()

        # 4. Operaciones Morfológicas Matemáticas
        kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (self.morph_ksize, self.morph_ksize))
        closed = cv2.morphologyEx(edges_in_roi, cv2.MORPH_CLOSE, kernel_morph, iterations=self.morph_iters)
        cleaned_mask = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

        # 5. Extracción y Análisis de Contornos
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        obstacles: List[Dict[str, Any]] = []
        annotated = image_bgr.copy()
        obstacle_mask = np.zeros((h, w), dtype=np.uint8)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            if area > (total_roi_area * self.max_area_ratio):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect_ratio = float(bw) / bh if bh > 0 else 0

            box_area = max(1, bw * bh)
            contour_fill = area / box_area
            if y + bh >= int(h * 0.93) and bw >= int(w * 0.50) and contour_fill < 0.45:
                continue

            # Descartar juntas de dilatación o ranuras superficiales delgadas
            if (bh <= 14 and aspect_ratio > 3.0) or (bw <= 14 and (bh / bw if bw > 0 else 0) > 3.0 and bh < 70):
                continue

            # Clasificación geométrica y fotométrica detallada
            info = classify_obstacle(cnt, (x, y, bw, bh), (h, w), gray_image=gray, color_image=image_bgr)
            obs_type = info["type"]
            short_type = info["short_type"]
            obs_desc = info["description"]
            loc_x = info["location"]
            approx_w_cm = info["approx_w_cm"]
            approx_h_cm = info["approx_h_cm"]
            approx_size_cm = info["approx_size_cm"]
            cx, cy = info["centroid"]

            # Filtrar tapas de registro / alcantarilla enrasadas al nivel de la acera (Transitables)
            if self.filter_flush_covers and info.get("is_quad"):
                # Solo filtrar si cumple dimensiones realistas de tapa enrasada y no es borde superior
                if min(bw, bh) >= 20 and bw < (w * 0.45) and bh < (h * 0.28) and y > int(h * 0.25):
                    patch_gray = gray[y:y+bh, x:x+bw]
                    if patch_gray.size > 0 and 70 <= np.mean(patch_gray) <= 210:
                        cv2.drawContours(annotated, [cnt], -1, (255, 200, 0), 2)
                        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (255, 200, 0), 1)
                        draw_obstacle_tag(annotated, (x, y, bw, bh), "Tapa a Nivel (Paso Libre)", color_bgr=(255, 200, 0))
                        continue

            obstacles.append({
                "id": len(obstacles) + 1,
                "bbox": (x, y, bw, bh),
                "area": area,
                "width_px": bw,
                "height_px": bh,
                "approx_size_cm": approx_size_cm,
                "approx_w_cm": approx_w_cm,
                "approx_h_cm": approx_h_cm,
                "location": loc_x,
                "description": obs_desc,
                "aspect_ratio": round(aspect_ratio, 2),
                "centroid": (cx, cy),
                "type": obs_type,
                "short_type": short_type,
                "contour": cnt
            })

            # Dibujar en la máscara binaria final
            cv2.drawContours(obstacle_mask, [cnt], -1, 255, thickness=cv2.FILLED)

            # Dibujar en la imagen anotada
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), COLORS_BGR["OBSTACLE_BOX"], 2)
            cv2.drawContours(annotated, [cnt], -1, COLORS_BGR["CONTOUR"], 2)
            cv2.circle(annotated, (cx, cy), 4, (0, 255, 255), -1)

            # Etiqueta visual informativa con tipo de obstáculo
            label = f"#{len(obstacles)} {short_type}"
            draw_obstacle_tag(annotated, (x, y, bw, bh), label, color_bgr=COLORS_BGR["OBSTACLE_BOX"])

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "method": "Bordes y Morfología (Canny + Bilateral)",
            "obstacles": obstacles,
            "obstacle_count": len(obstacles),
            "obstacle_mask": obstacle_mask,
            "edges": edges_in_roi,
            "annotated_image": annotated,
            "elapsed_ms": round(elapsed_ms, 2)
        }
