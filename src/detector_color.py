"""
Método 2 de Detección: Basado en Espacios de Color (HSV / CIE L*a*b*) y Segmentación de Regiones.
Modela la firma cromática del pavimento transitable y detecta anomalías
(objetos coloreados, bolsas de basura, conos, charcos, desniveles y vegetación invasiva).
"""

import time
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from .config import ColorMethodDefaults, COLORS_BGR, classify_obstacle, draw_obstacle_tag
from .preprocessing import apply_noise_reduction


class ColorRegionObstacleDetector:
    """
    Detector de obstáculos mediante segmentación por colorimetría y contraste espectral.
    """
    def __init__(
        self,
        lab_tolerance_l: int = ColorMethodDefaults.LAB_L_TOLERANCE,
        lab_tolerance_a: int = ColorMethodDefaults.LAB_A_TOLERANCE,
        lab_tolerance_b: int = ColorMethodDefaults.LAB_B_TOLERANCE,
        sat_min: int = ColorMethodDefaults.HSV_SAT_MIN_OBSTACLE,
        val_min: int = ColorMethodDefaults.HSV_VAL_MIN_OBSTACLE,
        morph_ksize: int = ColorMethodDefaults.MORPH_KERNEL_SIZE,
        morph_iters: int = ColorMethodDefaults.MORPH_ITERATIONS,
        min_area: int = ColorMethodDefaults.MIN_CONTOUR_AREA,
        filter_flush_covers: bool = True
    ):
        self.lab_tol_l = lab_tolerance_l
        self.lab_tol_a = lab_tolerance_a
        self.lab_tol_b = lab_tolerance_b
        self.sat_min = sat_min
        self.val_min = val_min
        self.morph_ksize = morph_ksize
        self.morph_iters = morph_iters
        self.min_area = min_area
        self.filter_flush_covers = filter_flush_covers

    def estimate_pavement_profile(
        self,
        image_bgr: np.ndarray,
        sample_box: Optional[Tuple[int, int, int, int]] = None,
        sample_pos_pct: Optional[Tuple[float, float]] = None,
        roi_mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
        """
        Calcula la firma cromática media (L*, a*, b*), su desviación estándar y referencia HSV
        de una zona de referencia del pavimento. Si no se especifica una caja, evalúa
        posiciones candidatas en el tercio inferior del corredor para seleccionar automáticamente
        la región más homogénea y representativa de la acera.
        """
        h, w = image_bgr.shape[:2]
        if sample_box is not None:
            bx1, by1, bw, bh = sample_box
            bx2, by2 = bx1 + bw, by1 + bh
        elif sample_pos_pct is not None:
            sx, sy = sample_pos_pct
            bw, bh = int(w * 0.16), int(h * 0.12)
            bx1 = max(0, min(w - bw, int(w * sx - bw / 2)))
            by1 = max(0, min(h - bh, int(h * sy - bh / 2)))
            bx2, by2 = bx1 + bw, by1 + bh
        else:
            # Selección automática: evalúa cuadrantes inferiores (Derecha, Centro, Izquierda)
            # y elige la región con menor varianza (mayor homogeneidad) que no esté en oscuridad extrema.
            best_box = None
            best_score = float("inf")
            for x_cand in [0.50, 0.70, 0.30]:
                bw, bh = int(w * 0.16), int(h * 0.12)
                bx1_c = max(0, min(w - bw, int(w * x_cand - bw / 2)))
                by1_c = int(h * 0.80)
                bx2_c = bx1_c + bw
                by2_c = by1_c + bh
                patch = image_bgr[by1_c:by2_c, bx1_c:bx2_c]
                if patch.size == 0:
                    continue
                patch_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
                std = np.std(patch_lab, axis=(0, 1))
                mean = np.mean(patch_lab, axis=(0, 1))
                # Penalizar sombras profundas (L < 30) para priorizar pavimento visible
                brightness_penalty = 60.0 if mean[0] < 30 else 0.0
                score = np.sum(std) + brightness_penalty
                if score < best_score:
                    best_score = score
                    best_box = (bx1_c, by1_c, bx2_c, by2_c)

            if best_box is not None:
                bx1, by1, bx2, by2 = best_box
            else:
                bx1, by1 = int(w * 0.40), int(h * 0.82)
                bx2, by2 = int(w * 0.60), int(h * 0.95)

        roi = image_bgr[by1:by2, bx1:bx2]
        lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mean_lab = np.mean(lab_roi, axis=(0, 1))
        std_lab = np.std(lab_roi, axis=(0, 1))
        ref_hsv = np.mean(hsv_roi, axis=(0, 1))
        used_box = (bx1, by1, bx2 - bx1, by2 - by1)
        return mean_lab, std_lab, ref_hsv, used_box

    def detect(
        self,
        image_bgr: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
        sample_box: Optional[Tuple[int, int, int, int]] = None,
        sample_pos_pct: Optional[Tuple[float, float]] = None
    ) -> Dict[str, Any]:
        """
        Ejecuta la detección por color y región:
        1. Modela el color del pavimento peatonal en CIE L*a*b*.
        2. Detecta píxeles anómalos o de alta saturación cromática adaptada.
        3. Enmascara con ROI erosionado para no capturar el borde exterior.
        4. Agrupa en componentes conexas y filtra por morfología.
        """
        t_start = time.perf_counter()
        h, w = image_bgr.shape[:2]
        total_roi_area = np.count_nonzero(roi_mask) if roi_mask is not None else (h * w)

        # 1. Suavizado bilateral para reducir grano sin difuminar bordes
        smoothed = apply_noise_reduction(image_bgr, method="bilateral", bilateral_d=9, bilateral_sigma_color=75, bilateral_sigma_space=75)

        # 2. Conversión a espacios CIE L*a*b* y HSV
        lab_img = cv2.cvtColor(smoothed, cv2.COLOR_BGR2LAB)
        hsv_img = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)

        # 3. Modelado de pavimento de referencia
        mean_lab, std_lab, ref_hsv, sample_box_used = self.estimate_pavement_profile(
            smoothed, sample_box=sample_box, sample_pos_pct=sample_pos_pct, roi_mask=roi_mask
        )

        # Tolerancias cromáticas con margen adaptativo según varianza del suelo
        tol_l = max(float(self.lab_tol_l), 45.0)
        tol_a = max(float(self.lab_tol_a), float(std_lab[1]) * 1.5)
        tol_b = max(float(self.lab_tol_b), float(std_lab[2]) * 1.5)

        # En el límite superior de L*, el pavimento iluminado por farolas o sol puede tener
        # mayor luminancia sin representar un obstáculo físico. Margen superior dinámico:
        upper_tol_l = max(tol_l, 70.0)

        lower_lab = np.array([
            max(0, mean_lab[0] - tol_l),
            max(0, mean_lab[1] - tol_a),
            max(0, mean_lab[2] - tol_b)
        ], dtype=np.uint8)

        upper_lab = np.array([
            min(255, mean_lab[0] + upper_tol_l),
            min(255, mean_lab[1] + tol_a),
            min(255, mean_lab[2] + tol_b)
        ], dtype=np.uint8)

        # Suelo transitable vs anomalías cromáticas
        pavement_mask = cv2.inRange(lab_img, lower_lab, upper_lab)
        anomaly_mask = cv2.bitwise_not(pavement_mask)

        # Canal de Saturación HSV Adaptativo:
        # Si la acera ya está iluminada con luz cálida/saturada (lámparas de sodio o adoquín rojo),
        # no marcar alta saturación como obstáculo; si es asfalto/concreto gris (S baja),
        # sí destacar objetos plásticos o de colores vivos.
        sat_channel = hsv_img[:, :, 1]
        ref_sat = ref_hsv[1]
        if ref_sat < 75:
            sat_threshold = max(self.sat_min, int(ref_sat + 35))
            _, high_sat_mask = cv2.threshold(sat_channel, sat_threshold, 255, cv2.THRESH_BINARY)
            # Evitar falsos positivos si la saturación domina más del 45% del corredor
            if roi_mask is not None and np.mean(high_sat_mask[roi_mask > 0]) > 0.45:
                high_sat_mask = np.zeros((h, w), dtype=np.uint8)
        else:
            # En iluminación saturada (sodio), detectar elementos con discrepancia fuerte de saturación
            sat_diff = np.abs(sat_channel.astype(np.int16) - int(ref_sat)).astype(np.uint8)
            _, high_sat_mask = cv2.threshold(sat_diff, 80, 255, cv2.THRESH_BINARY)
            if roi_mask is not None and np.mean(high_sat_mask[roi_mask > 0]) > 0.40:
                high_sat_mask = np.zeros((h, w), dtype=np.uint8)

        obstacle_candidates = cv2.bitwise_or(anomaly_mask, high_sat_mask)

        # Aplicar ROI erosionado
        if roi_mask is not None:
            kernel_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            roi_eroded = cv2.erode(roi_mask, kernel_roi)
            obstacle_candidates = cv2.bitwise_and(obstacle_candidates, obstacle_candidates, mask=roi_eroded)
        else:
            roi_eroded = np.ones((h, w), dtype=np.uint8) * 255

        # Salvaguarda de inversión: Si los candidatos a obstáculo cubren >70% del ROI,
        # significa que la acera fue erróneamente rotulada como anomalía (ej. muestra en sombra).
        # Invertimos para preservar la masa principal como pavimento transitable.
        cand_count = np.count_nonzero(obstacle_candidates)
        roi_count = np.count_nonzero(roi_eroded)
        if roi_count > 0 and (cand_count / roi_count) > 0.70:
            obstacle_candidates = cv2.bitwise_and(cv2.bitwise_not(obstacle_candidates), roi_eroded)

        # 4. Morfología Matemática: Apertura (eliminar granos) + Cierre (rellenar bultos)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (self.morph_ksize, self.morph_ksize))
        cleaned = cv2.morphologyEx(obstacle_candidates, cv2.MORPH_OPEN, kernel_open, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close, iterations=self.morph_iters)

        # 5. Extracción de Contornos
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        obstacles: List[Dict[str, Any]] = []
        annotated = image_bgr.copy()
        final_mask = np.zeros((h, w), dtype=np.uint8)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Descartar ruido pequeño o fondos masivos que exceden el 25% del corredor
            if area < self.min_area or area > (total_roi_area * 0.25):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect_ratio = float(bw) / bh if bh > 0 else 0

            # Descartar regiones excesivamente anchas que corresponden al fondo lejano o caída de iluminación
            if bw > (w * 0.65) and bh > (h * 0.30):
                continue

            # Descartar juntas de dilatación o ranuras superficiales delgadas
            if (bh <= 14 and aspect_ratio > 3.0) or (bw <= 14 and (bh / bw if bw > 0 else 0) > 3.0 and bh < 70):
                continue

            # Clasificación geométrica y fotométrica detallada
            patch_bgr = image_bgr[y:y+bh, x:x+bw] if y+bh <= h and x+bw <= w else None
            patch_gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) if patch_bgr is not None and patch_bgr.size > 0 else None
            info = classify_obstacle(cnt, (x, y, bw, bh), (h, w), gray_image=patch_gray, color_image=image_bgr)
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
                if min(bw, bh) >= 20 and bw < (w * 0.45) and bh < (h * 0.28) and y > int(h * 0.25):
                    if patch_gray is not None and 70 <= np.mean(patch_gray) <= 210:
                        cv2.drawContours(annotated, [cnt], -1, (255, 200, 0), 2)
                        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (255, 200, 0), 1)
                        draw_obstacle_tag(annotated, (x, y, bw, bh), "Tapa a Nivel (Paso Libre)", color_bgr=(255, 200, 0))
                        continue

            # Filtrar conos de luz o parches de iluminación directa (farolas / sol) sobre el pavimento.
            # Se identifican por: misma cromaticidad que la acera (distancia euclidiana en a*, b* < 9)
            # y mayor luminancia que la referencia en sombra (L_patch > L_ref). No es un obstáculo físico.
            if patch_bgr is not None and patch_bgr.size > 0:
                patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)
                patch_mean_lab = np.mean(patch_lab, axis=(0, 1))
                chroma_dist = np.sqrt((patch_mean_lab[1] - mean_lab[1])**2 + (patch_mean_lab[2] - mean_lab[2])**2)
                l_diff = patch_mean_lab[0] - mean_lab[0]
                if chroma_dist < 9.0 and l_diff > 12.0:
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

            cv2.drawContours(final_mask, [cnt], -1, 255, thickness=cv2.FILLED)
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), COLORS_BGR["OBSTACLE_BOX"], 2)
            cv2.drawContours(annotated, [cnt], -1, (255, 128, 0), 2)
            cv2.circle(annotated, (cx, cy), 4, (0, 255, 0), -1)

            # Etiqueta visual informativa con tipo de obstáculo
            label = f"#{len(obstacles)} {short_type}"
            draw_obstacle_tag(annotated, (x, y, bw, bh), label, color_bgr=COLORS_BGR["OBSTACLE_BOX"])

        # Dibujar recuadro de calibración de referencia de acera
        bx, by, bw, bh = sample_box_used
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (255, 255, 0), 2)
        cv2.putText(
            annotated, "Ref. Pavimento", (bx, max(15, by - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1, cv2.LINE_AA
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "method": "Colorimetría y Región (CIE L*a*b* + HSV)",
            "obstacles": obstacles,
            "obstacle_count": len(obstacles),
            "obstacle_mask": final_mask,
            "pavement_mask": pavement_mask,
            "high_sat_mask": high_sat_mask,
            "annotated_image": annotated,
            "sample_box": sample_box_used,
            "pavement_profile": {
                "mean_lab": [round(float(v), 1) for v in mean_lab],
                "ref_sat": round(float(ref_sat), 1)
            },
            "elapsed_ms": round(elapsed_ms, 2)
        }
