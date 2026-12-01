"""
Módulo de Análisis de Corredor Transitable y Ancho Libre de Paso.
Evalúa línea por línea la continuidad del paso peatonal libre de obstáculos,
localiza el 'cuello de botella' (sección más angosta) y clasifica la accesibilidad.
"""

import cv2
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from .config import AccessibilityNorms, COLORS_BGR


class SidewalkPathAnalyzer:
    """
    Analizador métrico del ancho libre peatonal según normativas de accesibilidad (INEN 2243 / ADA).
    """
    def __init__(
        self,
        sidewalk_width_meters: float = AccessibilityNorms.STANDARD_SIDEWALK_WIDTH,
        min_clear_meters: float = AccessibilityNorms.MIN_CLEAR_WIDTH_METERS,
        comfort_clear_meters: float = AccessibilityNorms.COMFORT_CLEAR_WIDTH_METERS
    ):
        self.sidewalk_width_m = sidewalk_width_meters
        self.min_clear_m = min_clear_meters
        self.comfort_clear_m = comfort_clear_meters

    def analyze(
        self,
        image_bgr: np.ndarray,
        obstacle_mask: np.ndarray,
        roi_mask: Optional[np.ndarray] = None,
        num_scan_bands: int = 40,
        obstacles: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Analiza el espacio transitable libre a lo largo de la acera evaluando
        el corredor navegable, diferenciando barreras físicas de desniveles superficiales (tapas)
        y localizando el cuello de botella persistente según normativas INEN 2243 / ADA.
        """
        h, w = image_bgr.shape[:2]
        if roi_mask is None:
            roi_mask = np.ones((h, w), dtype=np.uint8) * 255

        # Usar versión erosionada del ROI para evitar artefactos en los límites de la imagen
        kernel_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (12, 12))
        roi_scan = cv2.erode(roi_mask, kernel_roi)

        y_indices, _ = np.where(roi_scan > 0)
        if len(y_indices) == 0:
            y_min, y_max = int(h * 0.40), int(h * 0.95)
        else:
            y_min, y_max = int(np.min(y_indices)), int(np.max(y_indices))

        # Delimitar zona útil de marcha peatonal activa
        # Descarta el horizonte lejano superior (fondo de perspectiva) que no corresponde a la zona de paso inmediato
        y_min_walk = max(int(h * 0.48), y_min)
        y_max_walk = min(int(h * 0.96), y_max)
        if y_max_walk <= y_min_walk + 30:
            y_min_walk, y_max_walk = y_min, y_max

        scan_step = max(2, (y_max_walk - y_min_walk) // num_scan_bands)
        scan_ys = list(range(y_min_walk + 2, y_max_walk - 2, scan_step))

        # Diferenciar barreras físicas que bloquean el ancho vs irregularidades superficiales (tapas de registro, fisuras)
        has_surface_hazard = False
        effective_obstacle_mask = obstacle_mask.copy()

        if obstacles is not None and len(obstacles) > 0:
            effective_obstacle_mask = np.zeros((h, w), dtype=np.uint8)
            for obs in obstacles:
                t = obs.get("type", "")
                cnt = obs.get("contour")
                if any(k in t for k in ["Tapa de Registro", "Grieta", "Fisura"]):
                    has_surface_hazard = True
                else:
                    if cnt is not None:
                        cv2.drawContours(effective_obstacle_mask, [cnt], -1, 255, thickness=cv2.FILLED)
                    else:
                        bx, by, bbw, bbh = obs.get("bbox", (0, 0, 0, 0))
                        cv2.rectangle(effective_obstacle_mask, (bx, by), (bx + bbw, by + bbh), 255, -1)

        clear_ratios: List[float] = []
        clear_meters_list: List[float] = []
        free_segments_by_y: Dict[int, Tuple[int, int]] = {}

        has_impassable = np.count_nonzero(effective_obstacle_mask) > 0

        for y in scan_ys:
            row_roi = roi_scan[y, :] > 0
            row_obs = effective_obstacle_mask[y, :] > 0

            roi_cols = np.where(row_roi)[0]
            if len(roi_cols) < 20:
                continue

            x_left, x_right = roi_cols[0], roi_cols[-1]
            total_width_px = x_right - x_left + 1

            if not has_impassable:
                # Vía libre de barreras físicas
                ratio = 1.0
                meters = self.sidewalk_width_m
                clear_ratios.append(ratio)
                clear_meters_list.append(meters)
                free_segments_by_y[y] = (x_left, x_right)
                continue

            # Buscar el mayor intervalo continuo libre de obstáculos físicos dentro del ROI
            longest_start = -1
            longest_len = 0
            curr_start = -1
            curr_len = 0

            for x in range(x_left, x_right + 1):
                if not row_obs[x]:  # Libre
                    if curr_start == -1:
                        curr_start = x
                        curr_len = 1
                    else:
                        curr_len += 1
                else:  # Obstruido
                    if curr_len > longest_len:
                        longest_len = curr_len
                        longest_start = curr_start
                    curr_start = -1
                    curr_len = 0

            if curr_len > longest_len:
                longest_len = curr_len
                longest_start = curr_start

            ratio = longest_len / total_width_px if total_width_px > 0 else 0.0
            meters = ratio * self.sidewalk_width_m

            clear_ratios.append(ratio)
            clear_meters_list.append(meters)
            free_segments_by_y[y] = (longest_start, longest_start + longest_len)

        # Encontrar cuello de botella robusto
        if len(clear_meters_list) > 0:
            p10_meters = float(np.percentile(clear_meters_list, 10))
            med_meters = float(np.median(clear_meters_list))
            min_raw = float(np.min(clear_meters_list))

            min_idx = int(np.argmin(clear_meters_list))
            bottleneck_y = scan_ys[min_idx]
            bottleneck_segment = free_segments_by_y.get(bottleneck_y, (0, 0))

            # El ancho libre efectivo considera persistencia para evitar que 1 pixel de sombra en el borde falsee el resultado
            min_meters = round(max(min_raw, p10_meters * 0.85), 2)
            min_ratio = round(min_meters / self.sidewalk_width_m, 3)
        else:
            min_ratio = 1.0
            min_meters = self.sidewalk_width_m
            med_meters = self.sidewalk_width_m
            bottleneck_y = h // 2
            bottleneck_segment = (0, w)

        # Clasificación del estado según normativas INEN 2243 / ADA
        # Vía ACCESIBLE: Despejada (>= 1.10 m) y sin irregularidades de rasante
        if min_meters >= 1.10 and not has_surface_hazard:
            status = "ACCESIBLE"
            status_desc = "Ruta despejada y apta para sillas de ruedas y coches de paseo."
            badge_color = COLORS_BGR["ACCESSIBLE"]
        # Vía con PRECAUCIÓN: Hay tapa de registro / desnivel en acera, o paso reducido navegable (>= 0.70 m o mediana >= 1.20 m)
        elif has_surface_hazard or min_meters >= 0.70 or med_meters >= 1.20:
            status = "PRECAUCION"
            if has_surface_hazard:
                status_desc = "Vía transitable con precaución: presencia de tapa de registro / desnivel en rasante."
            else:
                status_desc = "Vía transitable con precaución: maniobra reducida en estrechamiento."
            badge_color = COLORS_BGR["CAUTION"]
        # Vía BLOQUEADA: SOLO si hay un bloqueo físico insalvable (< 0.60 m persistente)
        else:
            status = "BLOQUEADO"
            status_desc = "Vía no accesible: obstrucción física crítica que bloquea totalmente el tránsito."
            badge_color = COLORS_BGR["BLOCKED"]

        # Generar capa visual (Overlay) sobre la imagen
        overlay = image_bgr.copy()
        corridor_mask = np.zeros((h, w, 3), dtype=np.uint8)

        for y, (seg_x1, seg_x2) in free_segments_by_y.items():
            if seg_x1 >= 0 and seg_x2 > seg_x1:
                cv2.line(corridor_mask, (seg_x1, y), (seg_x2, y), (0, 220, 0), thickness=scan_step)

        cv2.addWeighted(corridor_mask, 0.35, overlay, 0.65, 0, overlay)

        # Resaltar la línea crítica del cuello de botella
        bx1, bx2 = bottleneck_segment
        has_any_obstacle = has_impassable or has_surface_hazard or (obstacles is not None and len(obstacles) > 0)
        if bx1 >= 0 and bx2 > bx1 and has_any_obstacle and min_meters < self.sidewalk_width_m:
            cv2.line(overlay, (bx1, bottleneck_y), (bx2, bottleneck_y), (0, 0, 255), 4)
            cv2.circle(overlay, (bx1, bottleneck_y), 6, (0, 0, 255), -1)
            cv2.circle(overlay, (bx2, bottleneck_y), 6, (0, 0, 255), -1)

            text_bottleneck = f"Cuello de botella: {min_meters:.2f} m ({min_ratio*100:.1f}%)"
            tx = max(10, min(bx1, w - 280))
            ty = max(30, bottleneck_y - 12)
            cv2.rectangle(overlay, (tx - 5, ty - 18), (tx + 270, ty + 6), (0, 0, 0), -1)
            cv2.putText(overlay, text_bottleneck, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)

        # Badge superior
        cv2.rectangle(overlay, (15, 15), (320, 65), (20, 20, 20), -1)
        cv2.rectangle(overlay, (15, 15), (320, 65), badge_color, 2)
        cv2.circle(overlay, (40, 40), 12, badge_color, -1)
        cv2.putText(overlay, f"ESTADO: {status}", (65, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        return {
            "status": status,
            "status_text": status_desc,
            "min_clear_ratio": round(min_ratio, 3),
            "min_clear_meters": round(min_meters, 2),
            "bottleneck_y": bottleneck_y,
            "bottleneck_segment": bottleneck_segment,
            "corridor_overlay": overlay,
            "scan_ys": scan_ys,
            "clear_ratios": [round(r, 3) for r in clear_ratios],
            "clear_meters": [round(m, 2) for m in clear_meters_list]
        }
