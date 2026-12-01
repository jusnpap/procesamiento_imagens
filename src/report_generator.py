"""
Módulo Generador de la Ficha Técnica de Observación Peatonal.
Genera reportes visuales consolidados (mosaico de 4 paneles con metadatos)
y reportes en formato Markdown / HTML listos para revisión humana.
"""

import cv2
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional
from .config import COLORS_BGR


class ObservationReportGenerator:
    """
    Genera fichas técnicas de inspección de accesibilidad urbana.
    """

    @staticmethod
    def generate_composite_image(
        original_bgr: np.ndarray,
        detection_bgr: np.ndarray,
        corridor_bgr: np.ndarray,
        mask_bgr: np.ndarray,
        report_data: Dict[str, Any]
    ) -> np.ndarray:
        """
        Crea un mosaico visual 2x2 de alta calidad con encabezado y ficha técnica incrustada.
        """
        target_w, target_h = 480, 360
        img_orig = cv2.resize(original_bgr, (target_w, target_h))
        img_det = cv2.resize(detection_bgr, (target_w, target_h))
        img_corr = cv2.resize(corridor_bgr, (target_w, target_h))
        
        if len(mask_bgr.shape) == 2:
            mask_3ch = cv2.cvtColor(mask_bgr, cv2.COLOR_GRAY2BGR)
        else:
            mask_3ch = mask_bgr
        img_mask = cv2.resize(mask_3ch, (target_w, target_h))

        # Añadir subtítulos en cada cuadrante
        def add_quadrant_title(img: np.ndarray, text: str) -> np.ndarray:
            out = img.copy()
            cv2.rectangle(out, (0, 0), (target_w, 28), (30, 30, 30), -1)
            cv2.putText(out, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            return out

        q1 = add_quadrant_title(img_orig, "1. Fotografia Original de Acera")
        q2 = add_quadrant_title(img_mask, "2. Segmentacion Binaria de Obstaculos")
        q3 = add_quadrant_title(img_det, "3. Zonas Anotadas y Bounding Boxes")
        q4 = add_quadrant_title(img_corr, "4. Corredor Transitable y Cuello de Botella")

        row1 = np.hstack([q1, q2])
        row2 = np.hstack([q3, q4])
        grid = np.vstack([row1, row2])

        # Dimensiones del mosaico: (target_w * 2, target_h * 2) = (960, 720)
        grid_w = target_w * 2
        
        # Crear lienzo superior (Header) y lienzo inferior (Footer)
        header_h = 100
        footer_h = 70
        canvas_h = header_h + (target_h * 2) + footer_h
        canvas = np.ones((canvas_h, grid_w, 3), dtype=np.uint8) * 245

        # Incrustar el grid
        canvas[header_h:header_h + (target_h * 2), 0:grid_w] = grid

        # Dibujar Header
        cv2.rectangle(canvas, (0, 0), (grid_w, header_h), (25, 35, 45), -1)
        cv2.putText(
            canvas, "RutaAccesible - Ficha Tecnica de Observacion Peatonal",
            (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA
        )

        status = report_data.get("status", "N/A")
        badge_color = COLORS_BGR.get(status, (120, 120, 120))
        cv2.rectangle(canvas, (20, 48), (200, 88), badge_color, -1)
        cv2.putText(
            canvas, f"ESTADO: {status}", (30, 74),
            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA
        )

        min_w = report_data.get("min_clear_meters", 0.0)
        min_pct = report_data.get("min_clear_ratio", 0.0) * 100.0
        obs_count = report_data.get("obstacle_count", 0)
        date_str = report_data.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M"))

        info_line = f"Ancho Minimo: {min_w:.2f} m ({min_pct:.1f}%) | Obstaculos Detectados: {obs_count} | Fecha: {date_str}"
        cv2.putText(
            canvas, info_line, (220, 70),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 240), 1, cv2.LINE_AA
        )

        # Dibujar Footer con la advertencia normativa
        footer_y = header_h + (target_h * 2)
        cv2.rectangle(canvas, (0, footer_y), (grid_w, canvas_h), (230, 230, 230), -1)
        disclaimer = (
            "AVISO LEGAL / REVISION HUMANA: Herramienta computacional asistida basada en Vision Artificial. "
            "No certifica 100% la seguridad ni suple la inspeccion en terreno."
        )
        cv2.putText(
            canvas, disclaimer, (15, footer_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1, cv2.LINE_AA
        )
        norm_text = "Referencia: Norma INEN 2243 / ADA Standards - Ancho libre minimo para silla de ruedas: 0.90 m."
        cv2.putText(
            canvas, norm_text, (15, footer_y + 52),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA
        )

        return canvas

    @staticmethod
    def generate_markdown_report(report_data: Dict[str, Any]) -> str:
        """
        Genera el informe textual en Markdown para descarga o visualización en la app.
        """
        status = report_data.get("status", "DESCONOCIDO")
        timestamp = report_data.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        obs_count = report_data.get("obstacle_count", 0)
        min_meters = report_data.get("min_clear_meters", 0.0)
        min_pct = report_data.get("min_clear_ratio", 0.0) * 100.0
        method_name = report_data.get("method_name", "Método Clásico")
        elapsed_ms = report_data.get("elapsed_ms", 0.0)
        obstacles = report_data.get("obstacles", [])

        status_emoji = "🟢" if status == "ACCESIBLE" else ("🟡" if status == "PRECAUCION" else "🔴")

        md = f"""# 📋 Ficha Técnica de Observación Peatonal - RutaAccesible
**Proyecto:** Análisis Visual de Obstáculos en Aceras (PDI - 6to Semestre)  
**Fecha y Hora de Análisis:** `{timestamp}`  
**Método de Procesamiento:** `{method_name}`  
**Tiempo de Cómputo:** `{elapsed_ms:.1f} ms`  

---

### {status_emoji} Diagnóstico de Accesibilidad: **{status}**

> **Dictamen Asistido:** {report_data.get("status_text", "Inspección completada.")}

| Parámetro Evaluado | Valor Calculado | Valor Normativo Referencial (INEN 2243 / ADA) | Estado |
| :--- | :---: | :---: | :---: |
| **Ancho Libre Mínimo (Cuello de Botella)** | **{min_meters:.2f} m** ({min_pct:.1f}%) | Mínimo $0.90\\text{{ m}}$ (Deseable $\\ge 1.20\\text{{ m}}$) | {"✅ Cumple" if min_meters >= 0.90 else "❌ Incumple"} |
| **Cantidad de Obstáculos Detectados** | **{obs_count}** | $0$ obstáculos en franja transitable | {"✅ Vía Despejada" if obs_count == 0 else "⚠️ Presencia de Elementos"} |

---

### 🔍 Inventario Detallado de Obstáculos Identificados
"""
        if not obstacles:
            md += "\n*No se registraron obstáculos que sobrepasen el umbral mínimo de área en la zona de acera (Vía completamente accesible).*\n"
        else:
            md += "\n| # | Tipo de Obstáculo | Descripción Técnica | Ubicación | Tamaño Estimado (cm) | Dimensiones (px) | Área (px²) | Impacto INEN 2243 |\n"
            md += "| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |\n"
            for obs in obstacles:
                x, y, bw, bh = obs["bbox"]
                obs_type = obs.get("type", "Obstáculo")
                obs_desc = obs.get("description", "Elemento físico en calzada peatonal")
                obs_loc = obs.get("location", "Zona de Acera")
                obs_size = obs.get("approx_size_cm", f"{bw} × {bh} px")
                area_val = int(obs.get("area", bw * bh))
                severity = "🔴 Obstrucción Crítica" if area_val > 1500 else ("🟡 Reducción de Paso" if area_val > 300 else "🟢 Impacto Leve")
                md += f"| {obs['id']} | **{obs_type}** | {obs_desc} | {obs_loc} | **{obs_size}** | {bw}×{bh} px | {area_val:,} | {severity} |\n"

        md += """
---

### ⚠️ Nota de Responsabilidad e Insumo para Investigación
* Esta ficha es generada automáticamente como herramienta de soporte para la priorización de mantenimiento vial e inspección municipal.
* **Limitación Técnica:** La estimación de dimensiones métricas asume una geometría plana del pavimento y un ancho de referencia estándar. Se recomienda validación en terreno mediante odómetro o cinta métrica.
* **Proyección a Tesis:** Esta ficha permite alimentar un banco de datos geo-referenciado para estudiar la variabilidad de la detección bajo diferentes estaciones y sombras urbanas.
"""
        return md

