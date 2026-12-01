"""
Módulo de Integración Multimodal con Groq Vision (Qwen 3.8-27B Vision).
Proporciona análisis semántico automático de obstáculos (bolardos, postes, baches, mesas)
y diagnóstico asistido por IA para corrección de desenfoque óptico o por movimiento.
"""

import os
import json
import base64
import urllib.request
import urllib.error
import cv2
import numpy as np
from typing import Dict, Any, Optional

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "qwen/qwen3.8-27b"


def analyze_image_with_groq(
    image_bgr: np.ndarray,
    api_key: Optional[str] = None,
    max_dim: int = 1024
) -> Dict[str, Any]:
    """
    Envía la imagen a Groq Vision para:
    1. Diagnosticar automáticamente si está borrosa y su tipo (óptico vs movimiento).
    2. Identificar semánticamente qué obstáculos hay (bolardos, postes, baches, desniveles, etc.).
    3. Retornar un diagnóstico estructurado JSON.
    """
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        return {
            "success": False,
            "borrosa": False,
            "tipo_desenfoque": "ninguno",
            "obstaculos": [],
            "clasificacion": "No disponible (sin API Key)",
            "resumen": "API Key no configurada.",
            "elapsed_ms": 0.0
        }

    h, w = image_bgr.shape[:2]
    scale = float(max_dim) / max(h, w) if max(h, w) > max_dim else 1.0
    if scale < 1.0:
        resized = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        resized = image_bgr

    # Mantener detalle suficiente para separar objetos cercanos en escenas urbanas.
    success, buffer = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not success:
        return {"success": False, "error": "Fallo al codificar imagen"}

    b64_str = base64.b64encode(buffer).decode("utf-8")

    prompt = (
        "Analiza la foto como inspector de accesibilidad peatonal. Examina la acera con detalle. "
        "No agrupes objetos distintos bajo nombres generales como mobiliario urbano: "
        "si ves una mesa, responde mesa; si ves un poste, responde poste. "
        "Reconoce solo objetos visibles y distingue estas clases cuando corresponda: mesa, silla, "
        "poste, bolardo, motocicleta, automóvil, basura, bache/desnivel, cono u otro obstáculo. "
        "Para cada obstáculo visible sobre la acera devuelve una caja aproximada [x1,y1,x2,y2] "
        "con coordenadas enteras normalizadas de 0 a 1000 respecto al ancho y alto de toda la imagen. "
        "Incluye cajas separadas para objetos diferentes; no inventes cajas si no puedes ubicar el objeto. "
        "Devuelve como máximo 12 objetos, confianza entre 0 y 1, y un nombre de clase corto en español. "
        "Indica también en qué lado está la acera y si la imagen está borrosa. "
        "Responde solo JSON válido, sin markdown, con esta estructura exacta:\n"
        "{\n"
        '  "lado_acera": "izquierda|centro|derecha|incierto",\n'
        '  "borrosa": false,\n'
        '  "tipo_desenfoque": "ninguno|optico|movimiento",\n'
        '  "obstaculos": ["mesa", "poste"],\n'
        '  "detecciones": [{"tipo": "mesa", "bbox_1000": [100, 200, 400, 700], "confianza": 0.85}],\n'
        '  "clasificacion": "Mesa y poste",\n'
        '  "resumen": "Descripción breve de lo visible en la acera."\n'
        "}"
    )

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}}
                ]
            }
        ],
        "temperature": 0.1,
        "max_tokens": 450
    }

    req = urllib.request.Request(
        GROQ_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "RutaAccesible-Vision/1.0"
        }
    )

    t0 = cv2.getTickCount()
    try:
        with urllib.request.urlopen(req, timeout=12.0) as response:
            t_ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
            data = json.loads(response.read().decode("utf-8"))
            raw_content = data["choices"][0]["message"]["content"].strip()

            # Extraer JSON limpio si viene rodeado de bloques de código
            if "```" in raw_content:
                parts = raw_content.split("```")
                for p in parts:
                    p = p.strip()
                    if p.startswith("json"):
                        p = p[4:].strip()
                    if p.startswith("{") and p.endswith("}"):
                        raw_content = p
                        break

            parsed = json.loads(raw_content)
            parsed["detecciones"] = _normalize_detections(parsed.get("detecciones", []))
            parsed["success"] = True
            parsed["elapsed_ms"] = round(t_ms, 1)
            return parsed

    except urllib.error.HTTPError as e:
        err_msg = e.read().decode("utf-8")[:200]
        return {
            "success": False,
            "error": f"HTTP {e.code}: {err_msg}",
            "borrosa": False,
            "tipo_desenfoque": "ninguno",
            "obstaculos": [],
            "clasificacion": "Error de API",
            "resumen": "No se pudo conectar con Groq Vision.",
            "elapsed_ms": 0.0
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "borrosa": False,
            "tipo_desenfoque": "ninguno",
            "obstaculos": [],
            "clasificacion": "Error de Conexión",
            "resumen": str(e),
            "elapsed_ms": 0.0
        }


def _normalize_detections(detections: Any) -> list[Dict[str, Any]]:
    """Valida cajas normalizadas devueltas por el modelo antes de dibujarlas."""
    if not isinstance(detections, list):
        return []

    normalized = []
    for detection in detections[:12]:
        if not isinstance(detection, dict):
            continue
        bbox = detection.get("bbox_1000")
        label = str(detection.get("tipo", "")).strip()[:48]
        if not label or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            coords = [int(round(float(value))) for value in bbox]
            confidence = float(detection.get("confianza", 0.0))
        except (TypeError, ValueError, OverflowError):
            continue
        x1, y1, x2, y2 = [min(1000, max(0, value)) for value in coords]
        if x2 - x1 < 5 or y2 - y1 < 5:
            continue
        if not np.isfinite(confidence):
            confidence = 0.0
        normalized.append({
            "tipo": label,
            "bbox_1000": [x1, y1, x2, y2],
            "confianza": min(1.0, max(0.0, confidence))
        })
    return normalized


def draw_groq_detections(image_bgr: np.ndarray, detections: list[Dict[str, Any]]) -> np.ndarray:
    """Dibuja cajas semánticas aproximadas sin alterar la imagen original."""
    annotated = image_bgr.copy()
    height, width = annotated.shape[:2]
    color = (255, 190, 0)
    for detection in _normalize_detections(detections):
        x1n, y1n, x2n, y2n = detection["bbox_1000"]
        x1, x2 = round(x1n * width / 1000), round(x2n * width / 1000)
        y1, y2 = round(y1n * height / 1000), round(y2n * height / 1000)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{detection['tipo']} {detection['confianza']:.0%}"
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_top = max(0, y1 - text_height - 10)
        cv2.rectangle(annotated, (x1, label_top), (x1 + text_width + 8, label_top + text_height + 8), color, -1)
        cv2.putText(
            annotated, label, (x1 + 4, label_top + text_height + 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA
        )
    return annotated
