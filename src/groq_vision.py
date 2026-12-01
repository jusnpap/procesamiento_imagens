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
    max_dim: int = 512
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

    # Codificar en JPEG ligero para transferencia ultrarrápida
    success, buffer = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not success:
        return {"success": False, "error": "Fallo al codificar imagen"}

    b64_str = base64.b64encode(buffer).decode("utf-8")

    prompt = (
        "Eres un experto en accesibilidad peatonal urbana (INEN 2243) y visión artificial. "
        "Analiza esta fotografía de calle/acera. "
        "1) ¿En qué parte de la imagen se ubica la acera/vereda peatonal principal? Responde 'izquierda', 'centro' o 'derecha'. "
        "2) Diagnostica la calidad de imagen: ¿está borrosa? ¿Es desenfoque óptico (fuera de foco) o desenfoque por movimiento? "
        "3) Identifica qué obstáculos físicos hay sobre la acera (ejemplos: 'bolardos', 'postes', 'baches', 'desniveles', 'mesas/sillas', 'autos', 'basura', o 'ninguno/despejada'). "
        "4) Determina una clasificación concisa principal para el obstáculo. "
        "Responde ESTRICTAMENTE en formato JSON plano sin bloques markdown adicionales:\n"
        "{\n"
        '  "lado_acera": "izquierda",\n'
        '  "borrosa": true,\n'
        '  "tipo_desenfoque": "optico",\n'
        '  "obstaculos": ["bolardos"],\n'
        '  "clasificacion": "Bolardos / Postes Verticales",\n'
        '  "resumen": "Explicación breve de 1 o 2 oraciones."\n'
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
        "max_tokens": 250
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
