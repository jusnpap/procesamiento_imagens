# 🚶‍♂️ RutaAccesible: Análisis Visual de Obstáculos en Aceras

Open-source Python computer vision pipeline for sidewalk obstacle detection and pedestrian accessibility auditing (INEN 2243 / ADA).

> **Asignatura:** Procesamiento Digital de Imágenes (PDI)  
> **Carrera:** Computación – Sexto Semestre  
> **Evaluación:** Segunda Parcial  
> **Tema Asignado:** Tema 6 - *RutaAccesible: Análisis visual de obstáculos en aceras*  

---

## 📌 1. Descripción del Proyecto

En entornos urbanos, las aceras presentan con frecuencia irregularidades y obstáculos impredecibles (postes mal ubicados, basura, desniveles, raíces o vehículos) que dificultan o impiden el desplazamiento de personas con movilidad reducida (usuarios de sillas de ruedas, coches de bebé, adultos mayores o personas con bastón).

**RutaAccesible** es una solución computacional asistida basada en técnicas clásicas de **Procesamiento Digital de Imágenes (PDI)** desarrollada en Python. A partir de fotografías de aceras, el sistema:
1. Detecta y delimita **obstáculos físicos y discontinuidades** en la superficie.
2. Calcula métricamente el **ancho libre de paso (corredor transitable)** a lo largo del trayecto.
3. Identifica el **cuello de botella crítico** (sección más angosta de la acera).
4. Emite un dictamen asistido basado en normativas de accesibilidad peatonal (**INEN 2243 / ADA Standards**): `🟢 ACCESIBLE`, `🟡 PRECAUCIÓN`, `🔴 BLOQUEADO`.
5. Genera una **Ficha Técnica de Observación (mosaico de 4 vistas + reporte)** para auditoría humana, dejando explícito que es una herramienta de asistencia y no una certificación automática.

---

## 📐 2. Fundamentos Matemáticos y Pipeline de Procesamiento

```mermaid
flowchart TD
    A["Fotografía de Acera"] --> B["Preprocesamiento: ROI Poligonal / Homografía Cenital"]
    B --> C["Filtro Bilateral / Gaussiano + CLAHE"]
    
    C --> D1["Método 1: Bordes y Geometría\n(Canny + Umbral Adaptativo + Morfología)"]
    C --> D2["Método 2: Colorimetría y Región\n(CIE L*a*b* + HSV + Perfil de Pavimento)"]
    
    D1 --> E["Segmentación y Extracción de Contornos / Bounding Boxes"]
    D2 --> E
    
    E --> F["Módulo de Paso: Análisis de Ancho Libre y Cuello de Botella"]
    F --> G["Ficha Técnica de Observación (Mosaico 4 Vistas + PDF/Markdown)"]
    F --> H["Evaluación Experimental: IoU, Dice, Latencia y Discrepancias"]
```

### A. Corrección de Perspectiva (Transformación Homográfica)
Relaciona el plano oblicuo de la cámara con el plano ortogonal cenital mediante una matriz $\mathbf{H} \in \mathbb{R}^{3 \times 3}$:
$$\begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} \sim \mathbf{H} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$

### B. Filtro Bilateral Espacio-Rango
Preserva discontinuidades estructurales nítidas atenuando la textura rugosa del pavimento:
$$I^{\text{filtered}}(p) = \frac{1}{W_p} \sum_{q \in \Omega} I(q) \cdot \exp\left(-\frac{\|p-q\|^2}{2\sigma_s^2}\right) \cdot \exp\left(-\frac{\|I(p)-I(q)\|^2}{2\sigma_r^2}\right)$$

### C. Detección de Bordes (Canny) y Umbralización Adaptativa
- Magnitud de gradientes mediante operadores Sobel: $G = \sqrt{G_x^2 + G_y^2}$.
- Histéresis con dos umbrales $T_{\text{low}}, T_{\text{high}}$ combinada con umbralización adaptativa Gaussiana local:
  $$T(x, y) = \text{Mean}(V(x, y)) - C$$

### D. Operaciones Morfológicas Matemáticas
- **Clausura ($A \bullet B$):** Fusiona contornos segmentados del obstáculo.
- **Apertura ($A \circ B$):** Elimina ruido impulsivo del asfalto.

### E. Espacios de Color Perceptuales (CIE L\*a\*b\* y HSV)
- Modela la distribución cromática del concreto peatonal $(\mu_L, \mu_a, \mu_b, \sigma_L, \sigma_a, \sigma_b)$ aislando la luminancia $L^*$ de la crominancia $a^*b^*$.
- Detecta obstáculos por distancia espectral e incrementos en el canal de saturación $S$ de HSV.

---

## 📁 3. Estructura del Proyecto

```text
proyecto_final_procesamiento/
│
├── data/
│   ├── raw/                      # Fotografías capturadas en campo
│   ├── processed/                # Salidas y fichas generadas
│   └── samples/                  # Dataset sintético documentado (5 casos urbanos)
│       ├── 01_acera_despejada_accesible.jpg
│       ├── 02_acera_poste_bloqueo.jpg
│       ├── 03_acera_baches_desnivel.jpg
│       ├── 04_acera_basura_escombros.jpg
│       └── 05_acera_sombras_complejas.jpg
│
├── src/
│   ├── __init__.py
│   ├── config.py                 # Parámetros, umbrales y normativas (INEN 2243)
│   ├── preprocessing.py          # Homografía, ROI, Bilateral, CLAHE
│   ├── detector_edges.py         # Método 1: Bordes, Canny, Adaptativo, Morfología
│   ├── detector_color.py         # Método 2: CIE L*a*b*, HSV, perfil de pavimento
│   ├── path_analyzer.py          # Escaneo transversal, ancho libre y semáforo
│   ├── evaluation.py             # Métricas IoU, Coeficiente Dice, mapa discrepancia
│   └── report_generator.py       # Ficha técnica visual (mosaico 4 paneles)
│
├── app.py                        # Aplicación Web Interactiva en Streamlit
├── desktop_app.py                # Aplicación de Escritorio Nativa en Tkinter
├── generate_sample_dataset.py    # Generador de imágenes de prueba urbanas
├── requirements.txt              # Dependencias del proyecto
└── README.md                     # Documentación técnica completa
```

---

## 🚀 4. Guía de Ejecución

### Opción A: Aplicación Web Interactiva (Recomendada para Demostración)
Permite interactuar con sliders en tiempo real, visualizar los 4 cuadrantes, gráficos dinámicos y descargar la ficha técnica:
```bash
streamlit run app.py
```

### Opción B: Aplicación de Escritorio Nativa (Tkinter)
Ejecutable de forma autónoma sin navegador:
```bash
python desktop_app.py
```

### Configurar análisis con Groq Vision (opcional)
El análisis con IA requiere configurar la variable de entorno `GROQ_API_KEY`. En PowerShell:
```powershell
$env:GROQ_API_KEY = "tu_clave_de_groq"
streamlit run app.py
```
Sin esta variable, la aplicación continúa sin el análisis de Groq. No guardes la clave en el código ni la subas al repositorio.

### Regenerar Dataset de Prueba:
```bash
python generate_sample_dataset.py
```

---

## 🔬 5. Evaluación Experimental y Comparativa

El sistema compara rigurosamente dos enfoques técnicos sobre el mismo escenario:

| Criterio | Método 1 (Bordes y Gradientes) | Método 2 (Colorimetría y Región) | Ensamble (Fusión OR) |
| :--- | :---: | :---: | :---: |
| **Técnicas Base** | Canny + Sobel + Adaptativo + Morfología | Perfil CIE L\*a\*b\* + Saturación HSV | Unión lógica de evidencias |
| **Tiempo Medio de Cómputo** | $\approx 50 - 80\text{ ms}$ | $\approx 100 - 140\text{ ms}$ | $\approx 150 - 200\text{ ms}$ |
| **Ventaja Principal** | Alta robustez ante variaciones lumínicas | Alta sensibilidad a objetos de colores vivos | Cobertura integral |
| **Desafío Principal** | Grietas y uniones entre baldosas | Sombras de follaje de árboles | Tiempo acumulado |
| **Métrica de Acuerdo** | **IoU (Jaccard):** Permite cuantificar el solapamiento espacial entre ambos métodos. |

---

## 🎓 6. Propuesta de Tesis / Insumo de Investigación

* **Línea de Investigación:** Visión Artificial y Ciudades Inteligentes (Smart Cities / Accesibilidad Peatonal).
* **Pregunta de Investigación:**  
  *¿En qué medida la combinación de visión clásica por corrección homográfica y segmentación en espacios perceptuales (CIE L\*a\*b\*) permite estimar el ancho libre transitable en aceras con un error métrico inferior al 10% bajo condiciones de iluminación no controlada?*
* **Hipótesis:**  
  La integración de normalización de iluminación adaptativa (CLAHE) junto con la rectificación proyectiva de perspectiva reduce en más del 40% las falsas alarmas originadas por sombras y variaciones del asfalto, posibilitando auditorías de accesibilidad urbana automatizadas y de bajo costo.

---

## ⚖️ 7. Cláusula de Asistencia y Revisión Humana
Este prototipo ha sido concebido como una **herramienta de apoyo asistido** para la detección temprana de irregularidades en la vía pública. **No constituye una certificación pericial de accesibilidad**, requiriéndose la validación de un inspector técnico en terreno para obras civiles o trámites legales.
