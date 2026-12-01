"""
RutaAccesible - Aplicación de Escritorio Nativa en Tkinter.
Proporciona una interfaz gráfica de escritorio complementaria e independiente
para la ejecución sin requerir servidor web local.
"""

import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

from src.config import AccessibilityNorms, EdgeMethodDefaults
from src.preprocessing import apply_roi_mask
from src.detector_edges import EdgeObstacleDetector
from src.detector_color import ColorRegionObstacleDetector
from src.path_analyzer import SidewalkPathAnalyzer
from src.report_generator import ObservationReportGenerator


class RutaAccesibleDesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("RutaAccesible - Análisis Visual de Obstáculos en Aceras")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)

        # Estado interno
        self.current_image_path = "data/samples/02_acera_poste_bloqueo.jpg"
        self.cv_image = None
        self.processed_composite = None

        self._build_ui()
        self.load_image(self.current_image_path)

    def _build_ui(self):
        # Header Frame
        header = tk.Frame(self.root, bg="#1E3A8A", height=60)
        header.pack(fill=tk.X)
        lbl_title = tk.Label(
            header, text="🚶‍♂️ RutaAccesible - Sistema Asistido de Accesibilidad en Aceras",
            font=("Segoe UI", 16, "bold"), fg="white", bg="#1E3A8A"
        )
        lbl_title.pack(side=tk.LEFT, padx=20, pady=15)

        # Main Split
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left Controls Frame
        left_frame = ttk.LabelFrame(main_paned, text="Controles y Parámetros", width=320)
        main_paned.add(left_frame, weight=0)

        # Botones de Carga
        btn_frame = ttk.Frame(left_frame)
        btn_frame.pack(fill=tk.X, padx=10, pady=8)

        btn_load = ttk.Button(btn_frame, text="📂 Cargar Imagen...", command=self.browse_image)
        btn_load.pack(fill=tk.X, pady=4)

        # Selector de Muestras
        ttk.Label(left_frame, text="Muestras Preinstaladas:").pack(anchor=tk.W, padx=10, pady=(8, 2))
        self.combo_samples = ttk.Combobox(
            left_frame,
            values=[
                "01_acera_despejada_accesible.jpg",
                "02_acera_poste_bloqueo.jpg",
                "03_acera_baches_desnivel.jpg",
                "04_acera_basura_escombros.jpg",
                "05_acera_sombras_complejas.jpg"
            ],
            state="readonly"
        )
        self.combo_samples.current(1)
        self.combo_samples.pack(fill=tk.X, padx=10, pady=4)
        self.combo_samples.bind("<<ComboboxSelected>>", self.on_sample_selected)

        # Selector de Método
        ttk.Label(left_frame, text="Método de Detección:").pack(anchor=tk.W, padx=10, pady=(12, 2))
        self.combo_method = ttk.Combobox(
            left_frame,
            values=[
                "Método 1: Bordes (Canny + Adaptativo)",
                "Método 2: Colorimetría (CIE L*a*b* + HSV)",
                "Ensamble (Fusión OR)"
            ],
            state="readonly"
        )
        self.combo_method.current(0)
        self.combo_method.pack(fill=tk.X, padx=10, pady=4)

        # Sliders
        ttk.Label(left_frame, text="Canny Umbral Superior:").pack(anchor=tk.W, padx=10, pady=(10, 2))
        self.scale_canny = ttk.Scale(left_frame, from_=50, to=250, value=120)
        self.scale_canny.pack(fill=tk.X, padx=10)

        ttk.Label(left_frame, text="Área Mínima de Obstáculo:").pack(anchor=tk.W, padx=10, pady=(10, 2))
        self.scale_area = ttk.Scale(left_frame, from_=100, to=1500, value=300)
        self.scale_area.pack(fill=tk.X, padx=10)

        btn_process = ttk.Button(left_frame, text="⚡ Ejecutar Análisis", command=self.process_current_image)
        btn_process.pack(fill=tk.X, padx=10, pady=16)

        btn_save = ttk.Button(left_frame, text="💾 Guardar Ficha PNG", command=self.save_composite)
        btn_save.pack(fill=tk.X, padx=10, pady=4)

        # Resultados Info
        self.info_text = tk.Text(left_frame, height=12, wrap=tk.WORD, font=("Consolas", 9), bg="#F8FAFC")
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Right Display Frame
        right_frame = ttk.LabelFrame(main_paned, text="Visualización de la Ficha Técnica de Observación (4 Vistas)")
        main_paned.add(right_frame, weight=1)

        self.canvas = tk.Label(right_frame, bg="#111827")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def browse_image(self):
        f = filedialog.askopenfilename(filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp")])
        if f:
            self.load_image(f)

    def on_sample_selected(self, event=None):
        filename = self.combo_samples.get()
        p = os.path.join("data/samples", filename)
        if os.path.exists(p):
            self.load_image(p)

    def load_image(self, path: str):
        self.current_image_path = path
        self.cv_image = cv2.imread(path)
        if self.cv_image is not None:
            self.process_current_image()

    def process_current_image(self):
        if self.cv_image is None:
            return

        method_idx = self.combo_method.current()
        canny_val = int(self.scale_canny.get())
        area_val = int(self.scale_area.get())

        _, roi_mask = apply_roi_mask(self.cv_image)

        # Detectar
        if method_idx == 0:  # Bordes
            det = EdgeObstacleDetector(canny_high=canny_val, min_area=area_val)
            res = det.detect(self.cv_image, roi_mask)
            mask = res["obstacle_mask"]
        elif method_idx == 1:  # Color
            det = ColorRegionObstacleDetector(min_area=area_val)
            res = det.detect(self.cv_image, roi_mask)
            mask = res["obstacle_mask"]
        else:  # Ensamble
            det1 = EdgeObstacleDetector(canny_high=canny_val, min_area=area_val)
            det2 = ColorRegionObstacleDetector(min_area=area_val)
            res1 = det1.detect(self.cv_image, roi_mask)
            res2 = det2.detect(self.cv_image, roi_mask)
            mask = cv2.bitwise_or(res1["obstacle_mask"], res2["obstacle_mask"])
            res = res1
            res["obstacle_mask"] = mask
            res["method"] = "Ensamble OR"

        # Análisis de Paso
        analyzer = SidewalkPathAnalyzer()
        path_res = analyzer.analyze(self.cv_image, mask, roi_mask)

        # Generar Composite
        report_data = {
            "status": path_res["status"],
            "status_text": path_res["status_text"],
            "min_clear_meters": path_res["min_clear_meters"],
            "min_clear_ratio": path_res["min_clear_ratio"],
            "obstacle_count": res["obstacle_count"],
            "method_name": res["method"],
            "elapsed_ms": res["elapsed_ms"],
            "obstacles": res.get("obstacles", [])
        }

        self.processed_composite = ObservationReportGenerator.generate_composite_image(
            self.cv_image, res["annotated_image"], path_res["corridor_overlay"], mask, report_data
        )

        # Actualizar texto de información
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert(tk.END, f"--- REPORTE TÉCNICO ---\n")
        self.info_text.insert(tk.END, f"Estado: {path_res['status']}\n")
        self.info_text.insert(tk.END, f"Ancho Mínimo: {path_res['min_clear_meters']:.2f} m ({path_res['min_clear_ratio']*100:.1f}%)\n")
        self.info_text.insert(tk.END, f"Obstáculos: {res['obstacle_count']}\n")
        self.info_text.insert(tk.END, f"Tiempo: {res['elapsed_ms']:.1f} ms\n\n")
        self.info_text.insert(tk.END, f"Diagnóstico:\n{path_res['status_text']}\n")

        # Renderizar en canvas
        disp_h, disp_w = 680, 880
        comp_rgb = cv2.cvtColor(self.processed_composite, cv2.COLOR_BGR2RGB)
        comp_resized = cv2.resize(comp_rgb, (disp_w, disp_h))
        img_tk = ImageTk.PhotoImage(image=Image.fromarray(comp_resized))
        self.canvas.config(image=img_tk)
        self.canvas.image = img_tk

    def save_composite(self):
        if self.processed_composite is None:
            return
        f = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Image", "*.png")])
        if f:
            cv2.imwrite(f, self.processed_composite)
            messagebox.showinfo("Guardado", f"Ficha técnica guardada con éxito en:\n{f}")


if __name__ == "__main__":
    root = tk.Tk()
    app = RutaAccesibleDesktopApp(root)
    root.mainloop()

