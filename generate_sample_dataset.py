"""
Generador de Dataset de Muestra para RutaAccesible.
Crea imágenes sintéticas realistas de aceras con diversas condiciones urbanas:
1. Acera Despejada (Accesible)
2. Acera con Poste de Luz en el Centro (Bloqueado)
3. Acera con Baches y Desniveles (Precaución)
4. Acera con Residuos / Bolsas de Basura (Paso reducido)
5. Acera con Sombras Pronunciadas de Árboles (Desafío de iluminación)
"""

import os
import cv2
import numpy as np

def create_sample_dataset(output_dir: str = "data/samples"):
    os.makedirs(output_dir, exist_ok=True)
    w, h = 640, 480

    # 1. Base común: Acera en perspectiva con pavimento de hormigón
    def draw_base_sidewalk():
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Cielo / Fondo
        img[0:int(h * 0.35), :] = [210, 190, 160]  # Cielo grisáceo
        # Pared/Edificio a la derecha
        pts_wall = np.array([[int(w * 0.75), int(h * 0.35)], [w, int(h * 0.20)], [w, h], [int(w * 0.85), h]])
        cv2.fillPoly(img, [pts_wall], (120, 110, 110))
        # Pista a la izquierda
        pts_road = np.array([[0, int(h * 0.35)], [int(w * 0.25), int(h * 0.35)], [int(w * 0.15), h], [0, h]])
        cv2.fillPoly(img, [pts_road], (70, 70, 75))
        # Acera en perspectiva
        pts_sidewalk = np.array([
            [int(w * 0.15), h],
            [int(w * 0.85), h],
            [int(w * 0.75), int(h * 0.35)],
            [int(w * 0.25), int(h * 0.35)]
        ])
        cv2.fillPoly(img, [pts_sidewalk], (175, 175, 175))

        # Añadir textura realista de concreto con ruido gaussiano
        noise = np.random.normal(0, 7, (h, w, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Juntas de dilatación de las baldosas de la acera (líneas transversales en perspectiva)
        for y_frac in [0.45, 0.58, 0.73, 0.90]:
            y_curr = int(h * y_frac)
            # Interpolar ancho de acera
            alpha = (y_curr - h * 0.35) / (h * 0.65)
            x_l = int(w * 0.25 * (1 - alpha) + w * 0.15 * alpha)
            x_r = int(w * 0.75 * (1 - alpha) + w * 0.85 * alpha)
            cv2.line(img, (x_l, y_curr), (x_r, y_curr), (135, 135, 135), 2)

        # Bordillo de la acera a la izquierda
        cv2.line(img, (int(w * 0.25), int(h * 0.35)), (int(w * 0.15), h), (90, 90, 95), 4)

        return img

    # Caso 1: Acera Totalmente Despejada (Accesible)
    img1 = draw_base_sidewalk()
    cv2.imwrite(os.path.join(output_dir, "01_acera_despejada_accesible.jpg"), img1)

    # Caso 2: Acera con Poste de Luz / Metal Central (Bloqueado)
    img2 = draw_base_sidewalk()
    # Dibujar poste cilíndrico metálico oscuro
    px, py = int(w * 0.48), int(h * 0.50)
    pw, ph = 26, 170
    cv2.rectangle(img2, (px, py), (px + pw, py + ph), (50, 50, 55), -1)
    # Reflejo y sombra del poste
    cv2.line(img2, (px + 6, py), (px + 6, py + ph), (110, 110, 120), 2)
    pts_shadow = np.array([[px + pw, py + ph], [px + pw + 70, py + ph - 25], [px + 10, py + ph]])
    cv2.fillPoly(img2, [pts_shadow], (80, 80, 80))
    cv2.imwrite(os.path.join(output_dir, "02_acera_poste_bloqueo.jpg"), img2)

    # Caso 3: Acera con Baches y Desniveles Profundos (Precaución)
    img3 = draw_base_sidewalk()
    # Bache irregular en el pavimento
    bx, by = int(w * 0.38), int(h * 0.68)
    pts_pothole = np.array([
        [bx, by], [bx + 40, by - 10], [bx + 90, by + 5],
        [bx + 110, by + 25], [bx + 60, by + 35], [bx + 15, by + 25]
    ])
    cv2.fillPoly(img3, [pts_pothole], (45, 45, 50))
    # Grietas saliendo del bache
    cv2.polylines(img3, [pts_pothole], True, (30, 30, 35), 2)
    cv2.line(img3, (bx + 110, by + 25), (bx + 145, by + 35), (35, 35, 40), 2)
    cv2.line(img3, (bx, by), (bx - 25, by + 15), (35, 35, 40), 2)
    cv2.imwrite(os.path.join(output_dir, "03_acera_baches_desnivel.jpg"), img3)

    # Caso 4: Acera con Bolsas de Basura y Escombros (Paso restringido)
    img4 = draw_base_sidewalk()
    # Bolsas de plástico de basura (alta saturación de color o muy oscuras)
    rx, ry = int(w * 0.52), int(h * 0.65)
    # Bolsa negra
    cv2.circle(img4, (rx, ry), 28, (30, 30, 30), -1)
    cv2.circle(img4, (rx + 25, ry + 10), 22, (25, 25, 25), -1)
    # Cono de advertencia o caja plástica de color naranja
    pts_box = np.array([[rx - 30, ry + 20], [rx - 10, ry + 15], [rx - 10, ry + 40], [rx - 30, ry + 45]])
    cv2.fillPoly(img4, [pts_box], (20, 110, 220))  # Naranja BGR
    cv2.imwrite(os.path.join(output_dir, "04_acera_basura_escombros.jpg"), img4)

    # Caso 5: Acera con Sombras Arbóreas Intensas (Desafío de iluminación)
    img5 = draw_base_sidewalk()
    # Postecillo a un lado
    cv2.rectangle(img5, (int(w * 0.68), int(h * 0.60)), (int(w * 0.72), int(h * 0.85)), (40, 40, 45), -1)
    # Sombras irregulares de ramas
    shadow_layer = img5.copy()
    for center in [(int(w * 0.40), int(h * 0.55)), (int(w * 0.55), int(h * 0.70)), (int(w * 0.35), int(h * 0.80))]:
        cv2.circle(shadow_layer, center, 45, (40, 40, 40), -1)
    cv2.addWeighted(shadow_layer, 0.45, img5, 0.55, 0, img5)
    cv2.imwrite(os.path.join(output_dir, "05_acera_sombras_complejas.jpg"), img5)

    print(f"Dataset de muestra generado con 5 imágenes en '{output_dir}/'.")

if __name__ == "__main__":
    create_sample_dataset()

