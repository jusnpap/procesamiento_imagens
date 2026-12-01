import cv2
import numpy as np

img = cv2.imread(r'C:\Users\juanp\Downloads\images (1).jpg')
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Analyze frequency spectrum magnitude to determine motion blur angle or defocus
f = np.fft.fft2(gray.astype(np.float32))
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

# Check gradient orientation histogram to find blur direction
gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)

# Count gradients in different angle bins
print(f"Image dimensions: {w}x{h}")
print(f"Mean gradient magnitude: {np.mean(mag):.2f}")
print(f"Laplacian variance: {cv2.Laplacian(gray, cv2.CV_64F).var():.2f}")

# Test deconvolution with different parameters
from src.preprocessing import restore_image, create_motion_psf, create_gaussian_psf

for psf_type in ["motion", "gaussian"]:
    for ksize in [5, 7, 9, 11]:
        for K in [0.01, 0.05, 0.1, 0.2, 0.5]:
            for ang_test in [0, 45, 90]:
                if psf_type == "gaussian" and ang_test > 0:
                    continue
                rest, _, info = restore_image(img, method="wiener", psf_type=psf_type, ksize=ksize, K=K, angle=ang_test)
                # Check for extreme ringing (ringing causes pixel value variance / oscillations)
                diff = np.abs(rest.astype(np.float32) - img.astype(np.float32))
                print(f"Type: {psf_type:8s} k={ksize:2d} K={K:4.2f} ang={ang_test:2d} -> Sharpness: {info['sharpness_after']:6.1f}, mean diff: {np.mean(diff):5.1f}, max diff: {np.max(diff):5.1f}")

