import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import fftconvolve
from skimage import color

from config import WORK_SIZE

WINDOWS = [3, 7, 15, 31, 63]     
TEXTURE_WINDOWS = [7, 31]         
RELATIVE_WINDOWS = [31, 63]      

GABOR_FREQUENCIES = [0.25, 0.1]    
GABOR_ANGLES = 4                   
GABOR_WINDOW = 15                  
FEATURE_SPEC = {"windows": WINDOWS, "grad_windows": TEXTURE_WINDOWS,
                "rel_windows": RELATIVE_WINDOWS, "position": True, "global": True,
                "gabor": {"frequencies": GABOR_FREQUENCIES, "angles": GABOR_ANGLES, "window": GABOR_WINDOW}}

FEATURE_NAMES = (["L"] + [f"{kind}{k}" for k in WINDOWS for kind in ("mean", "std")]
                + ["gx", "gy", "gmag"] + [f"gmean{k}" for k in TEXTURE_WINDOWS]
                + [f"rel{k}" for k in RELATIVE_WINDOWS] + ["y", "x", "gmeanL", "gstdL"]
                + [f"gabor{f}_{a}" for f in GABOR_FREQUENCIES for a in range(GABOR_ANGLES)])


def gabor_kernels(frequency, angle_number):
    
    theta = np.pi * angle_number / GABOR_ANGLES
    sigma = 0.56 / frequency                     
    half = int(np.ceil(3 * sigma))
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    along = x * np.cos(theta) + y * np.sin(theta)
    gauss = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    gauss = gauss / gauss.sum()
    real = gauss * np.cos(2 * np.pi * frequency * along)
    real = real - gauss * real.sum()             
    imag = gauss * np.sin(2 * np.pi * frequency * along)
    return real, imag


def gabor_energy(g, frequency, angle_number):
    real, imag = gabor_kernels(frequency, angle_number)
    half = real.shape[0] // 2
    padded = np.pad(g, half, mode="edge")        
    r = fftconvolve(padded, real[::-1, ::-1], mode="valid")   
    i = fftconvolve(padded, imag[::-1, ::-1], mode="valid")
    return ndimage.uniform_filter(np.sqrt(r * r + i * i), size=GABOR_WINDOW, mode="nearest")


def load_work_image(path):
    
    image = Image.open(path).convert("RGB")
    w, h = image.size
    scale = WORK_SIZE / max(w, h)
    image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    return np.array(image, dtype=np.float32) / 255.0


def rgb_to_lab(rgb):
    
    return color.rgb2lab(rgb).astype(np.float32)


def compute_features(L):
    
    g = L.astype(np.float64) / 100.0
    h, w = g.shape
    maps = [g]
    means = {}

    for k in WINDOWS:
        mean = ndimage.uniform_filter(g, size=k, mode="nearest")
        mean_of_squares = ndimage.uniform_filter(g * g, size=k, mode="nearest")
        std = np.sqrt(np.clip(mean_of_squares - mean * mean, 0, None))
        means[k] = mean
        maps += [mean, std]

    sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float) / 8.0
    gx = ndimage.convolve(g, sobel, mode="nearest")
    gy = ndimage.convolve(g, sobel.T, mode="nearest")
    edge = np.sqrt(gx * gx + gy * gy)
    maps += [gx, gy, edge]

    for k in TEXTURE_WINDOWS:
        maps.append(ndimage.uniform_filter(edge, size=k, mode="nearest"))
    for k in RELATIVE_WINDOWS:
        maps.append(g - means[k])

    ys, xs = np.mgrid[0:h, 0:w]
    maps += [ys / max(h - 1, 1), xs / max(w - 1, 1)]
    maps += [np.full((h, w), g.mean()), np.full((h, w), g.std())]

    for f in GABOR_FREQUENCIES:
        for a in range(GABOR_ANGLES):
            maps.append(gabor_energy(g, f, a))

    return np.stack(maps, axis=-1).reshape(h * w, len(maps)).astype(np.float32)
