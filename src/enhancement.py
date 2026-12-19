# enhancement.py
# Histograms, point transformations, histogram equalization, smoothing and sharpening
#
# Input and output: uint8 0-255, grayscale (H, W) or RGB (H, W, 3)
# NumPy versions are checked against OpenCV in tests/test_numpy_operations.py


import cv2
import numpy as np

from src.utils import apply_channelwise, to_grayscale


# Histogram analysis


def compute_histogram(image):
    """Return the 256-bin histogram of the gray levels."""
    return np.bincount(to_grayscale(image).ravel(), minlength=256)


def analyze_histogram(image):
    """Return mean, standard deviation, min, max and entropy (bits) of the gray levels."""
    gray = to_grayscale(image)
    share = compute_histogram(image) / gray.size
    share = share[share > 0]
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "min": int(gray.min()),
        "max": int(gray.max()),
        "entropy": float(-np.sum(share * np.log2(share))),
    }


# Point transformations


def image_negative(image):
    """Negative: s = 255 - r."""
    return 255 - image


def log_transform(image):
    """Logarithm: s = c * log(1 + r), with c chosen so the maximum becomes 255."""
    values = image.astype(np.float64)
    c = 255.0 / np.log(1.0 + max(values.max(), 1.0))
    return np.clip(c * np.log(1.0 + values), 0, 255).astype(np.uint8)


def power_law_transform(image, gamma=1.0):
    """Gamma: s = 255 * (r / 255)^gamma. gamma < 1 brightens the dark regions."""
    values = 255.0 * (image.astype(np.float64) / 255.0) ** gamma
    return np.clip(values, 0, 255).astype(np.uint8)


def contrast_stretching(image, lower_percentile=1.0, upper_percentile=99.0):
    """
    Stretch the range between two percentiles of every channel to 0-255.
    Percentiles ignore outliers such as specular reflections.
    """
    def stretch(channel):
        """Stretch one channel between the two percentiles to 0-255."""
        values = channel.astype(np.float64)
        low, high = np.percentile(values, [lower_percentile, upper_percentile])
        if high > low:
            values = (values - low) * (255.0 / (high - low))
        return np.clip(values, 0, 255).astype(np.uint8)

    return apply_channelwise(image, stretch)


# Histogram equalization


def histogram_equalization(image):
    """Global equalization; for RGB only the luminance (Y of YCrCb) is changed."""
    if image.ndim == 2:
        return cv2.equalizeHist(image)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Local equalization with limited contrast; for RGB only L of Lab is changed."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid_size))
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def histogram_equalization_numpy(gray):
    """NumPy histogram equalization of a 2D uint8 image (same formula as OpenCV)."""
    hist = np.bincount(gray.ravel(), minlength=256)
    first = int(np.flatnonzero(hist)[0])
    if hist[first] == gray.size:
        return gray.copy()
    scale = np.float32(255.0) / np.float32(gray.size - hist[first])
    cdf = np.cumsum(hist) - hist[first]
    table = np.clip(np.rint(cdf.astype(np.float32) * scale), 0, 255).astype(np.uint8)
    return table[gray]


# Smoothing (the mean and median filters are in restoration.py)


def gaussian_smoothing(image, kernel_size=5, sigma=0):
    """Gaussian filter, reflect border; sigma = 0 derives it from the kernel size."""
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def bilateral_smoothing(image, diameter=9, sigma_color=75, sigma_space=75):
    """Edge-preserving smoothing: only pixels with similar values are averaged."""
    return cv2.bilateralFilter(image, diameter, sigma_color, sigma_space)


# Sharpening


def laplacian_sharpening(image, c=1.0):
    """g = f + c * Laplacian, kernel [[0,-1,0],[-1,4,-1],[0,-1,0]], reflect border."""
    kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
    values = image.astype(np.float64)
    return np.clip(values + c * cv2.filter2D(values, -1, kernel), 0, 255).astype(np.uint8)


def gradient_sharpening(image, amount=0.5):
    """Add the Sobel gradient magnitude to the image, reflect border."""
    values = image.astype(np.float64)
    gx = cv2.Sobel(values, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(values, cv2.CV_64F, 0, 1, ksize=3)
    return np.clip(values + amount * np.hypot(gx, gy) / 4.0, 0, 255).astype(np.uint8)


def unsharp_mask(image, kernel_size=5, sigma=1.5, amount=1.5):
    """Add the detail that a Gaussian blur removes: g = f + amount * (f - blurred)."""
    values = image.astype(np.float64)
    detail = values - gaussian_smoothing(image, kernel_size, sigma)
    return np.clip(values + amount * detail, 0, 255).astype(np.uint8)


def laplacian_sharpening_numpy(gray, c=1.0):
    """NumPy Laplacian sharpening of a 2D image, reflect border."""
    f = gray.astype(np.float64)
    p = np.pad(f, 1, mode="reflect")
    laplacian = 4 * f - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]
    return np.clip(f + c * laplacian, 0, 255).astype(np.uint8)


def gradient_sharpening_numpy(gray, amount=0.5):
    """NumPy gradient sharpening of a 2D image: 3x3 Sobel kernels, reflect border."""
    f = gray.astype(np.float64)
    p = np.pad(f, 1, mode="reflect")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:])
    return np.clip(f + amount * np.hypot(gx, gy) / 4.0, 0, 255).astype(np.uint8)
