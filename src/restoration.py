# restoration.py
# Mean-type filters, order-statistic filters and Wiener deblurring
#
# Input and output: uint8 0-255, grayscale or RGB (every channel is filtered alone)
# NumPy versions are checked against OpenCV in tests/test_numpy_operations.py
# The noise models are in data.py; the PSNR study is in experiments.py


import cv2
import numpy as np

from src.utils import apply_channelwise, check_odd_size, extract_windows, to_uint8

EPSILON = 1e-6      # avoids log(0) and division by 0


def filter_windows(image, kernel_size, function, border="replicate"):
    """
    Replace every pixel by function(windows), where the last axis of windows holds its
    k * k neighbours.
    """
    def filter_channel(channel):
        """Apply the window statistic to every neighbourhood of one channel."""
        windows = extract_windows(channel.astype(np.float64), kernel_size, border)
        return to_uint8(function(windows.reshape(*channel.shape, -1)))

    return apply_channelwise(image, filter_channel)


# Mean-type filters


def arithmetic_mean_filter(image, kernel_size=3):
    """OpenCV mean filter, reflect border. Reduces Gaussian noise but blurs edges."""
    size = check_odd_size(kernel_size)
    return cv2.blur(image, (size, size))


def arithmetic_mean_filter_numpy(image, kernel_size=3):
    """NumPy mean filter, reflect border."""
    return filter_windows(image, kernel_size, lambda w: w.mean(axis=-1), "reflect")


def geometric_mean_filter(image, kernel_size=3):
    """Geometric mean exp(mean(log g)), replicate border. Keeps more detail."""
    return filter_windows(
        image, kernel_size,
        lambda w: np.exp(np.log(np.maximum(w, EPSILON)).mean(axis=-1)),
    )


def harmonic_mean_filter(image, kernel_size=3):
    """Harmonic mean mn / sum(1 / g), replicate border. Good for salt, not pepper."""
    return filter_windows(
        image, kernel_size,
        lambda w: w.shape[-1] / (1.0 / np.maximum(w, EPSILON)).sum(axis=-1),
    )


def contraharmonic_mean_filter(image, kernel_size=3, q=1.5):
    """
    Contraharmonic mean sum(g^(Q+1)) / sum(g^Q), replicate border.
    Q > 0 removes pepper noise, Q < 0 removes salt noise.
    """
    def combine(windows):
        """Contraharmonic mean of order q over the last axis of the windows."""
        values = np.maximum(windows, EPSILON) if q <= 0 else windows
        numerator = (values ** (q + 1)).sum(axis=-1)
        denominator = (values ** q).sum(axis=-1)
        return np.where(
            denominator > EPSILON, numerator / np.maximum(denominator, EPSILON), 0.0
        )

    return filter_windows(image, kernel_size, combine)


# Order-statistic filters


def median_filter(image, kernel_size=3):
    """OpenCV median filter, replicate border. Best for salt-and-pepper noise."""
    return cv2.medianBlur(image, check_odd_size(kernel_size))


def median_filter_numpy(image, kernel_size=3):
    """NumPy median filter, replicate border."""
    return filter_windows(image, kernel_size, lambda w: np.median(w, axis=-1))


def max_filter(image, kernel_size=3):
    """Maximum of the window, replicate border. Removes pepper noise."""
    size = check_odd_size(kernel_size)
    kernel = np.ones((size, size), np.uint8)
    return cv2.dilate(image, kernel, borderType=cv2.BORDER_REPLICATE)


def min_filter(image, kernel_size=3):
    """Minimum of the window, replicate border. Removes salt noise."""
    size = check_odd_size(kernel_size)
    kernel = np.ones((size, size), np.uint8)
    return cv2.erode(image, kernel, borderType=cv2.BORDER_REPLICATE)


def midpoint_filter(image, kernel_size=3):
    """Average of the window maximum and minimum."""
    highest = max_filter(image, kernel_size).astype(np.float64)
    return to_uint8((highest + min_filter(image, kernel_size)) / 2)


def alpha_trimmed_mean_filter(image, kernel_size=3, d=2):
    """Mean of the window without its d/2 lowest and d/2 highest values."""
    total = check_odd_size(kernel_size) ** 2
    if d < 0 or d % 2 or d >= total:
        raise ValueError(f"d must be an even integer from 0 to {total - 1}, got {d}")
    return filter_windows(
        image, kernel_size,
        lambda w: np.sort(w, axis=-1)[..., d // 2:total - d // 2].mean(axis=-1),
    )


# Deblurring


def gaussian_psf(kernel_size=5, sigma=0):
    """Gaussian point spread function with sum 1 (sigma = 0: same as GaussianBlur)."""
    line = cv2.getGaussianKernel(check_odd_size(kernel_size), sigma)
    return line @ line.T


def wiener_filter(image, psf, k=0.01):
    """Wiener filter F = conj(H) / (|H|^2 + K) * G; K limits the noise amplification."""
    rows, columns = psf.shape

    def restore(channel):
        """Wiener-filter one channel in the frequency domain."""
        padded = np.zeros(channel.shape)
        padded[:rows, :columns] = psf
        # Move the centre of the PSF to (0, 0) so the image does not shift
        padded = np.roll(padded, (-(rows // 2), -(columns // 2)), axis=(0, 1))
        h = np.fft.fft2(padded)
        g = np.fft.fft2(channel.astype(np.float64))
        return to_uint8(np.real(np.fft.ifft2(np.conj(h) / (np.abs(h) ** 2 + k) * g)))

    return apply_channelwise(image, restore)
