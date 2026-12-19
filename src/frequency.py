# frequency.py
# DFT, centred spectrum and ideal / Butterworth / Gaussian filters
#
# Input and output images: uint8 0-255. Spectra: complex128, centre = zero frequency
# Checked against cv2.dft and worked by hand in tests/test_numpy_operations.py


import numpy as np

from src.utils import apply_channelwise, to_grayscale, to_uint8


# DFT


def dft_matrix_numpy(patch):
    """DFT of a small patch straight from the definition, W_M @ f @ W_N (not centred)."""
    def basis(n):
        """Return the n x n DFT matrix exp(-2j*pi*u*x/n)."""
        index = np.arange(n)
        return np.exp(-2j * np.pi * np.outer(index, index) / n)

    rows, columns = patch.shape
    return basis(rows) @ patch.astype(np.float64) @ basis(columns)


def compute_dft(channel):
    """Centred 2D DFT of a 2D image."""
    return np.fft.fftshift(np.fft.fft2(channel.astype(np.float64)))


def compute_idft(spectrum):
    """Real 2D image of a centred spectrum."""
    return np.real(np.fft.ifft2(np.fft.ifftshift(spectrum)))


def log_magnitude(spectrum):
    """Log-magnitude of a spectrum scaled to uint8 0-255 for display."""
    magnitude = np.log1p(np.abs(spectrum))
    return to_uint8(255.0 * magnitude / max(magnitude.max(), 1e-12))


# Filters


def distance_grid(shape):
    """Distance D(u, v) of every frequency from the centre of the spectrum."""
    rows, columns = shape
    u = np.arange(rows)[:, None] - rows // 2
    v = np.arange(columns)[None, :] - columns // 2
    return np.hypot(u, v)


def create_frequency_filter(shape, family="butterworth", cutoff_d0=60.0, order=2,
                            highpass=False):
    """
    Return the transfer function H(u, v) with values 0-1.
    ideal: 1 if D <= D0; butterworth: 1 / (1 + (D / D0)^(2n));
    gaussian: exp(-D^2 / (2 D0^2)); high-pass = 1 - low-pass.
    """
    if cutoff_d0 <= 0 or order < 1:
        raise ValueError(f"Need cutoff_d0 > 0 and order >= 1, got {cutoff_d0}, {order}")
    distance = distance_grid(shape)
    if family == "ideal":
        lowpass = (distance <= cutoff_d0).astype(np.float64)
    elif family == "butterworth":
        lowpass = 1.0 / (1.0 + (distance / cutoff_d0) ** (2 * order))
    elif family == "gaussian":
        lowpass = np.exp(-distance ** 2 / (2.0 * cutoff_d0 ** 2))
    else:
        raise ValueError(f"Unknown filter family: {family}")
    return 1.0 - lowpass if highpass else lowpass


def apply_frequency_filter(image, family="butterworth", cutoff_d0=60.0, order=2,
                           highpass=False):
    """
    Filter an image in the frequency domain. Without padding the DFT treats the image
    as periodic (circular border). High-pass results are shown as absolute values.
    """
    transfer = create_frequency_filter(
        image.shape[:2], family, cutoff_d0, order, highpass
    )

    def filter_channel(channel):
        """Multiply the DFT of one channel by the transfer function and invert it."""
        result = compute_idft(compute_dft(channel) * transfer)
        return to_uint8(np.abs(result) if highpass else result)

    return apply_channelwise(image, filter_channel)


def high_frequency_energy(spectrum, cutoff_d0):
    """Share (0-1) of the spectral energy beyond the radius D0."""
    power = np.abs(spectrum) ** 2
    return float(power[distance_grid(spectrum.shape) > cutoff_d0].sum() / power.sum())


def filter_with_spectra(image, family="butterworth", cutoff_d0=60.0, order=2,
                        highpass=False):
    """Filter the gray image and also return its spectrum before and after."""
    gray = to_grayscale(image)
    before = compute_dft(gray)
    after = before * create_frequency_filter(
        gray.shape, family, cutoff_d0, order, highpass
    )
    return {
        "input": gray,
        "output": apply_frequency_filter(gray, family, cutoff_d0, order, highpass),
        "spectrum_before": log_magnitude(before),
        "spectrum_after": log_magnitude(after),
        "energy_before": high_frequency_energy(before, cutoff_d0),
        "energy_after": high_frequency_energy(after, cutoff_d0),
    }
