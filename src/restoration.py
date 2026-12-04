# ==========================================
# restoration.py
# Image Restoration Module:
# Noise Models (Multi-Level), Mean-Type Filters,
# Order-Statistic Filters, Wiener Filter,
# NumPy Implementations, and PSNR Evaluation
# ==========================================

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Support package and direct execution
if __package__:
    from .data import (
        add_gaussian_noise,
        add_poisson_noise,
        add_salt_pepper_noise,
        add_speckle_noise,
        get_image_mask_pairs,
        load_image,
        split_dataset,
    )
    from .metrics import calculate_mse, calculate_psnr
else:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.data import (
        add_gaussian_noise,
        add_poisson_noise,
        add_salt_pepper_noise,
        add_speckle_noise,
        get_image_mask_pairs,
        load_image,
        split_dataset,
    )
    from src.metrics import calculate_mse, calculate_psnr


# ==========================================
# Cell 1: Noise Severity Presets
# ==========================================

NOISE_LEVELS: Dict[str, Dict[str, Dict[str, float]]] = {
    "gaussian": {
        "low": {"mean": 0.0, "sigma": 15.0},
        "medium": {"mean": 0.0, "sigma": 25.0},
        "high": {"mean": 0.0, "sigma": 40.0},
    },
    "salt_pepper": {
        "low": {"amount": 0.02},
        "medium": {"amount": 0.05},
        "high": {"amount": 0.10},
    },
    "speckle": {
        "low": {"sigma": 0.05},
        "medium": {"sigma": 0.10},
        "high": {"sigma": 0.20},
    },
    "poisson": {
        "low": {"levels": 255},
        "medium": {"levels": 128},
        "high": {"levels": 64},
    },
}


# ==========================================
# Cell 2: Shared Helpers
# ==========================================

def _validate_kernel_size(kernel_size: int) -> int:
    """Validate that kernel_size is a positive odd integer >= 3."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be an odd integer >= 3, got {kernel_size}"
        )
    return kernel_size


def _pad_channel(
    channel: np.ndarray,
    pad: int,
    border_mode: str = "replicate",
) -> np.ndarray:
    """
    Pad a 2D array with explicit border handling matching OpenCV modes:
    - 'replicate': edge replication (matches cv2.BORDER_REPLICATE)
    - 'reflect': reflection without repeating edge (matches cv2.BORDER_REFLECT_101)
    - 'zero': zero padding (matches cv2.BORDER_CONSTANT with value=0)
    """
    mode_map = {
        "replicate": "edge",
        "reflect": "reflect",
        "zero": "constant",
    }
    if border_mode not in mode_map:
        raise ValueError(
            "border_mode must be 'replicate', 'reflect', or 'zero'"
        )
    return np.pad(channel, pad_width=pad, mode=mode_map[border_mode])


def _apply_channelwise(
    image: np.ndarray,
    fn_2d: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply a 2D filter function independently to grayscale or RGB channels."""
    if image.ndim == 2:
        return fn_2d(image)
    if image.ndim == 3:
        channels = [fn_2d(image[..., ch]) for ch in range(image.shape[2])]
        return np.stack(channels, axis=-1)
    raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}")


def _extract_windows(
    channel: np.ndarray,
    kernel_size: int,
    border_mode: str = "replicate",
) -> np.ndarray:
    """Return sliding k x k windows for each pixel with shape (H, W, k * k)."""
    pad = kernel_size // 2
    padded = _pad_channel(channel, pad=pad, border_mode=border_mode)
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    h, w = channel.shape
    return windows.reshape(h, w, kernel_size * kernel_size)


# ==========================================
# Cell 3: Controlled Degradation (Multi-Level)
# ==========================================

def apply_controlled_degradation(
    image: np.ndarray,
    noise_type: str = "gaussian",
    level: str = "medium",
    seed: int = 42,
) -> np.ndarray:
    """
    Apply controlled noise degradation with reproducible seed and severity level.
    Supported noise_type: 'gaussian', 'salt_pepper', 'speckle', 'poisson', 'blur'.
    Supported level: 'low', 'medium', 'high'.
    """
    rng = np.random.default_rng(seed)

    if noise_type == "blur":
        blur_kernels = {"low": 3, "medium": 5, "high": 9}
        if level not in blur_kernels:
            raise ValueError("level must be 'low', 'medium', or 'high'")
        k = blur_kernels[level]
        return cv2.GaussianBlur(image, (k, k), 0)

    if noise_type not in NOISE_LEVELS:
        raise ValueError(
            "noise_type must be 'gaussian', 'salt_pepper', "
            "'speckle', 'poisson', or 'blur'"
        )
    if level not in NOISE_LEVELS[noise_type]:
        raise ValueError("level must be 'low', 'medium', or 'high'")

    params = NOISE_LEVELS[noise_type][level]

    if noise_type == "gaussian":
        return add_gaussian_noise(
            image, rng, mean=params["mean"], sigma=params["sigma"]
        )
    if noise_type == "salt_pepper":
        return add_salt_pepper_noise(image, rng, amount=params["amount"])
    if noise_type == "speckle":
        return add_speckle_noise(image, rng, sigma=params["sigma"])
    return add_poisson_noise(image, rng, levels=int(params["levels"]))


# ==========================================
# Cell 4: NumPy Implementations (From Scratch)
# ==========================================

def arithmetic_mean_filter_numpy(
    image: np.ndarray,
    kernel_size: int = 3,
    border_mode: str = "reflect",
) -> np.ndarray:
    """
    Pure NumPy implementation of the spatial arithmetic mean filter.
    Border handling defaults to 'reflect' (matching cv2.blur / BORDER_REFLECT_101).
    """
    k = _validate_kernel_size(kernel_size)

    def _filter_2d(channel: np.ndarray) -> np.ndarray:
        windows = _extract_windows(
            channel.astype(np.float64), k, border_mode=border_mode
        )
        filtered = np.mean(windows, axis=-1)
        return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)

    return _apply_channelwise(image, _filter_2d)


def median_filter_numpy(
    image: np.ndarray,
    kernel_size: int = 3,
    border_mode: str = "replicate",
) -> np.ndarray:
    """
    Pure NumPy implementation of the spatial median filter.
    Border handling defaults to 'replicate' (matching cv2.medianBlur / BORDER_REPLICATE).
    """
    k = _validate_kernel_size(kernel_size)

    def _filter_2d(channel: np.ndarray) -> np.ndarray:
        windows = _extract_windows(channel, k, border_mode=border_mode)
        filtered = np.median(windows, axis=-1)
        return np.clip(filtered, 0, 255).astype(np.uint8)

    return _apply_channelwise(image, _filter_2d)


# ==========================================
# Cell 5: Mean-Type Restoration Filters
# ==========================================

def arithmetic_mean_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    border_type: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """
    OpenCV arithmetic mean filter using cv2.blur.
    Reduces Gaussian and uniform noise by local averaging (blurs sharp edges).
    """
    k = _validate_kernel_size(kernel_size)
    return cv2.blur(image, (k, k), borderType=border_type)


def geometric_mean_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    border_mode: str = "replicate",
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Geometric mean filter: exp((1 / mn) * sum(log(max(g, eps)))).
    Achieves smoothing comparable to arithmetic mean while preserving more detail.
    """
    k = _validate_kernel_size(kernel_size)

    def _filter_2d(channel: np.ndarray) -> np.ndarray:
        safe = np.maximum(channel.astype(np.float64), eps)
        windows = _extract_windows(np.log(safe), k, border_mode=border_mode)
        filtered = np.exp(np.mean(windows, axis=-1))
        return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)

    return _apply_channelwise(image, _filter_2d)


def harmonic_mean_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    border_mode: str = "replicate",
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Harmonic mean filter: mn / sum(1 / max(g, eps)).
    Effective for salt noise and Gaussian noise, but fails on pepper (dark) noise.
    """
    k = _validate_kernel_size(kernel_size)
    mn = float(k * k)

    def _filter_2d(channel: np.ndarray) -> np.ndarray:
        safe = np.maximum(channel.astype(np.float64), eps)
        windows = _extract_windows(1.0 / safe, k, border_mode=border_mode)
        denom = np.sum(windows, axis=-1)
        filtered = mn / np.maximum(denom, eps)
        return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)

    return _apply_channelwise(image, _filter_2d)


def contraharmonic_mean_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    q: float = 1.5,
    border_mode: str = "replicate",
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Contraharmonic mean filter: sum(g^(Q+1)) / sum(g^Q).
    - Q > 0 eliminates pepper noise.
    - Q < 0 eliminates salt noise.
    - Q = 0 reduces to arithmetic mean; Q = -1 reduces to harmonic mean.
    """
    k = _validate_kernel_size(kernel_size)

    def _filter_2d(channel: np.ndarray) -> np.ndarray:
        vals = channel.astype(np.float64)
        if q <= 0:
            vals = np.maximum(vals, eps)
        num_win = _extract_windows(vals ** (q + 1.0), k, border_mode=border_mode)
        den_win = _extract_windows(vals ** q, k, border_mode=border_mode)
        num = np.sum(num_win, axis=-1)
        den = np.sum(den_win, axis=-1)
        filtered = np.where(den > eps, num / np.maximum(den, eps), 0.0)
        return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)

    return _apply_channelwise(image, _filter_2d)


# ==========================================
# Cell 6: Order-Statistic Restoration Filters
# ==========================================

def median_filter(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """
    OpenCV median filter using cv2.medianBlur (BORDER_REPLICATE internally).
    Strongly suppresses impulse (salt-and-pepper) noise while preserving edges.
    """
    k = _validate_kernel_size(kernel_size)
    return cv2.medianBlur(image, k)


def max_filter(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """
    Order-statistic max filter (100th percentile) using morphological dilation.
    Useful for removing pepper (0-valued) noise; brightens structures.
    """
    k = _validate_kernel_size(kernel_size)
    kernel = np.ones((k, k), dtype=np.uint8)
    return cv2.dilate(image, kernel, borderType=cv2.BORDER_REPLICATE)


def min_filter(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """
    Order-statistic min filter (0th percentile) using morphological erosion.
    Useful for removing salt (255-valued) noise; darkens structures.
    """
    k = _validate_kernel_size(kernel_size)
    kernel = np.ones((k, k), dtype=np.uint8)
    return cv2.erode(image, kernel, borderType=cv2.BORDER_REPLICATE)


def midpoint_filter(
    image: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    """
    Midpoint filter: 0.5 * (max(S_xy) + min(S_xy)).
    Combines order statistics and averaging; suits randomly distributed noise.
    """
    k = _validate_kernel_size(kernel_size)
    max_img = max_filter(image, kernel_size=k).astype(np.float64)
    min_img = min_filter(image, kernel_size=k).astype(np.float64)
    filtered = 0.5 * (max_img + min_img)
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)


def alpha_trimmed_mean_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    d: int = 2,
    border_mode: str = "replicate",
) -> np.ndarray:
    """
    Alpha-trimmed mean filter in pure NumPy.
    Sorts k x k window intensities, discards d/2 lowest and d/2 highest pixels,
    and averages the remaining (k^2 - d) values.
    """
    k = _validate_kernel_size(kernel_size)
    total = k * k
    if d < 0 or d % 2 != 0 or d >= total:
        raise ValueError(
            f"d must be a non-negative even integer < {total}, got {d}"
        )
    trim = d // 2

    def _filter_2d(channel: np.ndarray) -> np.ndarray:
        windows = _extract_windows(
            channel.astype(np.float64), k, border_mode=border_mode
        )
        sorted_win = np.sort(windows, axis=-1)
        if trim > 0:
            kept = sorted_win[..., trim : total - trim]
        else:
            kept = sorted_win
        filtered = np.mean(kept, axis=-1)
        return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)

    return _apply_channelwise(image, _filter_2d)


# ==========================================
# Cell 7: Deblurring (Wiener Filter Addition)
# ==========================================

def create_gaussian_psf(kernel_size: int = 5, sigma: float = 1.5) -> np.ndarray:
    """Create a normalized 2D Gaussian Point Spread Function (PSF)."""
    k = _validate_kernel_size(kernel_size)
    g1d = cv2.getGaussianKernel(k, sigma)
    psf = g1d @ g1d.T
    return (psf / np.sum(psf)).astype(np.float64)


def wiener_filter(
    image: np.ndarray,
    psf: np.ndarray,
    k_reg: float = 0.01,
) -> np.ndarray:
    """
    Frequency-domain Wiener deconvolution filter:
    F_hat = [conj(H) / (|H|^2 + K)] * G.
    Reduces blur while limiting noise amplification via regularization k_reg.
    """
    def _filter_2d(channel: np.ndarray) -> np.ndarray:
        h, w = channel.shape
        psf_padded = np.zeros((h, w), dtype=np.float64)
        kh, kw = psf.shape
        psf_padded[:kh, :kw] = psf
        # Shift PSF center to (0, 0) to prevent spatial phase translation
        psf_shifted = np.roll(psf_padded, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))

        h_freq = np.fft.fft2(psf_shifted)
        g_freq = np.fft.fft2(channel.astype(np.float64))

        h_mag_sq = np.abs(h_freq) ** 2
        wiener_transfer = np.conj(h_freq) / np.maximum(h_mag_sq + k_reg, 1e-12)
        restored = np.real(np.fft.ifft2(wiener_transfer * g_freq))
        return np.clip(np.rint(restored), 0, 255).astype(np.uint8)

    return _apply_channelwise(image, _filter_2d)


# ==========================================
# Cell 8: NumPy vs OpenCV Verification
# ==========================================

def verify_numpy_implementations(
    image: np.ndarray,
    kernel_size: int = 3,
) -> Dict[str, Dict[str, float]]:
    """
    Compare pure NumPy restoration filters against OpenCV equivalents.
    Reports exact match (np.array_equal) and maximum absolute pixel difference.
    """
    np_median = median_filter_numpy(
        image, kernel_size=kernel_size, border_mode="replicate"
    )
    cv_median = median_filter(image, kernel_size=kernel_size)
    median_diff = int(
        np.max(np.abs(np_median.astype(np.int32) - cv_median.astype(np.int32)))
    )

    np_mean = arithmetic_mean_filter_numpy(
        image, kernel_size=kernel_size, border_mode="reflect"
    )
    cv_mean = arithmetic_mean_filter(
        image, kernel_size=kernel_size, border_type=cv2.BORDER_REFLECT_101
    )
    mean_diff = int(
        np.max(np.abs(np_mean.astype(np.int32) - cv_mean.astype(np.int32)))
    )

    return {
        "median": {
            "exact_equal": bool(np.array_equal(np_median, cv_median)),
            "max_abs_diff": float(median_diff),
        },
        "arithmetic_mean": {
            "exact_equal": bool(np.array_equal(np_mean, cv_mean)),
            "max_abs_diff": float(mean_diff),
        },
    }


def run_hand_worked_example() -> Dict[str, object]:
    """
    Verify NumPy filters and metric formulas against a hand-worked 3x3 patch.
    With P=1, S=1, F=3, N=3: output size = (3 - 3 + 2*1)/1 + 1 = 3x3.
    Border mode: replication for median/alpha-trimmed, reflection for mean.
    """
    patch = np.array(
        [
            [10, 20, 30],
            [40, 255, 60],
            [70, 80, 90],
        ],
        dtype=np.uint8,
    )

    # Center pixel (1,1) window = [10, 20, 30, 40, 60, 70, 80, 90, 255]
    # Sorted: [10, 20, 30, 40, 60, 70, 80, 90, 255] -> median = 60
    # Alpha-trimmed (d=2): drop 10, 255 -> mean([20,30,40,60,70,80,90]) = 390/7 -> 56
    # Arithmetic mean: sum = 655 -> 655/9 = 72.78 -> 73
    out_median = median_filter_numpy(patch, kernel_size=3, border_mode="replicate")
    out_alpha = alpha_trimmed_mean_filter(
        patch, kernel_size=3, d=2, border_mode="replicate"
    )
    out_mean = arithmetic_mean_filter_numpy(
        patch, kernel_size=3, border_mode="reflect"
    )

    assert out_median.shape == (3, 3)
    assert int(out_median[1, 1]) == 60
    assert int(out_alpha[1, 1]) == 56
    assert int(out_mean[1, 1]) == 73

    clean_ref = np.full((3, 3), 50, dtype=np.uint8)
    # Center pixel only differs: if we compare patch vs clean_ref manually:
    mse_val = calculate_mse(clean_ref, out_median)
    psnr_val = calculate_psnr(clean_ref, out_median)

    return {
        "input_patch": patch,
        "median_output": out_median,
        "alpha_trimmed_output": out_alpha,
        "mean_output": out_mean,
        "center_median": int(out_median[1, 1]),
        "center_alpha_trimmed": int(out_alpha[1, 1]),
        "center_mean": int(out_mean[1, 1]),
        "sample_mse_vs_50": mse_val,
        "sample_psnr_vs_50": psnr_val,
    }


# ==========================================
# Cell 9: Filter Registry & Study Runner
# ==========================================

def get_default_restoration_filters(
    kernel_size: int = 3,
) -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Return a dictionary of named restoration filter functions for comparison."""
    return {
        "trivial_unprocessed": lambda img: img.copy(),
        "simple_median_3x3": lambda img: median_filter(img, kernel_size=3),
        f"arithmetic_mean_{kernel_size}x{kernel_size}": (
            lambda img: arithmetic_mean_filter(img, kernel_size=kernel_size)
        ),
        f"geometric_mean_{kernel_size}x{kernel_size}": (
            lambda img: geometric_mean_filter(img, kernel_size=kernel_size)
        ),
        f"harmonic_mean_{kernel_size}x{kernel_size}": (
            lambda img: harmonic_mean_filter(img, kernel_size=kernel_size)
        ),
        f"contraharmonic_q1.5_{kernel_size}x{kernel_size}": (
            lambda img: contraharmonic_mean_filter(
                img, kernel_size=kernel_size, q=1.5
            )
        ),
        f"contraharmonic_q-1.5_{kernel_size}x{kernel_size}": (
            lambda img: contraharmonic_mean_filter(
                img, kernel_size=kernel_size, q=-1.5
            )
        ),
        f"median_{kernel_size}x{kernel_size}": (
            lambda img: median_filter(img, kernel_size=kernel_size)
        ),
        f"max_{kernel_size}x{kernel_size}": (
            lambda img: max_filter(img, kernel_size=kernel_size)
        ),
        f"min_{kernel_size}x{kernel_size}": (
            lambda img: min_filter(img, kernel_size=kernel_size)
        ),
        f"midpoint_{kernel_size}x{kernel_size}": (
            lambda img: midpoint_filter(img, kernel_size=kernel_size)
        ),
        f"alpha_trimmed_d2_{kernel_size}x{kernel_size}": (
            lambda img: alpha_trimmed_mean_filter(
                img, kernel_size=kernel_size, d=2
            )
        ),
    }


def evaluate_restoration_study(
    image_pairs: List[Tuple[Path, Path]],
    noise_types: Optional[List[str]] = None,
    levels: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    filters: Optional[Dict[str, Callable[[np.ndarray], np.ndarray]]] = None,
    max_images: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Evaluate restoration filters on development image pairs across noise types,
    noise levels, and random seeds. Returns summary rows with mean +/- std metrics.
    """
    if noise_types is None:
        noise_types = ["gaussian", "salt_pepper", "speckle"]
    if levels is None:
        levels = ["low", "medium", "high"]
    if seeds is None:
        seeds = [42, 43, 44]
    if filters is None:
        filters = get_default_restoration_filters(kernel_size=3)

    selected_pairs = image_pairs[:max_images] if max_images else image_pairs
    loaded_images = [load_image(img_path) for img_path, _ in selected_pairs]

    rows: List[Dict[str, object]] = []

    for noise_type in noise_types:
        for level in levels:
            degraded_by_seed: Dict[int, List[np.ndarray]] = {
                seed: [
                    apply_controlled_degradation(
                        img, noise_type=noise_type, level=level, seed=seed + idx
                    )
                    for idx, img in enumerate(loaded_images)
                ]
                for seed in seeds
            }

            for filter_name, filter_fn in filters.items():
                seed_mses: List[float] = []
                seed_psnrs: List[float] = []
                total_time = 0.0
                count = 0

                for seed in seeds:
                    img_mses: List[float] = []
                    img_psnrs: List[float] = []
                    for clean_img, noisy_img in zip(
                        loaded_images, degraded_by_seed[seed]
                    ):
                        t0 = time.perf_counter()
                        restored = filter_fn(noisy_img)
                        total_time += time.perf_counter() - t0
                        count += 1

                        img_mses.append(calculate_mse(clean_img, restored))
                        img_psnrs.append(calculate_psnr(clean_img, restored))

                    seed_mses.append(float(np.mean(img_mses)))
                    seed_psnrs.append(float(np.mean(img_psnrs)))

                rows.append(
                    {
                        "noise_type": noise_type,
                        "level": level,
                        "filter": filter_name,
                        "mse_mean": float(np.mean(seed_mses)),
                        "mse_std": float(np.std(seed_mses)),
                        "psnr_mean": float(np.mean(seed_psnrs)),
                        "psnr_std": float(np.std(seed_psnrs)),
                        "avg_time_ms": (total_time / max(count, 1)) * 1000.0,
                        "num_images": len(loaded_images),
                        "num_seeds": len(seeds),
                    }
                )

    return rows


# ==========================================
# Cell 10: Main Function & Verification
# ==========================================

def main() -> None:
    """Verify hand-worked examples, NumPy parity, and run a dev-set check."""
    print("=" * 60)
    print("Running Image Restoration Module Verification")
    print("=" * 60)

    hand = run_hand_worked_example()
    print("\n[Hand-Worked 3x3 Patch Example]")
    print(f"  Center Median (expected 60)       : {hand['center_median']}")
    print(
        f"  Center Alpha-Trimmed (expected 56): {hand['center_alpha_trimmed']}"
    )
    print(f"  Center Mean (expected 73)         : {hand['center_mean']}")

    pairs = get_image_mask_pairs()
    if len(pairs) == 0:
        raise ValueError("No resized image-mask pairs found. Run data.py first.")

    train_pairs, _ = split_dataset(pairs, test_size=0.30, random_state=42)
    sample_img = load_image(train_pairs[0][0])

    parity = verify_numpy_implementations(sample_img, kernel_size=3)
    print("\n[NumPy vs OpenCV Parity Check (3x3)]")
    print(f"  Median Filter  : {parity['median']}")
    print(f"  Mean Filter    : {parity['arithmetic_mean']}")

    print("\n[Dev-Set Sample Restoration Study (5 images, medium noise)]")
    rows = evaluate_restoration_study(
        train_pairs,
        noise_types=["gaussian", "salt_pepper"],
        levels=["medium"],
        seeds=[42],
        max_images=5,
    )
    for row in rows:
        print(
            f"  {row['noise_type']:<11} | {row['filter']:<26} | "
            f"MSE: {row['mse_mean']:7.2f} | PSNR: {row['psnr_mean']:5.2f} dB"
        )

    print("\n" + "=" * 60)
    print("Restoration Module Verification Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
