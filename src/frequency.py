# ==========================================
# frequency.py
# Frequency-Domain Processing Module:
# 2D DFT / IDFT, Centred Log-Magnitude Spectrum,
# Ideal, Butterworth, and Gaussian LPF/HPF,
# Cutoff D0 Study, and Spatial vs Frequency Ablation
# ==========================================

import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

# Support package and direct execution
if __package__:
    from .data import get_image_mask_pairs, load_image, split_dataset
    from .metrics import calculate_mse, calculate_psnr
    from .restoration import (
        apply_controlled_degradation,
        arithmetic_mean_filter,
        median_filter,
    )
else:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.data import get_image_mask_pairs, load_image, split_dataset
    from src.metrics import calculate_mse, calculate_psnr
    from src.restoration import (
        apply_controlled_degradation,
        arithmetic_mean_filter,
        median_filter,
    )


# ==========================================
# Cell 1: Shared Helpers
# ==========================================

def _apply_channelwise(
    image: np.ndarray,
    fn_2d: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply a 2D frequency operation independently to grayscale or RGB channels."""
    if image.ndim == 2:
        return fn_2d(image)
    if image.ndim == 3:
        channels = [fn_2d(image[..., ch]) for ch in range(image.shape[2])]
        return np.stack(channels, axis=-1)
    raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}")


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to 2D grayscale, or return a copy if already 2D."""
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}")


def _pad_for_dft(
    channel: np.ndarray,
    pad_mode: str = "none",
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Optionally pad a 2D channel to (2H, 2W) to avoid circular wraparound.
    Supported pad_mode: 'none', 'zero', 'reflect'.
    """
    h, w = channel.shape
    if pad_mode == "none":
        return channel.astype(np.float64), (h, w)
    if pad_mode == "zero":
        padded = np.pad(
            channel.astype(np.float64), ((0, h), (0, w)), mode="constant"
        )
        return padded, (h, w)
    if pad_mode == "reflect":
        padded = np.pad(
            channel.astype(np.float64), ((0, h), (0, w)), mode="reflect"
        )
        return padded, (h, w)
    raise ValueError("pad_mode must be 'none', 'zero', or 'reflect'")


# ==========================================
# Cell 2: DFT, Spectrum, and IDFT
# ==========================================

def dft_matrix_numpy(patch: np.ndarray) -> np.ndarray:
    """
    Pure first-principles 2D DFT using explicit Fourier basis matrices W_M @ f @ W_N.
    Intended for small patches and hand-worked verification (O(N^3) complexity).
    """
    arr = np.asarray(patch, dtype=np.float64)
    m, n = arr.shape
    u = np.arange(m)[:, None]
    x = np.arange(m)[None, :]
    y = np.arange(n)[:, None]
    v = np.arange(n)[None, :]

    w_m = np.exp(-2j * np.pi * (u @ x) / m)
    w_n = np.exp(-2j * np.pi * (y @ v) / n)
    return w_m @ arr @ w_n


def compute_dft_numpy(channel: np.ndarray) -> np.ndarray:
    """Compute centred 2D DFT of a 2D array using NumPy fft2 and fftshift."""
    f_transform = np.fft.fft2(np.asarray(channel, dtype=np.float64))
    return np.fft.fftshift(f_transform)


def compute_idft_numpy(f_shift: np.ndarray) -> np.ndarray:
    """Compute inverse 2D DFT from a centred spectrum using NumPy ifftshift/ifft2."""
    f_ishift = np.fft.ifftshift(f_shift)
    spatial = np.fft.ifft2(f_ishift)
    return np.real(spatial)


def compute_dft_opencv(channel: np.ndarray) -> np.ndarray:
    """Compute centred 2D DFT using OpenCV cv2.dft (returns complex128 array)."""
    dft = cv2.dft(
        np.asarray(channel, dtype=np.float64), flags=cv2.DFT_COMPLEX_OUTPUT
    )
    complex_dft = dft[..., 0] + 1j * dft[..., 1]
    return np.fft.fftshift(complex_dft)


def compute_idft_opencv(f_shift: np.ndarray) -> np.ndarray:
    """Compute inverse 2D DFT from a centred spectrum using OpenCV cv2.idft."""
    f_ishift = np.fft.ifftshift(f_shift)
    dft_planes = np.stack(
        [np.real(f_ishift), np.imag(f_ishift)], axis=-1
    ).astype(np.float64)
    return cv2.idft(dft_planes, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)


def compute_log_magnitude_spectrum(
    image_or_spectrum: np.ndarray,
    is_spectrum: bool = False,
) -> np.ndarray:
    """
    Compute centred log-magnitude Fourier spectrum normalized to uint8 [0, 255].
    Accepts either a spatial image (2D/3D) or an already-computed complex spectrum.
    """
    if is_spectrum:
        f_shift = image_or_spectrum
    else:
        gray = _to_grayscale(image_or_spectrum)
        f_shift = compute_dft_numpy(gray)

    magnitude = np.log1p(np.abs(f_shift))
    max_val = float(np.max(magnitude))
    if max_val <= 1e-12:
        return np.zeros(magnitude.shape, dtype=np.uint8)
    scaled = (magnitude / max_val) * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def compute_high_freq_energy_ratio(
    f_shift: np.ndarray,
    cutoff_d0: float = 50.0,
) -> float:
    """Return fraction of total spectral energy located beyond radius D0."""
    distances = create_distance_grid(f_shift.shape)
    power = np.abs(f_shift) ** 2
    total_energy = float(np.sum(power))
    if total_energy <= 1e-12:
        return 0.0
    high_energy = float(np.sum(power[distances > cutoff_d0]))
    return high_energy / total_energy


# ==========================================
# Cell 3: Frequency-Domain Filter Masks
# ==========================================

def create_distance_grid(shape: Tuple[int, int]) -> np.ndarray:
    """Compute Euclidean distance D(u, v) from the centred spectrum origin."""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows, dtype=np.float64)[:, None] - crow
    v = np.arange(cols, dtype=np.float64)[None, :] - ccol
    return np.sqrt(u ** 2 + v ** 2)


def create_frequency_filter(
    shape: Tuple[int, int],
    filter_family: str = "butterworth",
    filter_type: str = "lowpass",
    cutoff_d0: float = 50.0,
    order: int = 2,
) -> np.ndarray:
    """
    Construct a 2D frequency-domain transfer function H(u, v) in [0, 1].
    - filter_family: 'ideal', 'butterworth', or 'gaussian'
    - filter_type: 'lowpass' or 'highpass'
    - cutoff_d0: cutoff frequency radius D0 > 0
    - order: Butterworth filter order n >= 1
    """
    if cutoff_d0 <= 0:
        raise ValueError(f"cutoff_d0 must be > 0, got {cutoff_d0}")
    if filter_type not in ("lowpass", "highpass"):
        raise ValueError("filter_type must be 'lowpass' or 'highpass'")

    d = create_distance_grid(shape)

    if filter_family == "ideal":
        lpf = (d <= cutoff_d0).astype(np.float64)
    elif filter_family == "butterworth":
        if order < 1:
            raise ValueError(f"Butterworth order must be >= 1, got {order}")
        lpf = 1.0 / (1.0 + (d / float(cutoff_d0)) ** (2 * order))
    elif filter_family == "gaussian":
        lpf = np.exp(-(d ** 2) / (2.0 * (float(cutoff_d0) ** 2)))
    else:
        raise ValueError(
            "filter_family must be 'ideal', 'butterworth', or 'gaussian'"
        )

    if filter_type == "lowpass":
        return lpf
    return 1.0 - lpf


# ==========================================
# Cell 4: Apply Frequency-Domain Filtering
# ==========================================

def apply_frequency_filter(
    image: np.ndarray,
    filter_family: str = "butterworth",
    filter_type: str = "lowpass",
    cutoff_d0: float = 50.0,
    order: int = 2,
    pad_mode: str = "none",
    highpass_abs: bool = True,
) -> np.ndarray:
    """
    Filter an image in the frequency domain using Ideal, Butterworth, or Gaussian masks.
    - pad_mode: 'none' (fast M x N DFT), 'zero', or 'reflect' (2M x 2N padding).
    - highpass_abs: when True, takes |spatial| for high-pass visibility in uint8.
    """
    def _filter_2d(channel: np.ndarray) -> np.ndarray:
        padded, (orig_h, orig_w) = _pad_for_dft(channel, pad_mode=pad_mode)
        f_shift = compute_dft_numpy(padded)
        mask_h = create_frequency_filter(
            padded.shape,
            filter_family=filter_family,
            filter_type=filter_type,
            cutoff_d0=cutoff_d0,
            order=order,
        )
        filtered_shift = f_shift * mask_h
        spatial = compute_idft_numpy(filtered_shift)[:orig_h, :orig_w]
        if filter_type == "highpass" and highpass_abs:
            spatial = np.abs(spatial)
        return np.clip(np.rint(spatial), 0, 255).astype(np.uint8)

    return _apply_channelwise(image, _filter_2d)


def ideal_filter(
    image: np.ndarray,
    cutoff_d0: float = 50.0,
    filter_type: str = "lowpass",
    pad_mode: str = "none",
) -> np.ndarray:
    """Apply an Ideal Low-Pass or High-Pass filter (sharp cutoff, causes ringing)."""
    return apply_frequency_filter(
        image,
        filter_family="ideal",
        filter_type=filter_type,
        cutoff_d0=cutoff_d0,
        pad_mode=pad_mode,
    )


def butterworth_filter(
    image: np.ndarray,
    cutoff_d0: float = 50.0,
    order: int = 2,
    filter_type: str = "lowpass",
    pad_mode: str = "none",
) -> np.ndarray:
    """Apply a Butterworth Low-Pass or High-Pass filter of order n."""
    return apply_frequency_filter(
        image,
        filter_family="butterworth",
        filter_type=filter_type,
        cutoff_d0=cutoff_d0,
        order=order,
        pad_mode=pad_mode,
    )


def gaussian_frequency_filter(
    image: np.ndarray,
    cutoff_d0: float = 50.0,
    filter_type: str = "lowpass",
    pad_mode: str = "none",
) -> np.ndarray:
    """Apply a Gaussian Low-Pass or High-Pass filter (smooth roll-off, no ringing)."""
    return apply_frequency_filter(
        image,
        filter_family="gaussian",
        filter_type=filter_type,
        cutoff_d0=cutoff_d0,
        pad_mode=pad_mode,
    )


def filter_with_spectra(
    image: np.ndarray,
    filter_family: str = "butterworth",
    filter_type: str = "lowpass",
    cutoff_d0: float = 50.0,
    order: int = 2,
) -> Dict[str, object]:
    """
    Apply frequency filtering on grayscale luminance and return spatial output,
    transfer mask, and before/after centred log-magnitude spectra + energy ratio.
    """
    gray = _to_grayscale(image)
    f_before = compute_dft_numpy(gray)
    mask_h = create_frequency_filter(
        gray.shape,
        filter_family=filter_family,
        filter_type=filter_type,
        cutoff_d0=cutoff_d0,
        order=order,
    )
    f_after = f_before * mask_h
    spatial = compute_idft_numpy(f_after)
    if filter_type == "highpass":
        spatial = np.abs(spatial)
    restored = np.clip(np.rint(spatial), 0, 255).astype(np.uint8)

    return {
        "input_gray": gray,
        "output_gray": restored,
        "mask": mask_h,
        "spectrum_before": compute_log_magnitude_spectrum(
            f_before, is_spectrum=True
        ),
        "spectrum_after": compute_log_magnitude_spectrum(
            f_after, is_spectrum=True
        ),
        "hf_energy_before": compute_high_freq_energy_ratio(f_before, cutoff_d0),
        "hf_energy_after": compute_high_freq_energy_ratio(f_after, cutoff_d0),
    }


# ==========================================
# Cell 5: NumPy vs OpenCV Verification
# ==========================================

def verify_numpy_vs_opencv(image: np.ndarray) -> Dict[str, Dict[str, float]]:
    """
    Verify NumPy DFT / IDFT parity against OpenCV cv2.dft / cv2.idft
    and check Butterworth round-trip reconstruction accuracy.
    """
    gray = _to_grayscale(image)
    f_np = compute_dft_numpy(gray)
    f_cv = compute_dft_opencv(gray)
    dft_max_diff = float(np.max(np.abs(f_np - f_cv)))

    rec_np = compute_idft_numpy(f_np)
    rec_cv = compute_idft_opencv(f_cv)
    idft_max_diff = float(np.max(np.abs(rec_np - rec_cv)))

    rec_uint8 = np.clip(np.rint(rec_np), 0, 255).astype(np.uint8)
    roundtrip_exact = bool(np.array_equal(gray, rec_uint8))

    return {
        "dft": {
            "max_abs_diff": dft_max_diff,
            "allclose": bool(np.allclose(f_np, f_cv, atol=1e-6)),
        },
        "idft": {
            "max_abs_diff": idft_max_diff,
            "roundtrip_uint8_exact": roundtrip_exact,
        },
    }


def run_hand_worked_example() -> Dict[str, object]:
    """
    Verify small-patch DFT and frequency filter formulas against hand calculations:
    1) 4x4 constant patch (all 10s): F(0, 0) = 160, all other bins = 0.
    2) 5x5 distance & filter values with D0 = 2.0, n = 2:
       - Center (2, 2), D = 0: Ideal = 1.0, Butterworth = 1.0, Gaussian = 1.0
       - Point  (2, 4), D = 2: Ideal = 1.0, Butterworth = 0.5,
         Gaussian = exp(-0.5) ~= 0.60653066
       - Corner (0, 0), D = sqrt(8): Ideal = 0.0
    """
    patch_4x4 = np.full((4, 4), 10, dtype=np.uint8)
    f_mat = dft_matrix_numpy(patch_4x4)
    f_fft = np.fft.fft2(patch_4x4.astype(np.float64))

    assert np.isclose(np.real(f_mat[0, 0]), 160.0)
    assert np.allclose(f_mat, f_fft, atol=1e-9)

    mask_ideal = create_frequency_filter((5, 5), "ideal", "lowpass", cutoff_d0=2.0)
    mask_bw = create_frequency_filter(
        (5, 5), "butterworth", "lowpass", cutoff_d0=2.0, order=2
    )
    mask_gauss = create_frequency_filter(
        (5, 5), "gaussian", "lowpass", cutoff_d0=2.0
    )

    assert np.isclose(mask_ideal[2, 2], 1.0)
    assert np.isclose(mask_ideal[0, 0], 0.0)
    assert np.isclose(mask_bw[2, 4], 0.5)
    assert np.isclose(mask_gauss[2, 4], np.exp(-0.5))

    return {
        "dft_4x4_dc": float(np.real(f_mat[0, 0])),
        "dft_matrix_vs_fft_max_diff": float(np.max(np.abs(f_mat - f_fft))),
        "ideal_at_center": float(mask_ideal[2, 2]),
        "ideal_at_corner": float(mask_ideal[0, 0]),
        "butterworth_at_d0": float(mask_bw[2, 4]),
        "gaussian_at_d0": float(mask_gauss[2, 4]),
    }


# ==========================================
# Cell 6: Cutoff D0 Study & Spatial vs Frequency Ablation
# ==========================================

def run_cutoff_study(
    clean_image: np.ndarray,
    degraded_image: np.ndarray,
    cutoff_values: Iterable[float] = (20.0, 50.0, 90.0),
    filter_families: Iterable[str] = ("ideal", "butterworth", "gaussian"),
    order: int = 2,
) -> List[Dict[str, object]]:
    """
    Tune cutoff frequency D0 across filter families on a clean/degraded image pair.
    Measures MSE, PSNR, high-frequency energy ratio, and runtime.
    """
    rows: List[Dict[str, object]] = []
    gray_degraded = _to_grayscale(degraded_image)
    f_orig = compute_dft_numpy(gray_degraded)

    for family in filter_families:
        for d0 in cutoff_values:
            t0 = time.perf_counter()
            restored = apply_frequency_filter(
                degraded_image,
                filter_family=family,
                filter_type="lowpass",
                cutoff_d0=d0,
                order=order,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            mask_h = create_frequency_filter(
                gray_degraded.shape,
                filter_family=family,
                filter_type="lowpass",
                cutoff_d0=d0,
                order=order,
            )
            hf_after = compute_high_freq_energy_ratio(
                f_orig * mask_h, cutoff_d0=d0
            )
            rows.append(
                {
                    "filter_family": family,
                    "cutoff_d0": float(d0),
                    "order": order if family == "butterworth" else None,
                    "mse": calculate_mse(clean_image, restored),
                    "psnr": calculate_psnr(clean_image, restored),
                    "hf_energy_after": hf_after,
                    "time_ms": elapsed_ms,
                }
            )
    return rows


def compare_spatial_vs_frequency(
    image_pairs: List[Tuple[Path, Path]],
    noise_type: str = "gaussian",
    level: str = "medium",
    seeds: Optional[List[int]] = None,
    cutoff_d0: float = 60.0,
    butterworth_order: int = 2,
    spatial_kernel_size: int = 5,
    spatial_sigma: float = 1.5,
    max_images: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Run the Spatial vs Frequency smoothing ablation study on development pairs.
    Reports mean +/- std MSE, PSNR, and average runtime per image across seeds.
    """
    if seeds is None:
        seeds = [42, 43, 44]

    selected_pairs = image_pairs[:max_images] if max_images else image_pairs
    loaded_images = [load_image(img_path) for img_path, _ in selected_pairs]

    methods: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "trivial_unprocessed": lambda img: img.copy(),
        "spatial_median_3x3": lambda img: median_filter(img, kernel_size=3),
        f"spatial_mean_{spatial_kernel_size}x{spatial_kernel_size}": (
            lambda img: arithmetic_mean_filter(
                img, kernel_size=spatial_kernel_size
            )
        ),
        f"spatial_gaussian_{spatial_kernel_size}x{spatial_kernel_size}": (
            lambda img: cv2.GaussianBlur(
                img,
                (spatial_kernel_size, spatial_kernel_size),
                spatial_sigma,
            )
        ),
        f"freq_ideal_d{int(cutoff_d0)}": (
            lambda img: ideal_filter(img, cutoff_d0=cutoff_d0)
        ),
        f"freq_butterworth_d{int(cutoff_d0)}_n{butterworth_order}": (
            lambda img: butterworth_filter(
                img, cutoff_d0=cutoff_d0, order=butterworth_order
            )
        ),
        f"freq_gaussian_d{int(cutoff_d0)}": (
            lambda img: gaussian_frequency_filter(img, cutoff_d0=cutoff_d0)
        ),
    }

    degraded_by_seed: Dict[int, List[np.ndarray]] = {
        seed: [
            apply_controlled_degradation(
                img, noise_type=noise_type, level=level, seed=seed + idx
            )
            for idx, img in enumerate(loaded_images)
        ]
        for seed in seeds
    }

    rows: List[Dict[str, object]] = []
    for method_name, method_fn in methods.items():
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
                restored = method_fn(noisy_img)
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
                "method": method_name,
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
# Cell 7: Main Function & Verification
# ==========================================

def main() -> None:
    """Verify hand-worked DFT/masks, OpenCV parity, D0 study, and ablation."""
    print("=" * 60)
    print("Running Frequency-Domain Module Verification")
    print("=" * 60)

    hand = run_hand_worked_example()
    print("\n[Hand-Worked 4x4 DFT & 5x5 Mask Example]")
    print(f"  4x4 Constant DC (expected 160.0) : {hand['dft_4x4_dc']:.2f}")
    print(
        f"  DFT Matrix vs FFT Max Diff       : "
        f"{hand['dft_matrix_vs_fft_max_diff']:.2e}"
    )
    print(
        f"  Butterworth at D=D0 (exp 0.5)    : {hand['butterworth_at_d0']:.4f}"
    )
    print(
        f"  Gaussian at D=D0 (exp 0.6065)    : {hand['gaussian_at_d0']:.4f}"
    )

    pairs = get_image_mask_pairs()
    if len(pairs) == 0:
        raise ValueError("No resized image-mask pairs found. Run data.py first.")

    train_pairs, _ = split_dataset(pairs, test_size=0.30, random_state=42)
    sample_img = load_image(train_pairs[0][0])

    parity = verify_numpy_vs_opencv(sample_img)
    print("\n[NumPy vs OpenCV DFT/IDFT Parity Check]")
    print(f"  DFT  : {parity['dft']}")
    print(f"  IDFT : {parity['idft']}")

    noisy_sample = apply_controlled_degradation(
        sample_img, noise_type="gaussian", level="medium", seed=42
    )
    print("\n[Cutoff D0 Study on Gaussian-Noisy Sample]")
    cutoff_rows = run_cutoff_study(
        sample_img,
        noisy_sample,
        cutoff_values=(20.0, 50.0, 90.0),
    )
    for row in cutoff_rows:
        print(
            f"  {row['filter_family']:<11} | D0={row['cutoff_d0']:4.0f} | "
            f"MSE: {row['mse']:7.2f} | PSNR: {row['psnr']:5.2f} dB"
        )

    print("\n[Spatial vs Frequency Smoothing Ablation (5 dev images)]")
    ablation_rows = compare_spatial_vs_frequency(
        train_pairs,
        noise_type="gaussian",
        level="medium",
        seeds=[42],
        cutoff_d0=60.0,
        max_images=5,
    )
    for row in ablation_rows:
        print(
            f"  {row['method']:<28} | MSE: {row['mse_mean']:7.2f} | "
            f"PSNR: {row['psnr_mean']:5.2f} dB | "
            f"Time: {row['avg_time_ms']:5.1f} ms"
        )

    print("\n" + "=" * 60)
    print("Frequency-Domain Module Verification Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
