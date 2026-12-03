# ==========================================
# segmentation.py
# Image Segmentation Module:
# Point, Line & Edge Detectors (Roberts, Prewitt,
# Sobel, Laplacian, LoG, Canny), Hough Transform,
# Thresholding (Global, Otsu, Adaptive),
# NumPy Implementations, and IoU Studies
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
        get_image_mask_pairs,
        load_ground_truth,
        load_image,
        split_dataset,
    )
    from .metrics import calculate_iou
else:
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.data import (
        get_image_mask_pairs,
        load_ground_truth,
        load_image,
        split_dataset,
    )
    from src.metrics import calculate_iou


# ==========================================
# Cell 1: Shared Helpers
# ==========================================

def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image to 2D grayscale uint8, or return a copy if 2D."""
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}")


def _pad_2d(
    channel: np.ndarray,
    pad: int,
    border_mode: str = "reflect",
) -> np.ndarray:
    """
    Pad a 2D array with explicit border handling matching OpenCV:
    - 'reflect': reflection without repeating edge (cv2.BORDER_REFLECT_101)
    - 'replicate': edge replication (cv2.BORDER_REPLICATE)
    - 'zero': zero padding (cv2.BORDER_CONSTANT, value=0)
    """
    mode_map = {
        "reflect": "reflect",
        "replicate": "edge",
        "zero": "constant",
    }
    if border_mode not in mode_map:
        raise ValueError(
            "border_mode must be 'reflect', 'replicate', or 'zero'"
        )
    return np.pad(channel, pad_width=pad, mode=mode_map[border_mode])


def _convolve_2d_numpy(
    channel: np.ndarray,
    kernel: np.ndarray,
    border_mode: str = "reflect",
) -> np.ndarray:
    """
    Pure NumPy 2D spatial correlation/convolution for odd-sized square kernels.
    Returns float64 response of the same (H, W) shape as input channel.
    """
    kh, kw = kernel.shape
    if kh != kw or kh % 2 == 0:
        raise ValueError(f"Expected odd square kernel, got shape {kernel.shape}")
    pad = kh // 2
    padded = _pad_2d(channel.astype(np.float64), pad=pad, border_mode=border_mode)
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", windows, kernel.astype(np.float64))


def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Rescale a non-negative float array linearly to uint8 [0, 255]."""
    arr_float = np.abs(arr).astype(np.float64)
    max_val = float(np.max(arr_float))
    if max_val <= 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr_float / max_val) * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


# ==========================================
# Cell 2: NumPy Implementations (From Scratch)
# ==========================================

def sobel_gradient_numpy(
    image: np.ndarray,
    border_mode: str = "reflect",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure NumPy implementation of 3x3 Sobel Gx, Gy, and gradient magnitude.
    Uses correlation kernels matching cv2.Sobel(..., borderType=BORDER_REFLECT_101).
    Returns (gx, gy, magnitude) as float64 arrays.
    """
    gray = _to_grayscale(image)
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

    gx = _convolve_2d_numpy(gray, kx, border_mode=border_mode)
    gy = _convolve_2d_numpy(gray, ky, border_mode=border_mode)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return gx, gy, magnitude


def otsu_threshold_numpy(
    image: np.ndarray,
    invert: bool = False,
) -> Tuple[int, np.ndarray]:
    """
    Pure NumPy implementation of Otsu's global thresholding.
    Maximizes between-class variance sigma_B^2(t) = w0 * w1 * (mu0 - mu1)^2.
    Returns (optimal_threshold, binary_mask_01) with uint8 values in {0, 1}.
    """
    gray = _to_grayscale(image)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    probs = hist / total

    bins = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(probs)
    w1 = 1.0 - w0
    cum_mean = np.cumsum(probs * bins)
    total_mean = cum_mean[-1]

    valid = (w0 > 0.0) & (w1 > 0.0)
    between_var = np.zeros(256, dtype=np.float64)
    between_var[valid] = (
        (total_mean * w0[valid] - cum_mean[valid]) ** 2
    ) / (w0[valid] * w1[valid])

    max_var = float(np.max(between_var))
    # Match OpenCV tie-breaking by averaging all indices achieving max variance
    best_indices = np.flatnonzero(np.isclose(between_var, max_var, rtol=0.0, atol=1e-12))
    thresh = int(np.mean(best_indices)) if best_indices.size > 0 else 0

    if invert:
        mask = (gray <= thresh).astype(np.uint8)
    else:
        mask = (gray > thresh).astype(np.uint8)
    return thresh, mask


# ==========================================
# Cell 3: Point, Line, and Edge Detectors
# ==========================================

def roberts_gradient(
    image: np.ndarray,
    border_mode: str = "replicate",
) -> np.ndarray:
    """
    Compute Roberts cross gradient magnitude using 2x2 diagonal kernels.
    Returns uint8 edge map normalized to [0, 255].
    """
    gray = _to_grayscale(image).astype(np.float64)
    padded = _pad_2d(gray, pad=1, border_mode=border_mode)
    # 2x2 Roberts cross differences aligned with top-left pixel
    h, w = gray.shape
    p = padded[1 : h + 2, 1 : w + 2]
    gx = p[:h, :w] - p[1:, 1:]
    gy = p[:h, 1:] - p[1:, :w]
    return _normalize_to_uint8(np.sqrt(gx ** 2 + gy ** 2))


def prewitt_gradient(
    image: np.ndarray,
    border_mode: str = "reflect",
) -> np.ndarray:
    """
    Compute 3x3 Prewitt gradient magnitude in pure NumPy.
    Returns uint8 edge map normalized to [0, 255].
    """
    gray = _to_grayscale(image)
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    gx = _convolve_2d_numpy(gray, kx, border_mode=border_mode)
    gy = _convolve_2d_numpy(gray, ky, border_mode=border_mode)
    return _normalize_to_uint8(np.sqrt(gx ** 2 + gy ** 2))


def sobel_gradient(
    image: np.ndarray,
    ksize: int = 3,
    border_type: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """
    Compute Sobel gradient magnitude using OpenCV cv2.Sobel.
    Returns uint8 edge map normalized to [0, 255].
    """
    gray = _to_grayscale(image)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize, borderType=border_type)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize, borderType=border_type)
    return _normalize_to_uint8(np.sqrt(gx ** 2 + gy ** 2))


def laplacian_detector(
    image: np.ndarray,
    ksize: int = 3,
    border_type: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """
    Compute second-order Laplacian edge response using cv2.Laplacian.
    Returns uint8 magnitude map normalized to [0, 255].
    """
    gray = _to_grayscale(image)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize, borderType=border_type)
    return _normalize_to_uint8(lap)


def log_detector(
    image: np.ndarray,
    blur_ksize: int = 5,
    sigma: float = 1.2,
    lap_ksize: int = 3,
) -> np.ndarray:
    """
    Laplacian of Gaussian (LoG) detector: Gaussian smoothing followed by Laplacian.
    Suppresses high-frequency noise sensitivity before second-order edge detection.
    """
    if blur_ksize < 3 or blur_ksize % 2 == 0:
        raise ValueError(f"blur_ksize must be odd >= 3, got {blur_ksize}")
    gray = _to_grayscale(image)
    smoothed = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), sigma)
    lap = cv2.Laplacian(smoothed, cv2.CV_64F, ksize=lap_ksize)
    return _normalize_to_uint8(lap)


def point_detection_mask(
    image: np.ndarray,
    threshold: Optional[float] = None,
    border_mode: str = "reflect",
) -> np.ndarray:
    """
    Detect isolated points using the standard 3x3 isotropic point mask
    [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]].
    Returns normalized uint8 response, or binary 0/1 mask if threshold is given.
    """
    gray = _to_grayscale(image)
    kernel = np.array(
        [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float64
    )
    response = np.abs(_convolve_2d_numpy(gray, kernel, border_mode=border_mode))
    if threshold is not None:
        return (response >= threshold).astype(np.uint8)
    return _normalize_to_uint8(response)


def line_detection_masks(
    image: np.ndarray,
    direction: str = "all",
    border_mode: str = "reflect",
) -> np.ndarray:
    """
    Apply 3x3 directional line detection masks ('horizontal', 'vertical',
    'diag_45', 'diag_135', or 'all' for maximum response across directions).
    """
    masks = {
        "horizontal": np.array(
            [[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], dtype=np.float64
        ),
        "vertical": np.array(
            [[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], dtype=np.float64
        ),
        "diag_45": np.array(
            [[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], dtype=np.float64
        ),
        "diag_135": np.array(
            [[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], dtype=np.float64
        ),
    }
    gray = _to_grayscale(image)
    if direction == "all":
        responses = [
            np.abs(_convolve_2d_numpy(gray, k, border_mode=border_mode))
            for k in masks.values()
        ]
        return _normalize_to_uint8(np.max(np.stack(responses, axis=0), axis=0))
    if direction not in masks:
        raise ValueError(
            "direction must be 'horizontal', 'vertical', 'diag_45', "
            "'diag_135', or 'all'"
        )
    resp = _convolve_2d_numpy(gray, masks[direction], border_mode=border_mode)
    return _normalize_to_uint8(resp)


# ==========================================
# Cell 4: Edge Linking & Hough Transform
# ==========================================

def canny_edge_linking(
    image: np.ndarray,
    low_threshold: Optional[int] = None,
    high_threshold: Optional[int] = None,
    blur_ksize: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """
    Canny edge detector with non-maximum suppression and hysteresis edge linking.
    If thresholds are None, derives them automatically from median intensity.
    Returns binary uint8 edge map with values in {0, 1}.
    """
    gray = _to_grayscale(image)
    if blur_ksize >= 3 and blur_ksize % 2 == 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), sigma)

    if low_threshold is None or high_threshold is None:
        med = float(np.median(gray))
        low_threshold = int(max(0, 0.67 * med))
        high_threshold = int(min(255, 1.33 * med))

    edges = cv2.Canny(gray, low_threshold, high_threshold)
    return (edges > 0).astype(np.uint8)


def hough_lines_detect(
    edge_map: np.ndarray,
    rho: float = 1.0,
    theta_rad: float = np.pi / 180.0,
    threshold: int = 50,
    min_line_length: int = 30,
    max_line_gap: int = 10,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    Probabilistic Hough Line Transform on a binary edge map.
    Returns (segments, line_mask) where line_mask has uint8 values in {0, 1}.
    """
    edges_255 = ((edge_map > 0).astype(np.uint8)) * 255
    lines = cv2.HoughLinesP(
        edges_255,
        rho=rho,
        theta=theta_rad,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    line_mask = np.zeros(edge_map.shape[:2], dtype=np.uint8)
    if lines is not None:
        segments = lines.reshape(-1, 4)
        for x1, y1, x2, y2 in segments:
            cv2.line(
                line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, thickness=2
            )
        return segments, line_mask
    return lines, line_mask


def hough_circles_detect(
    image: np.ndarray,
    dp: float = 1.2,
    min_dist: int = 60,
    param1: int = 100,
    param2: int = 35,
    min_radius: int = 20,
    max_radius: int = 180,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    Hough Circle Transform for locating roughly circular polyp structures.
    Returns (circles, filled_mask) where filled_mask has uint8 values in {0, 1}.
    """
    gray = _to_grayscale(image)
    smoothed = cv2.GaussianBlur(gray, (9, 9), 2.0)
    circles = cv2.HoughCircles(
        smoothed,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    mask = np.zeros(gray.shape, dtype=np.uint8)
    if circles is not None:
        rounded = np.rint(circles[0]).astype(np.int32)
        for cx, cy, r in rounded:
            cv2.circle(mask, (cx, cy), r, 1, thickness=-1)
    return circles, mask


# ==========================================
# Cell 5: Thresholding & Edge-Based Masks
# ==========================================

def global_threshold(
    image: np.ndarray,
    thresh: int = 127,
    invert: bool = False,
) -> np.ndarray:
    """
    Fixed global thresholding.
    Returns binary uint8 mask with values in {0, 1}.
    """
    gray = _to_grayscale(image)
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, thresh, 255, flag)
    return (binary > 0).astype(np.uint8)


def otsu_threshold(
    image: np.ndarray,
    invert: bool = False,
) -> Tuple[int, np.ndarray]:
    """
    OpenCV Otsu automatic thresholding.
    Returns (threshold_value, binary_mask_01) with uint8 values in {0, 1}.
    """
    gray = _to_grayscale(image)
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    thresh_val, binary = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
    return int(thresh_val), (binary > 0).astype(np.uint8)


def adaptive_threshold(
    image: np.ndarray,
    method: str = "gaussian",
    block_size: int = 21,
    c: int = 5,
    invert: bool = False,
) -> np.ndarray:
    """
    Local adaptive thresholding ('gaussian' or 'mean') to handle uneven lighting.
    Returns binary uint8 mask with values in {0, 1}.
    """
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"block_size must be odd >= 3, got {block_size}")
    if method == "gaussian":
        adaptive_method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    elif method == "mean":
        adaptive_method = cv2.ADAPTIVE_THRESH_MEAN_C
    else:
        raise ValueError("method must be 'gaussian' or 'mean'")

    gray = _to_grayscale(image)
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    binary = cv2.adaptiveThreshold(
        gray, 255, adaptive_method, thresh_type, block_size, c
    )
    return (binary > 0).astype(np.uint8)


def edge_based_segmentation(
    image: np.ndarray,
    detector: str = "sobel",
    close_ksize: int = 7,
) -> np.ndarray:
    """
    Convert an edge/gradient map into a region segmentation mask by Otsu
    thresholding the edge strength, closing small gaps, and filling contours.
    Returns binary uint8 mask with values in {0, 1}.
    """
    detectors: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "roberts": roberts_gradient,
        "prewitt": prewitt_gradient,
        "sobel": sobel_gradient,
        "laplacian": laplacian_detector,
        "log": log_detector,
        "canny": lambda img: canny_edge_linking(img) * 255,
    }
    if detector not in detectors:
        raise ValueError(
            "detector must be 'roberts', 'prewitt', 'sobel', "
            "'laplacian', 'log', or 'canny'"
        )

    edge_map = detectors[detector](image)
    if detector != "canny":
        _, edge_bin = cv2.threshold(
            edge_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    else:
        edge_bin = edge_map

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (close_ksize, close_ksize)
    )
    closed = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros(closed.shape, dtype=np.uint8)
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    return filled


# ==========================================
# Cell 6: NumPy vs OpenCV Verification
# ==========================================

def verify_numpy_implementations(
    image: np.ndarray,
) -> Dict[str, Dict[str, object]]:
    """
    Compare pure NumPy Sobel and Otsu implementations against OpenCV equivalents.
    Border handling is identical: BORDER_REFLECT_101 ('reflect') for Sobel.
    """
    gray = _to_grayscale(image)

    gx_np, gy_np, _ = sobel_gradient_numpy(gray, border_mode="reflect")
    gx_cv = cv2.Sobel(
        gray, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101
    )
    gy_cv = cv2.Sobel(
        gray, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101
    )
    sobel_diff = float(
        max(np.max(np.abs(gx_np - gx_cv)), np.max(np.abs(gy_np - gy_cv)))
    )

    t_np, mask_np = otsu_threshold_numpy(gray)
    t_cv, mask_cv = otsu_threshold(gray)
    mask_equal = bool(np.array_equal(mask_np, mask_cv))

    return {
        "sobel": {
            "allclose": bool(
                np.allclose(gx_np, gx_cv, atol=1e-9)
                and np.allclose(gy_np, gy_cv, atol=1e-9)
            ),
            "max_abs_diff": sobel_diff,
        },
        "otsu": {
            "thresh_numpy": t_np,
            "thresh_opencv": t_cv,
            "mask_exact_equal": mask_equal,
            "max_abs_diff": float(
                np.max(np.abs(mask_np.astype(np.int32) - mask_cv.astype(np.int32)))
            ),
        },
    }


def run_hand_worked_example() -> Dict[str, object]:
    """
    Verify NumPy Sobel, Otsu, and IoU against hand-worked 3x3 and 4x4 patches:
    1) 3x3 step edge [[0, 0, 100], [0, 0, 100], [0, 0, 100]] (replicate border):
       At center (1, 1): Gx = 1*100 + 2*100 + 1*100 = 400.0, Gy = 0.0, mag = 400.0.
    2) 4x4 bimodal patch (8 pixels at 20, 8 pixels at 200):
       Otsu separates {20} -> 0 and {200} -> 1 cleanly.
    3) IoU on pred=[1, 1, 0, 0] and gt=[1, 0, 1, 0]:
       |A & B| = 1, |A | B| = 3 -> IoU = 1/3.
    """
    step_patch = np.array(
        [[0, 0, 100], [0, 0, 100], [0, 0, 100]], dtype=np.uint8
    )
    gx, gy, mag = sobel_gradient_numpy(step_patch, border_mode="replicate")
    assert np.isclose(gx[1, 1], 400.0)
    assert np.isclose(gy[1, 1], 0.0)
    assert np.isclose(mag[1, 1], 400.0)

    bimodal_patch = np.array(
        [
            [20, 20, 200, 200],
            [20, 20, 200, 200],
            [20, 20, 200, 200],
            [20, 20, 200, 200],
        ],
        dtype=np.uint8,
    )
    t_np, mask_np = otsu_threshold_numpy(bimodal_patch)
    t_cv, mask_cv = otsu_threshold(bimodal_patch)
    expected_mask = np.array(
        [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]],
        dtype=np.uint8,
    )
    assert np.array_equal(mask_np, expected_mask)
    assert np.array_equal(mask_np, mask_cv)

    pred_ex = np.array([1, 1, 0, 0], dtype=np.uint8)
    gt_ex = np.array([1, 0, 1, 0], dtype=np.uint8)
    iou_ex = calculate_iou(pred_ex, gt_ex)
    assert np.isclose(iou_ex, 1.0 / 3.0)

    return {
        "sobel_center_gx": float(gx[1, 1]),
        "sobel_center_gy": float(gy[1, 1]),
        "sobel_center_mag": float(mag[1, 1]),
        "otsu_thresh_numpy": t_np,
        "otsu_thresh_opencv": t_cv,
        "otsu_matches_expected": True,
        "sample_iou": iou_ex,
    }


# ==========================================
# Cell 7: Threshold & Detector Studies
# ==========================================

def run_threshold_study(
    image_pairs: List[Tuple[Path, Path]],
    max_images: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Evaluate Global, Otsu, and Adaptive thresholding methods on development pairs.
    Reports mean +/- std IoU against ground-truth masks and runtime per image.
    """
    selected = image_pairs[:max_images] if max_images else image_pairs
    samples = [
        (load_image(img_p), load_ground_truth(msk_p))
        for img_p, msk_p in selected
    ]

    methods: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "global_127": lambda img: global_threshold(img, thresh=127),
        "global_127_inv": lambda img: global_threshold(
            img, thresh=127, invert=True
        ),
        "otsu": lambda img: otsu_threshold(img)[1],
        "otsu_inv": lambda img: otsu_threshold(img, invert=True)[1],
        "adaptive_mean_21": lambda img: adaptive_threshold(
            img, method="mean", block_size=21, c=5
        ),
        "adaptive_gaussian_21": lambda img: adaptive_threshold(
            img, method="gaussian", block_size=21, c=5
        ),
        "adaptive_gaussian_21_inv": lambda img: adaptive_threshold(
            img, method="gaussian", block_size=21, c=5, invert=True
        ),
    }

    rows: List[Dict[str, object]] = []
    for name, fn in methods.items():
        ious: List[float] = []
        total_time = 0.0
        for img, gt in samples:
            t0 = time.perf_counter()
            pred = fn(img)
            total_time += time.perf_counter() - t0
            ious.append(calculate_iou(pred, gt))

        rows.append(
            {
                "method": name,
                "iou_mean": float(np.mean(ious)),
                "iou_std": float(np.std(ious)),
                "avg_time_ms": (total_time / max(len(samples), 1)) * 1000.0,
                "num_images": len(samples),
            }
        )
    return rows


def run_detector_study(
    image_pairs: List[Tuple[Path, Path]],
    max_images: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Compare edge-based segmentation IoU across Roberts, Prewitt, Sobel,
    Laplacian, LoG, Canny, and Hough Circles on development image pairs.
    """
    selected = image_pairs[:max_images] if max_images else image_pairs
    samples = [
        (load_image(img_p), load_ground_truth(msk_p))
        for img_p, msk_p in selected
    ]

    detectors: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "roberts_edge_seg": lambda img: edge_based_segmentation(img, "roberts"),
        "prewitt_edge_seg": lambda img: edge_based_segmentation(img, "prewitt"),
        "sobel_edge_seg": lambda img: edge_based_segmentation(img, "sobel"),
        "laplacian_edge_seg": lambda img: edge_based_segmentation(
            img, "laplacian"
        ),
        "log_edge_seg": lambda img: edge_based_segmentation(img, "log"),
        "canny_edge_seg": lambda img: edge_based_segmentation(img, "canny"),
        "hough_circles": lambda img: hough_circles_detect(img)[1],
    }

    rows: List[Dict[str, object]] = []
    for name, fn in detectors.items():
        ious: List[float] = []
        total_time = 0.0
        for img, gt in samples:
            t0 = time.perf_counter()
            pred = fn(img)
            total_time += time.perf_counter() - t0
            ious.append(calculate_iou(pred, gt))

        rows.append(
            {
                "detector": name,
                "iou_mean": float(np.mean(ious)),
                "iou_std": float(np.std(ious)),
                "avg_time_ms": (total_time / max(len(samples), 1)) * 1000.0,
                "num_images": len(samples),
            }
        )
    return rows


# ==========================================
# Cell 8: Main Function & Verification
# ==========================================

def main() -> None:
    """Verify hand-worked examples, NumPy parity, and run dev-set studies."""
    print("=" * 60)
    print("Running Image Segmentation Module Verification")
    print("=" * 60)

    hand = run_hand_worked_example()
    print("\n[Hand-Worked 3x3 Sobel & 4x4 Otsu Example]")
    print(f"  Sobel Gx (expected 400.0) : {hand['sobel_center_gx']:.1f}")
    print(f"  Sobel Gy (expected 0.0)   : {hand['sobel_center_gy']:.1f}")
    print(
        f"  Otsu Threshold (NP vs CV) : "
        f"{hand['otsu_thresh_numpy']} vs {hand['otsu_thresh_opencv']}"
    )
    print(f"  Sample IoU (expected 0.33): {hand['sample_iou']:.4f}")

    pairs = get_image_mask_pairs()
    if len(pairs) == 0:
        raise ValueError("No resized image-mask pairs found. Run data.py first.")

    train_pairs, _ = split_dataset(pairs, test_size=0.30, random_state=42)
    sample_img = load_image(train_pairs[0][0])

    parity = verify_numpy_implementations(sample_img)
    print("\n[NumPy vs OpenCV Parity Check]")
    print(f"  Sobel : {parity['sobel']}")
    print(f"  Otsu  : {parity['otsu']}")

    print("\n[Threshold Method Study (5 dev images)]")
    for row in run_threshold_study(train_pairs, max_images=5):
        print(
            f"  {row['method']:<24} | IoU: {row['iou_mean']:.4f} "
            f"+/- {row['iou_std']:.4f} | Time: {row['avg_time_ms']:5.2f} ms"
        )

    print("\n[Detector & Edge-Based Study (5 dev images)]")
    for row in run_detector_study(train_pairs, max_images=5):
        print(
            f"  {row['detector']:<20} | IoU: {row['iou_mean']:.4f} "
            f"+/- {row['iou_std']:.4f} | Time: {row['avg_time_ms']:5.2f} ms"
        )

    print("\n" + "=" * 60)
    print("Segmentation Module Verification Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
