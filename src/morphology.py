

"""Morphological refinement, component measurements, and failure analysis."""

from itertools import product
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Support package and direct execution.
if __package__:
    from .metrics import calculate_iou
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.metrics import calculate_iou


def _as_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Validate a 2-D mask and normalize its foreground to uint8 values 0 or 1."""
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"mask must be a 2-D array, got shape {array.shape}")
    if array.size == 0:
        raise ValueError("mask must not be empty")
    return (array > 0).astype(np.uint8)


def _validate_size(size: int) -> int:
    """Return an odd positive structuring-element size or raise ValueError."""
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)):
        raise ValueError(f"size must be a positive odd integer, got {size!r}")
    size = int(size)
    if size < 1 or size % 2 == 0:
        raise ValueError(f"size must be a positive odd integer, got {size!r}")
    return size


def _make_kernel(shape: str, size: int) -> np.ndarray:
    """Create a supported OpenCV structuring element."""
    size = _validate_size(size)
    if not isinstance(shape, str):
        raise ValueError("shape must be 'rect', 'ellipse', or 'cross'")

    shape_name = shape.strip().lower()
    shape_types = {
        "rect": cv2.MORPH_RECT,
        "rectangle": cv2.MORPH_RECT,
        "rectangular": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "disk": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    if shape_name not in shape_types:
        raise ValueError(
            f"unsupported shape {shape!r}; choose 'rect', 'ellipse', or 'cross'"
        )

    return cv2.getStructuringElement(shape_types[shape_name], (size, size))


# NumPy morphology implementations (written from scratch).
def erosion_numpy(
    mask: np.ndarray,
    shape: str = "rect",
    size: int = 3,
) -> np.ndarray:
    """Erode a binary mask with NumPy and return uint8 values 0 or 1.

    Constant padding uses foreground (1), the identity of logical AND, matching
    OpenCV's default erosion border for binary masks. The centred anchor gives
    output size ``(N - F + 2P) / S + 1 = N`` for ``P=(F-1)/2`` and ``S=1``.
    Odd rect, ellipse, and cross kernels are symmetric, so reflecting the
    structuring element does not change the result.
    """
    binary_mask = _as_binary_mask(mask).astype(bool, copy=False)
    kernel = _make_kernel(shape, size)
    radius = kernel.shape[0] // 2
    height, width = binary_mask.shape
    padded = np.pad(
        binary_mask,
        ((radius, radius), (radius, radius)),
        mode="constant",
        constant_values=True,
    )
    result = np.ones(binary_mask.shape, dtype=bool)
    for row, column in np.argwhere(kernel):
        result &= padded[row : row + height, column : column + width]
    return result.astype(np.uint8)


def dilation_numpy(
    mask: np.ndarray,
    shape: str = "rect",
    size: int = 3,
) -> np.ndarray:
    """Dilate a binary mask with NumPy and return uint8 values 0 or 1.

    Constant padding uses background (0), the identity of logical OR, matching
    OpenCV's default dilation border for binary masks. The centred anchor gives
    output size ``(N - F + 2P) / S + 1 = N`` for ``P=(F-1)/2`` and ``S=1``.
    Odd rect, ellipse, and cross kernels are symmetric, so reflecting the
    structuring element does not change the result.
    """
    binary_mask = _as_binary_mask(mask).astype(bool, copy=False)
    kernel = _make_kernel(shape, size)
    radius = kernel.shape[0] // 2
    height, width = binary_mask.shape
    padded = np.pad(
        binary_mask,
        ((radius, radius), (radius, radius)),
        mode="constant",
        constant_values=False,
    )
    result = np.zeros(binary_mask.shape, dtype=bool)
    for row, column in np.argwhere(kernel):
        result |= padded[row : row + height, column : column + width]
    return result.astype(np.uint8)


def opening_numpy(
    mask: np.ndarray,
    shape: str = "rect",
    size: int = 3,
) -> np.ndarray:
    """Apply NumPy erosion then dilation, preserving the input dimensions.

    Each operation uses its OpenCV-matching constant border: foreground (1)
    for erosion and background (0) for dilation. With odd filter size ``F``,
    ``P=(F-1)/2``, and stride ``S=1``, each output size is
    ``(N - F + 2P) / S + 1 = N``.
    """
    return dilation_numpy(erosion_numpy(mask, shape, size), shape, size)


def closing_numpy(
    mask: np.ndarray,
    shape: str = "rect",
    size: int = 3,
) -> np.ndarray:
    """Apply NumPy dilation then erosion, preserving the input dimensions.

    Each operation uses its OpenCV-matching constant border: background (0)
    for dilation and foreground (1) for erosion. With odd filter size ``F``,
    ``P=(F-1)/2``, and stride ``S=1``, each output size is
    ``(N - F + 2P) / S + 1 = N``.
    """
    return erosion_numpy(dilation_numpy(mask, shape, size), shape, size)


def verify_numpy_implementations() -> Dict[str, Dict[str, object]]:
    """Compare NumPy morphology with OpenCV defaults on seeded binary masks.

    The cases include several densities, small and non-square shapes, explicit
    empty/full inputs, and foreground blocks touching every image border.
    Timing uses one seeded 512x512 mask with a 5x5 rectangular kernel.
    """
    rng = np.random.default_rng(2026)
    masks: List[np.ndarray] = []
    for height, width in ((1, 1), (2, 5), (5, 3), (7, 11), (16, 9)):
        for density in (0.15, 0.5, 0.85):
            masks.append(
                (rng.random((height, width)) < density).astype(np.uint8)
            )
    for height, width in ((2, 4), (5, 8), (13, 17)):
        for row, column in (
            (0, 0),
            (0, width - 2),
            (height - 2, 0),
            (height - 2, width - 2),
        ):
            border_mask = np.zeros((height, width), dtype=np.uint8)
            border_mask[
                row : min(row + 3, height), column : min(column + 3, width)
            ] = 1
            masks.append(border_mask)
    masks.extend(
        [
            np.zeros((1, 1), dtype=np.uint8),
            np.ones((1, 1), dtype=np.uint8),
            np.zeros((5, 7), dtype=np.uint8),
            np.ones((5, 7), dtype=np.uint8),
        ]
    )

    numpy_operations = {
        "erosion": erosion_numpy,
        "dilation": dilation_numpy,
        "opening": opening_numpy,
        "closing": closing_numpy,
    }
    results: Dict[str, Dict[str, object]] = {}
    timing_mask = (rng.random((512, 512)) < 0.4).astype(np.uint8)
    timing_kernel = _make_kernel("rect", 5)
    for operation_name, numpy_operation in numpy_operations.items():
        exact_equal = True
        max_abs_diff = 0
        cases_checked = 0
        for mask in masks:
            for shape in ("rect", "ellipse", "cross"):
                for size in (1, 3, 5, 7, 9):
                    kernel = _make_kernel(shape, size)
                    if operation_name == "erosion":
                        expected = cv2.erode(mask, kernel)
                    elif operation_name == "dilation":
                        expected = cv2.dilate(mask, kernel)
                    elif operation_name == "opening":
                        expected = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                    else:
                        expected = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                    actual = numpy_operation(mask, shape=shape, size=size)
                    equal = np.array_equal(actual, expected)
                    exact_equal = exact_equal and equal
                    difference = np.abs(
                        actual.astype(np.int16) - expected.astype(np.int16)
                    )
                    max_abs_diff = max(max_abs_diff, int(difference.max()))
                    cases_checked += 1

        numpy_times: List[float] = []
        opencv_times: List[float] = []
        for _ in range(3):
            start = time.perf_counter()
            numpy_operation(timing_mask, shape="rect", size=5)
            numpy_times.append((time.perf_counter() - start) * 1000.0)

            start = time.perf_counter()
            if operation_name == "erosion":
                cv2.erode(timing_mask, timing_kernel)
            elif operation_name == "dilation":
                cv2.dilate(timing_mask, timing_kernel)
            elif operation_name == "opening":
                cv2.morphologyEx(timing_mask, cv2.MORPH_OPEN, timing_kernel)
            else:
                cv2.morphologyEx(timing_mask, cv2.MORPH_CLOSE, timing_kernel)
            opencv_times.append((time.perf_counter() - start) * 1000.0)

        results[operation_name] = {
            "exact_equal": exact_equal,
            "max_abs_diff": max_abs_diff,
            "cases_checked": cases_checked,
            "timing_512": {
                "shape": "rect",
                "size": 5,
                "numpy_ms": float(np.median(numpy_times)),
                "opencv_ms": float(np.median(opencv_times)),
            },
        }
    return results


def opening_mask(
    mask: np.ndarray,
    shape: str = "rect",
    size: int = 3,
) -> np.ndarray:
    """Apply morphological opening and return a binary uint8 mask (0 or 1)."""
    return refine_mask(mask, op_order="open", shape=shape, size=size)


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions that are not connected to the image border."""
    padded = np.pad(mask, 1, mode="constant", constant_values=0)
    flood_image = (padded * 255).astype(np.uint8)
    flood_mask = np.zeros(
        (flood_image.shape[0] + 2, flood_image.shape[1] + 2), dtype=np.uint8
    )
    cv2.floodFill(flood_image, flood_mask, (0, 0), 127, flags=4)

    holes = (padded == 0) & (flood_image != 127)
    filled = padded.copy()
    filled[holes] = 1
    return filled[1:-1, 1:-1]


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove foreground components with fewer than ``min_area`` pixels."""
    if isinstance(min_area, (bool, np.bool_)) or not isinstance(
        min_area, (int, np.integer)
    ):
        raise ValueError(f"min_area must be a non-negative integer, got {min_area!r}")
    min_area = int(min_area)
    if min_area < 0:
        raise ValueError(f"min_area must be a non-negative integer, got {min_area!r}")
    if min_area <= 1:
        return mask.copy()

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep_label = np.zeros(count, dtype=np.uint8)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            keep_label[label] = 1
    return keep_label[labels]


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the largest 8-connected foreground component, breaking ties by label.

    An all-background or zero-sized 2-D mask is returned as an empty uint8 mask.
    """
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"mask must be a 2-D array, got shape {array.shape}")
    binary_mask = (array > 0).astype(np.uint8)
    if binary_mask.size == 0:
        return binary_mask

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if count <= 1:
        return np.zeros(binary_mask.shape, dtype=np.uint8)

    largest_label = max(
        range(1, count),
        key=lambda label: (int(stats[label, cv2.CC_STAT_AREA]), -label),
    )
    return (labels == largest_label).astype(np.uint8)


def refine_mask(
    mask: np.ndarray,
    op_order: str = "open_then_close",
    shape: str = "ellipse",
    size: int = 3,
    min_area: int = 0,
    fill_holes: bool = False,
    keep_largest: bool = False,
) -> np.ndarray:
    """Clean a binary mask with morphology, optional hole filling, and size filtering.

    ``op_order`` may be ``"open_then_close"``, ``"close_then_open"``,
    ``"open"``, ``"close"``, or ``"none"``. Hole filling, small-component
    removal, and optional largest-component selection run in that order.
    """
    binary_mask = _as_binary_mask(mask)
    kernel = _make_kernel(shape, size)
    if not isinstance(op_order, str):
        raise ValueError("op_order must be a supported morphology operation name")

    order = op_order.strip().lower().replace("-", "_").replace(" ", "_")
    order_aliases = {
        "opening_then_closing": "open_then_close",
        "closing_then_opening": "close_then_open",
        "opening": "open",
        "closing": "close",
        "identity": "none",
    }
    order = order_aliases.get(order, order)

    if order == "open_then_close":
        refined = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel)
    elif order == "close_then_open":
        refined = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel)
    elif order == "open":
        refined = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    elif order == "close":
        refined = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    elif order == "none":
        refined = binary_mask.copy()
    else:
        raise ValueError(
            "op_order must be 'open_then_close', 'close_then_open', 'open', "
            "'close', or 'none'"
        )

    refined = (refined > 0).astype(np.uint8)
    if not isinstance(fill_holes, (bool, np.bool_)):
        raise ValueError(f"fill_holes must be a boolean, got {fill_holes!r}")
    if not isinstance(keep_largest, (bool, np.bool_)):
        raise ValueError(f"keep_largest must be a boolean, got {keep_largest!r}")
    if fill_holes:
        refined = _fill_mask_holes(refined)
    refined = _remove_small_components(refined, min_area)
    if keep_largest:
        refined = keep_largest_component(refined)
    return refined.astype(np.uint8)


def measure_connected_components(mask: np.ndarray) -> Dict[str, object]:
    """Measure foreground components in a mask using 8-connectivity.

    The returned fields are intended for evaluation and failure analysis. Each
    item in ``components`` includes its area, bounding box, and centroid.
    Bounding boxes use OpenCV's ``(x, y, width, height)`` format.
    """
    binary_mask = _as_binary_mask(mask)
    count_with_background, _, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )

    components: List[Dict[str, object]] = []
    for label in range(1, count_with_background):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        components.append(
            {
                "label": label,
                "area_px": int(stats[label, cv2.CC_STAT_AREA]),
                "bbox": (x, y, width, height),
                "centroid": (float(centroids[label, 0]), float(centroids[label, 1])),
            }
        )

    component_count = len(components)
    total_area = int(np.count_nonzero(binary_mask))
    largest_area = max((item["area_px"] for item in components), default=0)
    overall_bbox: Optional[Tuple[int, int, int, int]] = None
    if components:
        left = min(item["bbox"][0] for item in components)
        top = min(item["bbox"][1] for item in components)
        right = max(item["bbox"][0] + item["bbox"][2] for item in components)
        bottom = max(item["bbox"][1] + item["bbox"][3] for item in components)
        overall_bbox = (left, top, right - left, bottom - top)

    return {
        "count": component_count,
        "total_area_px": total_area,
        "mean_area_px": total_area / component_count if component_count else 0.0,
        "largest_area_px": int(largest_area),
        "bbox": overall_bbox,
        "components": components,
    }


def mask_error_counts(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    """Return confusion counts and overlap metrics for two binary masks.

    For zero denominators, precision is 1 when no pixels are predicted,
    recall is 1 when the ground truth is empty, and IoU/Dice are 1 when both
    masks are empty. These conventions treat an empty prediction against an
    empty ground truth as a perfect match.
    """
    prediction = _as_binary_mask(pred)
    ground_truth = _as_binary_mask(gt)
    if prediction.shape != ground_truth.shape:
        raise ValueError("Masks must have the same shape")

    predicted = prediction > 0
    actual = ground_truth > 0
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    union = tp + fp + fn
    dice_denominator = 2 * tp + fp + fn
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "iou": float(calculate_iou(prediction, ground_truth)) if union else 1.0,
        "dice": 2.0 * tp / dice_denominator if dice_denominator else 1.0,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
    }


def classify_mask_failure(
    pred: np.ndarray,
    gt: np.ndarray,
    fragment_threshold: int = 5,
) -> Dict[str, object]:
    """Classify mask errors with FN/FP heuristics and report fragmentation.

    These categories are heuristics, not ground-truth diagnoses. If false
    positives and false negatives tie, the FN-dominant category is used as a
    deterministic tie-breaker. ``fragmented`` means more than
    ``fragment_threshold`` 8-connected predicted components.
    """
    if isinstance(fragment_threshold, (bool, np.bool_)) or not isinstance(
        fragment_threshold, (int, np.integer)
    ):
        raise ValueError("fragment_threshold must be a non-negative integer")
    if fragment_threshold < 0:
        raise ValueError("fragment_threshold must be a non-negative integer")

    counts = mask_error_counts(pred, gt)
    if counts["tp"] + counts["fp"] == 0:
        failure_type = "empty_prediction"
    elif counts["tp"] == 0 and counts["fn"] > 0:
        failure_type = "no_overlap"
    elif counts["fn"] >= counts["fp"]:
        failure_type = "under_segmentation_fn_dominant"
    else:
        failure_type = "over_segmentation_fp_dominant"

    component_stats = measure_connected_components(pred)
    return {
        "type": failure_type,
        "fragmented": component_stats["count"] > int(fragment_threshold),
    }


def summarize_failures(
    predictions: List[np.ndarray],
    ground_truths: List[np.ndarray],
    top_k: int = 10,
) -> Dict[str, object]:
    """Return the lowest-IoU masks and counts for each failure heuristic."""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal lengths")
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(
        top_k, (int, np.integer)
    ) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")

    failure_types = (
        "empty_prediction",
        "no_overlap",
        "under_segmentation_fn_dominant",
        "over_segmentation_fp_dominant",
    )
    counts_by_type = {failure_type: 0 for failure_type in failure_types}
    image_results: List[Dict[str, object]] = []
    for index, (prediction, ground_truth) in enumerate(zip(predictions, ground_truths)):
        metrics = mask_error_counts(prediction, ground_truth)
        classification = classify_mask_failure(prediction, ground_truth)
        failure_type = str(classification["type"])
        counts_by_type[failure_type] += 1
        image_results.append(
            {
                "index": index,
                "iou": metrics["iou"],
                "type": failure_type,
                "fragmented": classification["fragmented"],
            }
        )

    worst = sorted(image_results, key=lambda item: (item["iou"], item["index"]))[
        : int(top_k)
    ]
    return {"worst_images": worst, "counts_by_type": counts_by_type}


def _prepare_mask_pairs(
    predictions: List[np.ndarray],
    ground_truths: List[np.ndarray],
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Validate and normalize paired prediction and ground-truth masks."""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal lengths")

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for prediction, ground_truth in zip(predictions, ground_truths):
        prediction_mask = _as_binary_mask(prediction)
        ground_truth_mask = _as_binary_mask(ground_truth)
        if prediction_mask.shape != ground_truth_mask.shape:
            raise ValueError("Each prediction and ground-truth pair must have equal shape")
        pairs.append((prediction_mask, ground_truth_mask))
    return pairs


def _study_metrics(
    predictions: List[np.ndarray],
    ground_truths: List[np.ndarray],
    elapsed_seconds: float,
    configuration: Dict[str, object],
) -> Dict[str, object]:
    """Build a structuring-element study row from already paired masks."""
    per_image = [
        mask_error_counts(prediction, ground_truth)
        for prediction, ground_truth in zip(predictions, ground_truths)
    ]
    count = len(per_image)

    def mean_std(key: str) -> Tuple[float, float]:
        values = [item[key] for item in per_image]
        if not values:
            return 0.0, 0.0
        return float(np.mean(values)), float(np.std(values))

    iou_mean, iou_std = mean_std("iou")
    dice_mean, dice_std = mean_std("dice")
    mean_fp, _ = mean_std("fp")
    mean_fn, _ = mean_std("fn")
    return {
        **configuration,
        "iou_mean": iou_mean,
        "iou_std": iou_std,
        "dice_mean": dice_mean,
        "dice_std": dice_std,
        "mean_fp_pixels": mean_fp,
        "mean_fn_pixels": mean_fn,
        "delta_iou_vs_none": 0.0,
        "avg_time_ms": elapsed_seconds * 1000.0 / count if count else 0.0,
        "num_images": count,
    }


def run_structuring_element_study(
    predictions: List[np.ndarray],
    ground_truths: List[np.ndarray],
    shapes: Tuple[str, ...] = ("rect", "ellipse", "cross"),
    sizes: Tuple[int, ...] = (3, 5, 7, 9),
    op_orders: Tuple[str, ...] = (
        "open",
        "close",
        "open_then_close",
        "close_then_open",
    ),
    min_areas: Tuple[int, ...] = (0,),
    fill_holes_options: Tuple[bool, ...] = (False,),
    keep_largest_options: Tuple[bool, ...] = (False,),
) -> List[Dict[str, object]]:
    """Evaluate a morphology grid with a no-refinement baseline.

    Choose the best configuration on a VALIDATION split, then report that
    single configuration on the TEST split. Never choose on test. Invalid
    individual grid entries are skipped so they do not abort the remaining
    candidates.
    """
    pairs = _prepare_mask_pairs(predictions, ground_truths)
    raw_predictions = [prediction for prediction, _ in pairs]
    paired_ground_truths = [ground_truth for _, ground_truth in pairs]
    baseline = _study_metrics(
        raw_predictions,
        paired_ground_truths,
        0.0,
        {
            "shape": "none",
            "size": 0,
            "op_order": "none",
            "min_area": 0,
            "fill_holes": False,
            "keep_largest": False,
        },
    )
    baseline_iou = baseline["iou_mean"]
    rows = [baseline]

    for shape, size, op_order, min_area, fill_holes, keep_largest in product(
        shapes,
        sizes,
        op_orders,
        min_areas,
        fill_holes_options,
        keep_largest_options,
    ):
        refined_predictions: List[np.ndarray] = []
        elapsed_seconds = 0.0
        try:
            for prediction in raw_predictions:
                start = time.perf_counter()
                refined = refine_mask(
                    prediction,
                    op_order=op_order,
                    shape=shape,
                    size=size,
                    min_area=min_area,
                    fill_holes=fill_holes,
                    keep_largest=keep_largest,
                )
                elapsed_seconds += time.perf_counter() - start
                refined_predictions.append(refined)
        except (TypeError, ValueError, cv2.error):
            continue

        configuration = {
            "shape": shape,
            "size": size,
            "op_order": op_order,
            "min_area": min_area,
            "fill_holes": fill_holes,
            "keep_largest": keep_largest,
        }
        row = _study_metrics(
            refined_predictions,
            paired_ground_truths,
            elapsed_seconds,
            configuration,
        )
        row["delta_iou_vs_none"] = float(row["iou_mean"] - baseline_iou)
        rows.append(row)

    rows.sort(key=lambda row: row["iou_mean"], reverse=True)
    return rows


def run_hand_worked_example() -> Dict[str, object]:
    """Assert hand-worked examples and return their arrays and summaries.

    A 3x3 block in a 5x5 patch has these NumPy results with 3x3 kernels::

        input:       erosion:     rect dilation:  cross dilation:
        00000        00000        11111           01110
        01110        00000        11111           11111
        01110        00100        11111           11111
        01110        00000        11111           11111
        00000        00000        11111           01110

    A 2x2 block at the upper-left corner keeps only its corner pixel after
    erosion because OpenCV's default erosion border acts as foreground::

        input:       eroded:
        1100         1000
        1100         0000
        0000         0000
        0000         0000

    Opening removes a one-pixel speck beside a 3x3 block, and closing fills
    the one-pixel centre gap in a 5x5 block. Hole filling leaves a border-
    connected notch unchanged. The two component sizes are 2 and 6 pixels;
    the measurement mask contains 2x2 and 3x2 blocks. Error prediction
    ``[[1, 1, 0], [0, 1, 1]]`` against ground truth
    ``[[1, 0, 0], [1, 1, 0]]`` gives tp=2, fp=2, fn=1, tn=1, IoU=0.4,
    and Dice=4/7.
    """
    opening_input = np.zeros((7, 9), dtype=np.uint8)
    opening_input[2:5, 2:5] = 1
    opening_input[0, 8] = 1
    opened = opening_mask(opening_input, shape="rect", size=3)
    assert opened[2:5, 2:5].all()
    assert opened[0, 8] == 0
    assert int(opened.sum()) == 9

    closing_input = np.zeros((7, 7), dtype=np.uint8)
    closing_input[1:6, 1:6] = 1
    closing_input[3, 3] = 0
    closed = refine_mask(closing_input, op_order="close", shape="rect", size=3)
    assert closed[3, 3] == 1

    hole_input = np.zeros((7, 7), dtype=np.uint8)
    hole_input[1:6, 1:6] = 1
    hole_input[4, 4] = 0
    hole_input[0:4, 2] = 0
    filled = refine_mask(hole_input, op_order="none", fill_holes=True)
    assert filled[4, 4] == 1
    assert filled[2, 2] == 0

    area_input = np.zeros((8, 12), dtype=np.uint8)
    area_input[1, 1:3] = 1
    area_input[4:6, 7:10] = 1
    area_filtered = refine_mask(area_input, op_order="none", min_area=3)
    assert area_filtered[1, 1:3].sum() == 0
    assert area_filtered[4:6, 7:10].sum() == 6

    component_input = np.zeros((10, 12), dtype=np.uint8)
    component_input[1:3, 1:3] = 1
    component_input[5:8, 7:10] = 1
    largest = keep_largest_component(component_input)
    assert largest.sum() == 9
    assert np.array_equal(largest[5:8, 7:10], np.ones((3, 3), dtype=np.uint8))
    assert largest[1:3, 1:3].sum() == 0
    refined_largest = refine_mask(
        component_input, op_order="none", keep_largest=True
    )
    assert np.array_equal(refined_largest, largest)

    tied_components = np.zeros((5, 8), dtype=np.uint8)
    tied_components[1:3, 1:3] = 1
    tied_components[1:3, 5:7] = 1
    tied_largest = keep_largest_component(tied_components)
    assert tied_largest[1:3, 1:3].sum() == 4
    assert tied_largest[1:3, 5:7].sum() == 0

    measured_input = np.zeros((8, 9), dtype=np.uint8)
    measured_input[1:3, 1:3] = 1
    measured_input[4:7, 5:7] = 1
    measured = measure_connected_components(measured_input)
    assert measured["count"] == 2
    assert measured["total_area_px"] == 10
    assert measured["mean_area_px"] == 5.0
    assert measured["largest_area_px"] == 6
    assert measured["bbox"] == (1, 1, 6, 6)
    assert measured["components"][0]["area_px"] == 4
    assert measured["components"][0]["bbox"] == (1, 1, 2, 2)
    assert measured["components"][0]["centroid"] == (1.5, 1.5)
    assert measured["components"][1]["area_px"] == 6
    assert measured["components"][1]["bbox"] == (5, 4, 2, 3)
    assert measured["components"][1]["centroid"] == (5.5, 5.0)

    error_prediction = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    error_ground_truth = np.array([[1, 0, 0], [1, 1, 0]], dtype=np.uint8)
    errors = mask_error_counts(error_prediction, error_ground_truth)
    assert errors["tp"] == 2.0
    assert errors["fp"] == 2.0
    assert errors["fn"] == 1.0
    assert errors["tn"] == 1.0
    assert errors["iou"] == 0.4
    assert np.isclose(errors["dice"], 4.0 / 7.0)
    assert errors["precision"] == 0.5
    assert np.isclose(errors["recall"], 2.0 / 3.0)

    empty = np.zeros((2, 2), dtype=np.uint8)
    assert mask_error_counts(empty, empty)["iou"] == 1.0
    assert keep_largest_component(np.zeros((0, 0), dtype=np.uint8)).size == 0
    center_block = np.zeros((5, 5), dtype=np.uint8)
    center_block[1:4, 1:4] = 1
    erosion_expected = np.zeros((5, 5), dtype=np.uint8)
    erosion_expected[2, 2] = 1
    rect_dilation_expected = np.ones((5, 5), dtype=np.uint8)
    cross_dilation_expected = np.array(
        [
            [0, 1, 1, 1, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [0, 1, 1, 1, 0],
        ],
        dtype=np.uint8,
    )
    eroded_center = erosion_numpy(center_block, "rect", 3)
    dilated_rect = dilation_numpy(center_block, "rect", 3)
    dilated_cross = dilation_numpy(center_block, "cross", 3)
    assert np.array_equal(eroded_center, erosion_expected)
    assert np.array_equal(dilated_rect, rect_dilation_expected)
    assert np.array_equal(dilated_cross, cross_dilation_expected)

    corner_block = np.zeros((4, 4), dtype=np.uint8)
    corner_block[:2, :2] = 1
    corner_eroded_expected = np.zeros((4, 4), dtype=np.uint8)
    corner_eroded_expected[0, 0] = 1
    corner_eroded = erosion_numpy(corner_block, "rect", 3)
    assert np.array_equal(corner_eroded, corner_eroded_expected)
    assert np.array_equal(
        corner_eroded,
        cv2.erode(corner_block, _make_kernel("rect", 3)),
    )

    opening_patch = np.zeros((5, 5), dtype=np.uint8)
    opening_patch[1:4, 1:4] = 1
    opening_patch[0, 4] = 1
    opening_patch_result = opening_numpy(opening_patch, "rect", 3)
    opening_patch_expected = np.zeros((5, 5), dtype=np.uint8)
    opening_patch_expected[1:4, 1:4] = 1
    assert np.array_equal(opening_patch_result, opening_patch_expected)

    closing_patch = np.ones((5, 5), dtype=np.uint8)
    closing_patch[2, 2] = 0
    closing_patch_result = closing_numpy(closing_patch, "rect", 3)
    assert np.array_equal(closing_patch_result, np.ones((5, 5), dtype=np.uint8))
    return {
        "opening_speck_removed_block_kept": True,
        "closing_gap_filled": True,
        "hole_fill_and_border_notch": True,
        "min_area_filter": True,
        "largest_component": True,
        "component_measurements": measured,
        "error_counts": errors,
        "numpy_center_block_input": center_block,
        "numpy_erosion_rect": eroded_center,
        "numpy_dilation_rect": dilated_rect,
        "numpy_dilation_cross": dilated_cross,
        "numpy_corner_block_input": corner_block,
        "numpy_corner_erosion": corner_eroded,
        "numpy_opening_input": opening_patch,
        "numpy_opening_output": opening_patch_result,
        "numpy_closing_input": closing_patch,
        "numpy_closing_output": closing_patch_result,
    }


def verify_scipy_parity() -> Dict[str, object]:
    """Compare opening, closing, and hole filling to SciPy on seeded masks.

    SciPy is imported lazily. Morphological border conventions can differ
    between SciPy and OpenCV, so opening/closing are compared only inside a
    two-pixel border margin; hole filling uses explicit zero padding and is
    compared over the complete image.
    """
    try:
        from scipy import ndimage
    except ImportError:
        return {"skipped": True}

    rng = np.random.default_rng(42)
    kernel = _make_kernel("cross", 3)
    structure = kernel.astype(bool)
    operations_checked = 0
    margin = 2
    for _ in range(8):
        mask = (rng.random((48, 48)) > 0.65).astype(np.uint8)
        cv_opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) > 0
        scipy_opened = ndimage.binary_opening(mask > 0, structure=structure)
        np.testing.assert_array_equal(
            cv_opened[margin:-margin, margin:-margin],
            scipy_opened[margin:-margin, margin:-margin],
        )

        cv_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) > 0
        scipy_closed = ndimage.binary_closing(mask > 0, structure=structure)
        np.testing.assert_array_equal(
            cv_closed[margin:-margin, margin:-margin],
            scipy_closed[margin:-margin, margin:-margin],
        )

        cv_filled = _fill_mask_holes(mask) > 0
        scipy_filled = ndimage.binary_fill_holes(mask > 0)
        np.testing.assert_array_equal(cv_filled, scipy_filled)
        operations_checked += 3

    return {
        "skipped": False,
        "seed": 42,
        "masks_checked": 8,
        "operations_checked": operations_checked,
        "morphology_border_margin_px": margin,
    }


def _make_synthetic_masks() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Create seeded synthetic predictions and ground truths for the demo."""
    rng = np.random.default_rng(281)
    predictions: List[np.ndarray] = []
    ground_truths: List[np.ndarray] = []
    for index in range(5):
        ground_truth = np.zeros((48, 48), dtype=np.uint8)
        center = (23 + index % 2, 24)
        axes = (10 + index % 3, 8 + (index + 1) % 3)
        cv2.ellipse(ground_truth, center, axes, 0, 0, 360, 1, thickness=-1)

        prediction = ground_truth.copy()
        false_negative = (rng.random(ground_truth.shape) < 0.035) & (ground_truth > 0)
        false_positive = (rng.random(ground_truth.shape) < 0.012) & (ground_truth == 0)
        prediction[false_negative] = 0
        prediction[false_positive] = 1
        if index == 4:
            prediction[:] = 0
        predictions.append(prediction)
        ground_truths.append(ground_truth)
    return predictions, ground_truths


def _print_study_table(rows: List[Dict[str, object]]) -> None:
    """Print study configurations and their validation metrics."""
    print(
        "  shape    size operation          min_area fill keep | "
        "IoU mean +/- std | Dice mean +/- std | delta IoU | ms"
    )
    for row in rows:
        print(
            f"  {str(row['shape']):<8} {row['size']:>4} "
            f"{str(row['op_order']):<18} {row['min_area']:>8} "
            f"{str(row['fill_holes']):>4} {str(row['keep_largest']):>4} | "
            f"{row['iou_mean']:.4f} +/- {row['iou_std']:.4f} | "
            f"{row['dice_mean']:.4f} +/- {row['dice_std']:.4f} | "
            f"{row['delta_iou_vs_none']:+.4f} | {row['avg_time_ms']:.2f}"
        )


def main() -> None:
    """Run hand-worked checks, parity checks, and synthetic/available-data demos."""
    print("=" * 68)
    print("Running Morphology Module Verification")
    print("=" * 68)

    hand = run_hand_worked_example()
    print("\n[Hand-Worked Examples]")
    print(f"  Opening / closing / hole filling: {hand['opening_speck_removed_block_kept']}")
    print(f"  Component measurements: {hand['component_measurements']}")
    print(f"  Error counts: {hand['error_counts']}")
    hand_arrays = (
        ("numpy_center_block_input", "5x5 center-block input"),
        ("numpy_erosion_rect", "3x3 rectangular erosion"),
        ("numpy_dilation_rect", "3x3 rectangular dilation"),
        ("numpy_dilation_cross", "3x3 cross dilation"),
        ("numpy_corner_block_input", "corner-block input"),
        ("numpy_corner_erosion", "corner-block erosion"),
        ("numpy_opening_input", "opening input with speck"),
        ("numpy_opening_output", "opening output"),
        ("numpy_closing_input", "closing input with gap"),
        ("numpy_closing_output", "closing output"),
    )
    for key, label in hand_arrays:
        print(f"  {label}:\n{hand[key]}")

    parity = verify_scipy_parity()
    print("\n[SciPy Parity]")
    print(f"  {parity}")

    numpy_parity = verify_numpy_implementations()
    print("\n[NumPy vs OpenCV Parity]")
    for operation, result in numpy_parity.items():
        print(f"  {operation}: {result}")

    synthetic_predictions, synthetic_ground_truths = _make_synthetic_masks()
    synthetic_rows = run_structuring_element_study(
        synthetic_predictions,
        synthetic_ground_truths,
        shapes=("rect", "ellipse"),
        sizes=(3, 5),
        op_orders=("open", "close"),
        min_areas=(0, 5),
        fill_holes_options=(False,),
        keep_largest_options=(False, True),
    )
    print("\n[Seeded Synthetic Structuring-Element Study]")
    _print_study_table(synthetic_rows[:5])
    print(
        "  Failure summary: "
        f"{summarize_failures(synthetic_predictions, synthetic_ground_truths)}"
    )

    if __package__:
        from .data import get_image_mask_pairs, load_ground_truth, load_image
    else:
        from src.data import get_image_mask_pairs, load_ground_truth, load_image

    try:
        image_pairs = get_image_mask_pairs()
    except (OSError, ValueError) as error:
        image_pairs = []
        print(f"\nReal-data demo skipped: could not read image-mask pairs ({error}).")

    if not image_pairs:
        print(
            "\nReal-data demo skipped: no resized image-mask pairs found; "
            "prepare the dataset first."
        )
    else:
        real_predictions: List[np.ndarray] = []
        real_ground_truths: List[np.ndarray] = []
        for image_path, mask_path in image_pairs[:20]:
            image = load_image(image_path)
            ground_truth = load_ground_truth(mask_path)
            grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            _, prediction = cv2.threshold(
                grayscale, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU
            )
            prediction = (prediction > 0).astype(np.uint8)
            if prediction.shape != ground_truth.shape:
                raise ValueError("Loaded image and ground-truth mask sizes differ")
            real_predictions.append(prediction)
            real_ground_truths.append(ground_truth)

        if len(real_predictions) >= 2:
            rng = np.random.default_rng(42)
            order = rng.permutation(len(real_predictions))
            validation_count = len(real_predictions) // 2
            validation_indices = order[:validation_count]
            test_indices = order[validation_count:]
            validation_predictions = [real_predictions[i] for i in validation_indices]
            validation_ground_truths = [real_ground_truths[i] for i in validation_indices]
            test_predictions = [real_predictions[i] for i in test_indices]
            test_ground_truths = [real_ground_truths[i] for i in test_indices]

            validation_rows = run_structuring_element_study(
                validation_predictions,
                validation_ground_truths,
                shapes=("rect", "ellipse"),
                sizes=(3, 5),
                op_orders=("open", "open_then_close"),
                min_areas=(0,),
                fill_holes_options=(False,),
                keep_largest_options=(False, True),
            )
            print(
                f"\n[Real-Data Validation Study "
                f"({len(validation_predictions)} images)]"
            )
            _print_study_table(validation_rows)

            best = validation_rows[0]
            selected_predictions: List[np.ndarray] = []
            for prediction in test_predictions:
                if best["shape"] == "none":
                    selected = prediction.copy()
                else:
                    selected = refine_mask(
                        prediction,
                        op_order=best["op_order"],
                        shape=best["shape"],
                        size=best["size"],
                        min_area=best["min_area"],
                        fill_holes=best["fill_holes"],
                        keep_largest=best["keep_largest"],
                    )
                selected_predictions.append(selected)

            test_baseline = _study_metrics(
                test_predictions,
                test_ground_truths,
                0.0,
                {
                    "shape": "none",
                    "size": 0,
                    "op_order": "none",
                    "min_area": 0,
                    "fill_holes": False,
                    "keep_largest": False,
                },
            )
            test_row = _study_metrics(
                selected_predictions,
                test_ground_truths,
                0.0,
                {key: best[key] for key in (
                    "shape", "size", "op_order", "min_area", "fill_holes", "keep_largest"
                )},
            )
            test_row["delta_iou_vs_none"] = float(
                test_row["iou_mean"] - test_baseline["iou_mean"]
            )
            print(f"\n[Held-Out Test Result ({len(test_predictions)} images)]")
            _print_study_table([test_row])
            print(
                "  Validation-selected configuration: "
                f"shape={best['shape']}, size={best['size']}, "
                f"op_order={best['op_order']}"
            )
            print(
                "  Failure summary: "
                f"{summarize_failures(selected_predictions, test_ground_truths)}"
            )
        else:
            print(
                "\nReal-data demo skipped: at least two image-mask pairs are "
                "needed for validation/test separation."
            )

    print("\nMorphology Module Verification Completed!")


if __name__ == "__main__":
    main()
