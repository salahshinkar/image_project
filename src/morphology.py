# ==========================================
# morphology.py
# Morphological Refinement & Measurement Module:
# Erosion, Dilation, Opening, Closing,
# Hole Filling, Small-Object Removal, Boundary
# Extraction, Connected-Component Measurement,
# NumPy Implementations, and SE Studies
# ==========================================

import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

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


def _otsu_mask(image: np.ndarray) -> np.ndarray:
    """Compute binary Otsu mask (0/1), preferring src.segmentation if available."""
    try:
        from src.segmentation import otsu_threshold

        return otsu_threshold(image)[1]
    except ImportError:
        gray = (
            cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            if image.ndim == 3
            else image
        )
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return (binary > 0).astype(np.uint8)


# ==========================================
# Cell 1: Helpers & Structuring Elements
# ==========================================

def _to_binary_01(mask: np.ndarray) -> np.ndarray:
    """Convert any 2D mask array into binary uint8 with values in {0, 1}."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {mask.shape}")
    return (mask > 0).astype(np.uint8)


def _validate_se_size(size: int) -> int:
    """Validate that structuring element size is an odd integer >= 3."""
    if size < 3 or size % 2 == 0:
        raise ValueError(f"Structuring element size must be odd >= 3, got {size}")
    return size


def create_structuring_element(
    shape: str = "ellipse",
    size: int = 5,
) -> np.ndarray:
    """
    Create a binary structuring element ('rect', 'ellipse', or 'cross')
    of size x size with uint8 values in {0, 1}.
    """
    k = _validate_se_size(size)
    shape_map = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    if shape not in shape_map:
        raise ValueError("shape must be 'rect', 'ellipse', or 'cross'")
    se = cv2.getStructuringElement(shape_map[shape], (k, k))
    return (se > 0).astype(np.uint8)


def _pad_binary(
    mask: np.ndarray,
    pad: int,
    border_mode: str = "zero",
) -> np.ndarray:
    """
    Pad a 2D binary mask with explicit border handling:
    - 'zero': zero padding (matches cv2.BORDER_CONSTANT with borderValue=0)
    - 'replicate': edge replication (matches cv2.BORDER_REPLICATE)
    """
    if border_mode == "zero":
        return np.pad(mask, pad_width=pad, mode="constant", constant_values=0)
    if border_mode == "replicate":
        return np.pad(mask, pad_width=pad, mode="edge")
    raise ValueError("border_mode must be 'zero' or 'replicate'")


# ==========================================
# Cell 2: NumPy Implementations (From Scratch)
# ==========================================

def erode_numpy(
    binary_mask: np.ndarray,
    kernel: np.ndarray,
    border_mode: str = "zero",
) -> np.ndarray:
    """
    Pure NumPy binary erosion: A (-) B.
    Pixel is 1 iff all foreground positions of structuring element B are 1.
    """
    mask = _to_binary_01(binary_mask)
    se = (kernel > 0)
    kh, kw = se.shape
    if kh != kw or kh % 2 == 0:
        raise ValueError(f"Expected odd square kernel, got shape {se.shape}")

    pad = kh // 2
    padded = _pad_binary(mask, pad=pad, border_mode=border_mode)
    windows = sliding_window_view(padded, (kh, kw))
    active = windows[..., se]
    return np.all(active == 1, axis=-1).astype(np.uint8)


def dilate_numpy(
    binary_mask: np.ndarray,
    kernel: np.ndarray,
    border_mode: str = "zero",
) -> np.ndarray:
    """
    Pure NumPy binary dilation: A (+) B.
    Pixel is 1 iff at least one foreground position of structuring element B is 1.
    """
    mask = _to_binary_01(binary_mask)
    se = (kernel > 0)
    kh, kw = se.shape
    if kh != kw or kh % 2 == 0:
        raise ValueError(f"Expected odd square kernel, got shape {se.shape}")

    pad = kh // 2
    padded = _pad_binary(mask, pad=pad, border_mode=border_mode)
    windows = sliding_window_view(padded, (kh, kw))
    active = windows[..., se]
    return np.any(active == 1, axis=-1).astype(np.uint8)


def opening_numpy(
    binary_mask: np.ndarray,
    kernel: np.ndarray,
    border_mode: str = "zero",
) -> np.ndarray:
    """Pure NumPy morphological opening: dilate(erode(A, B), B)."""
    eroded = erode_numpy(binary_mask, kernel, border_mode=border_mode)
    return dilate_numpy(eroded, kernel, border_mode=border_mode)


def closing_numpy(
    binary_mask: np.ndarray,
    kernel: np.ndarray,
    border_mode: str = "zero",
) -> np.ndarray:
    """Pure NumPy morphological closing: erode(dilate(A, B), B)."""
    dilated = dilate_numpy(binary_mask, kernel, border_mode=border_mode)
    return erode_numpy(dilated, kernel, border_mode=border_mode)


def fill_holes_numpy(binary_mask: np.ndarray) -> np.ndarray:
    """
    Pure NumPy morphological hole filling via iterative reconstruction of
    background pixels reachable from image borders (4-connectivity).
    """
    mask = _to_binary_01(binary_mask)
    complement = (1 - mask).astype(bool)
    h, w = mask.shape

    marker = np.zeros((h, w), dtype=bool)
    marker[0, :] = complement[0, :]
    marker[-1, :] = complement[-1, :]
    marker[:, 0] = complement[:, 0]
    marker[:, -1] = complement[:, -1]

    cross_3x3 = np.array(
        [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8
    )

    while True:
        expanded = dilate_numpy(
            marker.astype(np.uint8), cross_3x3, border_mode="zero"
        ).astype(bool)
        next_marker = expanded & complement
        if np.array_equal(next_marker, marker):
            break
        marker = next_marker

    return np.where(~marker, 1, 0).astype(np.uint8)


# ==========================================
# Cell 3: OpenCV Morphological Operations
# ==========================================

def erode_mask(
    binary_mask: np.ndarray,
    shape: str = "ellipse",
    size: int = 5,
) -> np.ndarray:
    """OpenCV binary erosion with explicit BORDER_CONSTANT (value=0)."""
    mask = _to_binary_01(binary_mask)
    se = create_structuring_element(shape=shape, size=size)
    out = cv2.erode(
        mask, se, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    return (out > 0).astype(np.uint8)


def dilate_mask(
    binary_mask: np.ndarray,
    shape: str = "ellipse",
    size: int = 5,
) -> np.ndarray:
    """OpenCV binary dilation with explicit BORDER_CONSTANT (value=0)."""
    mask = _to_binary_01(binary_mask)
    se = create_structuring_element(shape=shape, size=size)
    out = cv2.dilate(
        mask, se, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    return (out > 0).astype(np.uint8)


def opening_mask(
    binary_mask: np.ndarray,
    shape: str = "ellipse",
    size: int = 5,
) -> np.ndarray:
    """Morphological opening (removes small foreground noise / isolated specks)."""
    eroded = erode_mask(binary_mask, shape=shape, size=size)
    return dilate_mask(eroded, shape=shape, size=size)


def closing_mask(
    binary_mask: np.ndarray,
    shape: str = "ellipse",
    size: int = 5,
) -> np.ndarray:
    """Morphological closing (fills small gaps and connects nearby parts)."""
    dilated = dilate_mask(binary_mask, shape=shape, size=size)
    return erode_mask(dilated, shape=shape, size=size)


def fill_holes_mask(binary_mask: np.ndarray) -> np.ndarray:
    """
    Fast OpenCV hole filling using floodFill from padded border background.
    Pads by 1 pixel so foreground touching the image edge does not block fill.
    """
    mask = _to_binary_01(binary_mask)
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1 : h + 1, 1 : w + 1] = mask * 255

    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)

    interior_holes = cv2.bitwise_not(flood)[1 : h + 1, 1 : w + 1]
    filled = (mask * 255) | interior_holes
    return (filled > 0).astype(np.uint8)


def remove_small_objects(
    binary_mask: np.ndarray,
    min_area: int = 150,
) -> np.ndarray:
    """Remove connected foreground components whose area is < min_area pixels."""
    mask = _to_binary_01(binary_mask)
    if min_area <= 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    cleaned = np.zeros_like(mask)
    for label_id in range(1, num_labels):
        if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == label_id] = 1
    return cleaned


def connect_broken_objects(
    binary_mask: np.ndarray,
    shape: str = "ellipse",
    size: int = 7,
) -> np.ndarray:
    """Bridge narrow breaks in fragmented objects using morphological closing."""
    return closing_mask(binary_mask, shape=shape, size=size)


def extract_boundary(
    binary_mask: np.ndarray,
    shape: str = "rect",
    size: int = 3,
) -> np.ndarray:
    """
    Extract object boundaries via morphological internal gradient: A - (A (-) B).
    """
    mask = _to_binary_01(binary_mask)
    eroded = erode_mask(mask, shape=shape, size=size)
    return (mask - eroded).astype(np.uint8)


def refine_mask(
    binary_mask: np.ndarray,
    op_order: str = "open_then_close",
    shape: str = "ellipse",
    size: int = 5,
    min_area: int = 150,
    fill_holes: bool = True,
) -> np.ndarray:
    """
    Apply a configurable morphological refinement pipeline to a binary mask:
    - op_order: 'none', 'open_only', 'close_only',
                'open_then_close', or 'close_then_open'
    - Optional hole filling and small-object removal.
    """
    mask = _to_binary_01(binary_mask)

    if op_order == "open_only":
        mask = opening_mask(mask, shape=shape, size=size)
    elif op_order == "close_only":
        mask = closing_mask(mask, shape=shape, size=size)
    elif op_order == "open_then_close":
        mask = opening_mask(mask, shape=shape, size=size)
        mask = closing_mask(mask, shape=shape, size=size)
    elif op_order == "close_then_open":
        mask = closing_mask(mask, shape=shape, size=size)
        mask = opening_mask(mask, shape=shape, size=size)
    elif op_order != "none":
        raise ValueError(
            "op_order must be 'none', 'open_only', 'close_only', "
            "'open_then_close', or 'close_then_open'"
        )

    if fill_holes:
        mask = fill_holes_mask(mask)
    if min_area > 0:
        mask = remove_small_objects(mask, min_area=min_area)
    return mask


# ==========================================
# Cell 4: Connected-Object Measurement
# ==========================================

def measure_connected_components(
    binary_mask: np.ndarray,
    min_area: int = 0,
) -> Dict[str, object]:
    """
    Label connected objects (8-connectivity) and measure count, area,
    bounding boxes, centroids, and a final polyp detection decision.
    """
    mask = _to_binary_01(binary_mask)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    objects: List[Dict[str, object]] = []
    total_area = 0
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[label_id, 0]), float(centroids[label_id, 1])

        objects.append(
            {
                "label": len(objects) + 1,
                "area": area,
                "bbox": (x, y, w, h),
                "centroid": (cx, cy),
            }
        )
        total_area += area

    image_area = int(mask.size)
    area_ratio = float(total_area / max(image_area, 1))
    decision = "polyp_detected" if len(objects) > 0 else "no_polyp"

    return {
        "count": len(objects),
        "total_area_px": total_area,
        "area_ratio": area_ratio,
        "decision": decision,
        "objects": objects,
    }


# ==========================================
# Cell 5: NumPy vs OpenCV Verification
# ==========================================

def verify_numpy_implementations(
    binary_mask: np.ndarray,
    shape: str = "ellipse",
    size: int = 5,
) -> Dict[str, Dict[str, object]]:
    """
    Verify pure NumPy erosion, dilation, opening, closing, and hole filling
    against OpenCV equivalents using np.array_equal and max_abs_diff.
    Border handling is identical: zero padding (BORDER_CONSTANT, value=0).
    """
    mask = _to_binary_01(binary_mask)
    se = create_structuring_element(shape=shape, size=size)

    ops = {
        "erosion": (
            erode_numpy(mask, se, border_mode="zero"),
            erode_mask(mask, shape=shape, size=size),
        ),
        "dilation": (
            dilate_numpy(mask, se, border_mode="zero"),
            dilate_mask(mask, shape=shape, size=size),
        ),
        "opening": (
            opening_numpy(mask, se, border_mode="zero"),
            opening_mask(mask, shape=shape, size=size),
        ),
        "closing": (
            closing_numpy(mask, se, border_mode="zero"),
            closing_mask(mask, shape=shape, size=size),
        ),
        "hole_filling": (
            fill_holes_numpy(mask),
            fill_holes_mask(mask),
        ),
    }

    report: Dict[str, Dict[str, object]] = {}
    for name, (np_out, cv_out) in ops.items():
        diff = int(np.max(np.abs(np_out.astype(np.int32) - cv_out.astype(np.int32))))
        report[name] = {
            "exact_equal": bool(np.array_equal(np_out, cv_out)),
            "max_abs_diff": float(diff),
        }
    return report


def run_hand_worked_example() -> Dict[str, object]:
    """
    Verify NumPy erosion, opening, and hole filling on hand-worked 5x5 patches:
    1) 5x5 patch with a 3x3 solid block at [1:4, 1:4] plus an isolated speck (0, 0)=1:
       - 3x3 rect erosion (zero-padded) leaves ONLY center (2, 2)=1.
       - 3x3 rect opening removes (0, 0) and restores the 3x3 solid block cleanly.
    2) 5x5 hollow ring (3x3 block at [1:4, 1:4] with center (2, 2)=0):
       - fill_holes_numpy fills center (2, 2) to 1 -> IoU vs solid block becomes 1.0.
    """
    patch_speck = np.array(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    solid_gt = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    se_3x3 = create_structuring_element(shape="rect", size=3)

    eroded = erode_numpy(patch_speck, se_3x3, border_mode="zero")
    opened = opening_numpy(patch_speck, se_3x3, border_mode="zero")

    expected_eroded = np.zeros((5, 5), dtype=np.uint8)
    expected_eroded[2, 2] = 1
    assert np.array_equal(eroded, expected_eroded)
    assert np.array_equal(opened, solid_gt)

    hollow = solid_gt.copy()
    hollow[2, 2] = 0
    iou_before = calculate_iou(hollow, solid_gt)
    filled = fill_holes_numpy(hollow)
    iou_after = calculate_iou(filled, solid_gt)
    assert np.isclose(iou_before, 8.0 / 9.0)
    assert np.isclose(iou_after, 1.0)

    return {
        "eroded_sum": int(eroded.sum()),
        "opened_matches_clean": bool(np.array_equal(opened, solid_gt)),
        "iou_before_fill": iou_before,
        "iou_after_fill": iou_after,
    }


# ==========================================
# Cell 6: Structuring-Element & Ablation Studies
# ==========================================

def run_structuring_element_study(
    image_pairs: List[Tuple[Path, Path]],
    shapes: Iterable[str] = ("rect", "ellipse"),
    sizes: Iterable[int] = (3, 5, 7),
    op_order: str = "open_then_close",
    min_area: int = 150,
    max_images: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Evaluate effect of structuring-element shape and size on Otsu masks
    using development pairs. Reports IoU before and after morphology.
    """
    selected = image_pairs[:max_images] if max_images else image_pairs
    base_samples = [
        (_otsu_mask(load_image(img_p)), load_ground_truth(msk_p))
        for img_p, msk_p in selected
    ]

    iou_before_list = [calculate_iou(pred, gt) for pred, gt in base_samples]
    iou_before_mean = float(np.mean(iou_before_list))

    rows: List[Dict[str, object]] = []
    for shape in shapes:
        for size in sizes:
            ious: List[float] = []
            total_time = 0.0
            for pred, gt in base_samples:
                t0 = time.perf_counter()
                refined = refine_mask(
                    pred,
                    op_order=op_order,
                    shape=shape,
                    size=size,
                    min_area=min_area,
                    fill_holes=True,
                )
                total_time += time.perf_counter() - t0
                ious.append(calculate_iou(refined, gt))

            iou_after_mean = float(np.mean(ious))
            rows.append(
                {
                    "shape": shape,
                    "size": size,
                    "op_order": op_order,
                    "iou_before": iou_before_mean,
                    "iou_after": iou_after_mean,
                    "iou_std": float(np.std(ious)),
                    "iou_delta": iou_after_mean - iou_before_mean,
                    "avg_time_ms": (
                        total_time / max(len(base_samples), 1)
                    ) * 1000.0,
                    "num_images": len(base_samples),
                }
            )
    return rows


def run_morphology_ablation_study(
    image_pairs: List[Tuple[Path, Path]],
    shape: str = "ellipse",
    size: int = 5,
    min_area: int = 150,
    max_images: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Compare with vs without morphology, opening-only vs closing-only,
    and opening-then-closing vs closing-then-opening on development pairs.
    """
    selected = image_pairs[:max_images] if max_images else image_pairs
    base_samples = [
        (_otsu_mask(load_image(img_p)), load_ground_truth(msk_p))
        for img_p, msk_p in selected
    ]

    configs: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "without_morphology": lambda m: m.copy(),
        "opening_only": lambda m: refine_mask(
            m, "open_only", shape=shape, size=size, min_area=0, fill_holes=False
        ),
        "closing_only": lambda m: refine_mask(
            m, "close_only", shape=shape, size=size, min_area=0, fill_holes=False
        ),
        "open_then_close": lambda m: refine_mask(
            m,
            "open_then_close",
            shape=shape,
            size=size,
            min_area=0,
            fill_holes=False,
        ),
        "close_then_open": lambda m: refine_mask(
            m,
            "close_then_open",
            shape=shape,
            size=size,
            min_area=0,
            fill_holes=False,
        ),
        "full_refinement": lambda m: refine_mask(
            m,
            "open_then_close",
            shape=shape,
            size=size,
            min_area=min_area,
            fill_holes=True,
        ),
    }

    rows: List[Dict[str, object]] = []
    for name, fn in configs.items():
        ious: List[float] = []
        counts: List[int] = []
        total_time = 0.0
        for pred, gt in base_samples:
            t0 = time.perf_counter()
            refined = fn(pred)
            total_time += time.perf_counter() - t0
            ious.append(calculate_iou(refined, gt))
            counts.append(int(measure_connected_components(refined)["count"]))

        rows.append(
            {
                "ablation": name,
                "iou_mean": float(np.mean(ious)),
                "iou_std": float(np.std(ious)),
                "avg_objects": float(np.mean(counts)),
                "avg_time_ms": (
                    total_time / max(len(base_samples), 1)
                ) * 1000.0,
                "num_images": len(base_samples),
            }
        )
    return rows


# ==========================================
# Cell 7: Main Function & Verification
# ==========================================

def main() -> None:
    """Verify hand-worked patch, NumPy parity, measurements, and SE studies."""
    print("=" * 60)
    print("Running Image Morphology Module Verification")
    print("=" * 60)

    hand = run_hand_worked_example()
    print("\n[Hand-Worked 5x5 Morphology Example]")
    print(f"  Eroded sum (expected 1)         : {hand['eroded_sum']}")
    print(f"  Opened matches clean 3x3 block  : {hand['opened_matches_clean']}")
    print(
        f"  Hole Fill IoU (0.8889 -> 1.0)   : "
        f"{hand['iou_before_fill']:.4f} -> {hand['iou_after_fill']:.4f}"
    )

    pairs = get_image_mask_pairs()
    if len(pairs) == 0:
        raise ValueError("No resized image-mask pairs found. Run data.py first.")

    train_pairs, _ = split_dataset(pairs, test_size=0.30, random_state=42)
    sample_img = load_image(train_pairs[0][0])
    otsu_mask = _otsu_mask(sample_img)

    parity = verify_numpy_implementations(otsu_mask, shape="ellipse", size=5)
    print("\n[NumPy vs OpenCV Parity Check (5x5 ellipse)]")
    for op_name, stats in parity.items():
        print(f"  {op_name:<14} : {stats}")

    refined_sample = refine_mask(
        otsu_mask, op_order="open_then_close", shape="ellipse", size=5
    )
    boundary = extract_boundary(refined_sample, shape="rect", size=3)
    meas = measure_connected_components(refined_sample, min_area=150)
    print("\n[Connected-Object Measurement on Sample 0]")
    print(f"  Decision       : {meas['decision']}")
    print(f"  Object Count   : {meas['count']}")
    print(
        f"  Total Area     : {meas['total_area_px']} px "
        f"({meas['area_ratio'] * 100:.2f}%)"
    )
    print(f"  Boundary Pixels: {int(boundary.sum())}")

    print("\n[Structuring-Element Study (5 dev images)]")
    for row in run_structuring_element_study(train_pairs, max_images=5):
        print(
            f"  {row['shape']:<7} {row['size']}x{row['size']} | "
            f"IoU: {row['iou_before']:.4f} -> {row['iou_after']:.4f} "
            f"(delta: {row['iou_delta']:+.4f}) | Time: {row['avg_time_ms']:5.2f} ms"
        )

    print("\n[Morphology Ablation Study (5 dev images)]")
    for row in run_morphology_ablation_study(train_pairs, max_images=5):
        print(
            f"  {row['ablation']:<20} | IoU: {row['iou_mean']:.4f} "
            f"+/- {row['iou_std']:.4f} | Avg Objects: {row['avg_objects']:5.1f}"
        )

    print("\n" + "=" * 60)
    print("Morphology Module Verification Completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
