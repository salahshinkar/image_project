
# Pipeline.py
# Pipeline A, B, C


import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG_A, CONFIG_B, CONFIG_C
from src.data import (
    get_image_mask_pairs,
    load_ground_truth,
    load_image,
    split_dataset,
)
from src.enhancement import (
    apply_clahe,
    apply_laplacian_sharpening,
    apply_unsharp_mask,
    contrast_stretching,
    histogram_equalization,
    image_negative,
    log_transform,
    power_law_transform,
)
from src.frequency import butterworth_filter
from src.metrics import calculate_iou
from src.morphology import (
    measure_connected_components,
    opening_mask,
    refine_mask,
)
from src.restoration import (
    alpha_trimmed_mean_filter,
    arithmetic_mean_filter,
    median_filter,
)
from src.segmentation import (
    adaptive_threshold,
    edge_based_segmentation,
    global_threshold,
    otsu_threshold,
)

CONFIG_DIR = PROJECT_ROOT / "configs"
IMAGE_SIZE = (512, 512)
DEFAULT_CONFIGS = {
    "pipeline_a": CONFIG_A,
    "pipeline_b": CONFIG_B,
    "pipeline_c": CONFIG_C,
}




# Helpers
def _run_stage(stages, times, name, function, *args, **kwargs):
    """Run one stage and keep its output and time (ms) in memory (no disk writes)."""
    start = time.perf_counter()
    output = function(*args, **kwargs)
    times[name] = (time.perf_counter() - start) * 1000.0
    stages[name] = output
    return output


def _result(mask, stages, times, measurement=None):
    """Build the same output dictionary for every pipeline."""
    result = {"mask": mask, "stages": stages, "times_ms": times}
    if measurement is not None:
        result["measurement"] = measurement
    return result


def _merge_config(default_config, config=None):
    """Merge user overrides onto a pipeline's default configuration."""
    merged = dict(default_config)
    if config:
        merged.update(config)
    return merged


def validate_config(config):
    """Raise ValueError if a basic parameter in the configuration is invalid."""
    def is_int(value):
        return isinstance(value, (int, np.integer)) and not isinstance(value, bool)

    for key in ("kernel_size", "block_size", "se_size", "roi_erode_size"):
        if key in config:
            value = config[key]
            if not is_int(value) or value < 3 or value % 2 == 0:
                raise ValueError(f"{key} must be an odd integer >= 3, got {value!r}")
    for key, minimum in (("min_area", 0), ("order", 1)):
        if key in config:
            value = config[key]
            if not is_int(value) or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}, got {value!r}")
    if "cutoff_d0" in config:
        value = config["cutoff_d0"]
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not is_number or not np.isfinite(value) or value <= 0:
            raise ValueError(f"cutoff_d0 must be a number > 0, got {value!r}")


def to_grayscale(image):
    """
    Return a 2D uint8 grayscale image.
    A 3-channel input must be in RGB order, as returned by data.load_image().
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got {image.dtype}")
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Expected a grayscale or RGB image, got shape {image.shape}")


def select_channel(image, channel="gray"):
    """Return the 2D uint8 channel used for segmentation: "gray" or "red"."""
    if channel == "gray":
        return to_grayscale(image)
    if channel == "red":
        if image.ndim != 3:
            raise ValueError("The red channel needs an RGB image")
        return image[..., 0].copy()
    raise ValueError(f"Unknown channel: {channel}")


def roi_mask(image, config):
    """
    Valid region of an endoscopy image (1 = use, 0 = ignore), from the RAW image.
    - Black border: gray <= roi_dark_thresh, then the valid area is eroded with an
      elliptical structuring element of size roi_erode_size to drop the border edge.
    - Specular highlights (optional): gray >= highlight_thresh.
    Without use_roi the whole image is valid.
    """
    gray = to_grayscale(image)
    valid = np.ones(gray.shape, dtype=np.uint8)
    if config.get("use_roi", False):
        size = config["roi_erode_size"]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        valid = cv2.erode((gray > config["roi_dark_thresh"]).astype(np.uint8), kernel)
    if config.get("exclude_highlights", False):
        valid[gray >= config["highlight_thresh"]] = 0
    return valid


def otsu_threshold_roi(gray, valid):
    """
    Otsu threshold computed only from the pixels inside the valid region,
    so the black border does not pull the threshold down.
    Returns a binary 0/1 mask; pixels outside the valid region are 0.
    """
    inside = gray[valid > 0]
    if inside.size == 0:
        return np.zeros(gray.shape, dtype=np.uint8)
    thresh, _ = cv2.threshold(
        inside.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return ((gray > thresh) & (valid > 0)).astype(np.uint8)


def prepare_dataset_split(test_size=0.30, random_state=42):
    """Load resized image-mask pairs and split into dev and test sets."""
    pairs = get_image_mask_pairs()
    if not pairs:
        raise ValueError("No resized image-mask pairs found. Run data.py first.")
    return split_dataset(pairs, test_size=test_size, random_state=random_state)


def gradient_sharpening(image, amount=0.5):
    """Add the Sobel gradient magnitude to the image (reflect border)."""
    values = image.astype(np.float64)
    gx = cv2.Sobel(values, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(values, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(values + amount * np.hypot(gx, gy) / 4.0, 0, 255).astype(np.uint8)


# NumPy implementations (written from scratch)


def global_threshold_numpy(gray, thresh=127):
    """NumPy global threshold: 1 where pixel > thresh, else 0."""
    return np.where(gray > thresh, 1, 0).astype(np.uint8)


def gradient_sharpening_numpy(gray, amount=0.5):
    """
    NumPy version of gradient_sharpening() for a 2D image.
    3x3 Sobel kernels, reflect padding P=1 (same as BORDER_REFLECT_101), stride S=1.
    Output size = (N - F + 2P) / S + 1 = (N - 3 + 2) / 1 + 1 = N.
    """
    values = gray.astype(np.float64)
    p = np.pad(values, 1, mode="reflect")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
          - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:])
    return np.clip(values + amount * np.hypot(gx, gy) / 4.0, 0, 255).astype(np.uint8)


def verify_numpy_implementations(image):
    """Compare both NumPy functions with their OpenCV versions on one image."""
    gray = to_grayscale(image)
    pairs = {
        "global_threshold": (
            global_threshold_numpy(gray),
            cv2.threshold(gray, 127, 1, cv2.THRESH_BINARY)[1],
        ),
        "gradient_sharpening": (
            gradient_sharpening_numpy(gray),
            gradient_sharpening(gray),
        ),
    }
    return {
        name: {
            "array_equal": bool(np.array_equal(ours, library)),
            "max_abs_diff": int(np.max(np.abs(ours.astype(int) - library.astype(int)))),
        }
        for name, (ours, library) in pairs.items()
    }


def run_hand_worked_examples():
    """Check both NumPy functions against 3x3 results calculated by hand."""
    # Global threshold: a pixel becomes 1 only if it is > 127 (127 itself gives 0)
    patch = np.array([[0, 100, 127], [128, 200, 255], [126, 127, 129]], dtype=np.uint8)
    expected = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 1]], dtype=np.uint8)
    threshold_out = global_threshold_numpy(patch)
    assert np.array_equal(threshold_out, expected)


    # Gradient sharpening of a vertical step. Reflect padding gives each row:
    #   [0 | 0, 0, 100 | 0]
    # Column 0: Gx = (1+2+1) * (0 - 0)   = 0   -> 0 + 0                = 0
    # Column 1: Gx = (1+2+1) * (100 - 0) = 400 -> 0 + 0.5 * 400 / 4    = 50
    # Column 2: Gx = (1+2+1) * (0 - 0)   = 0   -> 100 + 0              = 100
    # All rows are equal, so Gy = 0 everywhere


    step = np.array([[0, 0, 100]] * 3, dtype=np.uint8)
    expected = np.array([[0, 50, 100]] * 3, dtype=np.uint8)
    sharpened_out = gradient_sharpening_numpy(step)
    assert np.array_equal(sharpened_out, expected)
    return {"global_threshold": threshold_out, "gradient_sharpening": sharpened_out}


def enhance(image, config):
    """Apply the spatial enhancement chosen in the configuration."""
    cfg = _merge_config(CONFIG_A, config)
    method = cfg["enhancement"]
    methods = {
        "none": lambda x: x.copy(),
        "negative": image_negative,
        "log": log_transform,
        "gamma": lambda x: power_law_transform(x, gamma=cfg.get("gamma", 0.6)),
        "stretch": contrast_stretching,
        "hist_eq": histogram_equalization,
        "clahe": lambda x: apply_clahe(
            x,
            clip_limit=cfg["clip_limit"],
            tile_grid_size=tuple(cfg["tile_grid_size"]),
        ),
        "laplacian": apply_laplacian_sharpening,
        "gradient": gradient_sharpening,
        "unsharp": apply_unsharp_mask,
    }
    if method not in methods:
        raise ValueError(f"Unknown enhancement method: {method}")
    return methods[method](image)


def denoise(image, config):
    """Apply the noise removal filter chosen in the configuration."""
    cfg = _merge_config(CONFIG_B, config)
    method, k = cfg["denoise"], cfg["kernel_size"]
    if method == "none":
        return image.copy()
    if method == "mean":
        return arithmetic_mean_filter(image, kernel_size=k)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (k, k), 0)
    if method == "median":
        return median_filter(image, kernel_size=k)
    if method == "alpha_trimmed":
        return alpha_trimmed_mean_filter(image, kernel_size=k, d=2)
    if method == "butterworth":
        return butterworth_filter(image, cutoff_d0=cfg["cutoff_d0"], order=cfg["order"])
    raise ValueError(f"Unknown denoise method: {method}")

def segment(image, config, valid=None):
    """
    Convert image to grayscale if needed, then apply segmentation.
    If a valid region (0/1) is given, pixels outside it are set to 0, and Otsu
    computes its threshold from the valid pixels only.
    """
    cfg = _merge_config(CONFIG_B, config)

    # Convert RGB image to Grayscale
    image = to_grayscale(image)
    method = cfg["segmentation"]
    if valid is None:
        valid = np.ones(image.shape, dtype=np.uint8)

    if method == "global":
        mask = global_threshold(image, thresh=127)
    elif method == "otsu":
        return otsu_threshold_roi(image, valid)
    elif method == "adaptive":
        mask = adaptive_threshold(
            image, method="gaussian", block_size=cfg["block_size"], c=cfg["c"]
        )
    elif method == "edge":
        mask = edge_based_segmentation(image, detector=cfg["detector"])
    else:
        raise ValueError(f"Unknown segmentation method: {method}")
    return (mask * (valid > 0)).astype(np.uint8)


def prepare_raw_image(image_path):
    """Load a raw image file as RGB uint8 and resize it like data.py does."""
    return cv2.resize(load_image(image_path), IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def save_config(name, pipeline_name, config, notes=None):
    """Save one pipeline configuration (and optional notes) to configs/<name>.json."""
    if pipeline_name not in PIPELINES:
        raise ValueError(f"Unknown pipeline name: {pipeline_name}")
    serializable = {
        k: list(v) if isinstance(v, tuple) else v
        for k, v in config.items()
    }
    validate_config(serializable)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_DIR / f"{name}.json", "w", encoding="utf-8") as file:
        data = {"pipeline": pipeline_name, "config": serializable}
        if notes:
            data["notes"] = notes
        json.dump(data, file, indent=4)


def load_final_config():
    """Return (pipeline_name, config) from configs/final.json, or Pipeline C defaults."""
    path = CONFIG_DIR / "final.json"
    if not path.exists():
        return "pipeline_c", dict(CONFIG_C)
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    pipeline_name = data.get("pipeline", "pipeline_c")
    if pipeline_name not in PIPELINES:
        raise ValueError(f"Unknown pipeline in {path}: {pipeline_name}")
    merged = _merge_config(DEFAULT_CONFIGS.get(pipeline_name, {}), data.get("config"))
    if "tile_grid_size" in merged and isinstance(merged["tile_grid_size"], list):
        merged["tile_grid_size"] = tuple(merged["tile_grid_size"])
    validate_config(merged)
    return pipeline_name, merged


def run_final_pipeline(image):
    """Run the final pipeline with the settings saved in configs/final.json."""
    pipeline_name, config = load_final_config()
    return PIPELINES[pipeline_name](image, config)


# Baselines
# Trivial: global threshold 127
# Simple : Otsu + one 3x3 opening


def trivial_baseline(image, config=None):
    """Global threshold 127 on the raw grayscale image."""
    stages, times = {}, {}
    mask = _run_stage(
        stages, times, "threshold_127",
        lambda img: global_threshold(to_grayscale(img), thresh=127), image,
    )
    return _result(mask, stages, times)


def simple_baseline(image, config=None):
    """Otsu threshold followed by one 3x3 opening."""
    stages, times = {}, {}
    otsu_mask = _run_stage(
        stages, times, "otsu", lambda img: otsu_threshold(to_grayscale(img))[1], image
    )
    mask = _run_stage(
        stages, times, "opening_3x3", opening_mask, otsu_mask, shape="rect", size=3
    )
    return _result(mask, stages, times)



# Pipeline A
# Channel selection -> ROI -> Spatial Enhancement -> Otsu Threshold inside ROI
# RGB uint8 0-255 -> uint8 0-255 (2D) -> uint8 0-255 -> binary 0/1


def pipeline_a(image, config=None):
    """Select a channel, enhance contrast, then threshold inside the valid region."""
    cfg = _merge_config(CONFIG_A, config)
    validate_config(cfg)
    stages, times = {}, {}
    valid = _run_stage(stages, times, "roi", roi_mask, image, cfg)
    channel = _run_stage(stages, times, "channel", select_channel, image, cfg["channel"])
    enhanced = _run_stage(stages, times, "enhancement", enhance, channel, cfg)
    mask = _run_stage(
        stages, times, "segmentation", segment, enhanced,
        {**cfg, "segmentation": cfg["threshold"]}, valid,
    )
    return _result(mask, stages, times)



# Pipeline B
# Channel selection -> ROI -> Noise Removal -> Enhancement -> Segmentation inside ROI
# RGB uint8 -> uint8 (2D) -> uint8 -> uint8 -> binary 0/1
# Noise is removed first so the enhancement does not amplify it


def pipeline_b(image, config=None):
    """Remove noise, enhance contrast, then segment inside the valid region."""
    cfg = _merge_config(CONFIG_B, config)
    validate_config(cfg)
    stages, times = {}, {}
    valid = _run_stage(stages, times, "roi", roi_mask, image, cfg)
    channel = _run_stage(stages, times, "channel", select_channel, image, cfg["channel"])
    denoised = _run_stage(stages, times, "denoising", denoise, channel, cfg)
    enhanced = _run_stage(stages, times, "enhancement", enhance, denoised, cfg)
    mask = _run_stage(stages, times, "segmentation", segment, enhanced, cfg, valid)
    return _result(mask, stages, times)



# Pipeline C
# Pipeline B (highlights excluded) -> Morphology + Hole Filling
#            -> Small Object Removal -> Largest Object -> Measurement
# binary 0/1 -> binary 0/1 -> count, area, bbox, decision


def pipeline_c(image, config=None):
    """Run Pipeline B, refine the mask, and measure the detected objects."""
    cfg = _merge_config(CONFIG_C, config)
    validate_config(cfg)
    result = pipeline_b(image, cfg)
    stages, times = result["stages"], result["times_ms"]
    mask = _run_stage(
        stages, times, "morphology", refine_mask, result["mask"],
        op_order=cfg["op_order"], shape=cfg["se_shape"], size=cfg["se_size"],
        min_area=cfg["min_area"], fill_holes=cfg["fill_holes"],
        keep_largest=cfg["keep_largest"],
    )
    start = time.perf_counter()
    measurement = measure_connected_components(mask)
    times["measurement"] = (time.perf_counter() - start) * 1000.0
    return _result(mask, stages, times, measurement=measurement)



# All Pipelines (used by evaluate.py / run_pipeline.py)


PIPELINES = {
    "trivial_baseline": trivial_baseline,
    "simple_baseline": simple_baseline,
    "pipeline_a": pipeline_a,
    "pipeline_b": pipeline_b,
    "pipeline_c": pipeline_c,
}



# Main: compare all pipelines on the DEV set
def main():
    """Check the NumPy code, then print mean IoU and time on the development set."""
    run_hand_worked_examples()
    print("Hand-worked 3x3 examples: passed")
    dev_pairs, _ = prepare_dataset_split()
    ious = {name: [] for name in PIPELINES}
    totals = {name: [] for name in PIPELINES}

    sample = load_image(dev_pairs[0][0])
    for name, report in verify_numpy_implementations(sample).items():
        print(f"NumPy vs OpenCV | {name}: {report}")

    for image_path, mask_path in dev_pairs:
        image = load_image(image_path)
        ground_truth = load_ground_truth(mask_path)
        for name, function in PIPELINES.items():
            result = function(image)
            ious[name].append(calculate_iou(result["mask"], ground_truth))
            totals[name].append(sum(result["times_ms"].values()))

    print(f"Development images: {len(dev_pairs)}")
    for name in PIPELINES:
        print(
            f"{name:<18} IoU: {np.mean(ious[name]):.4f} +/- {np.std(ious[name]):.4f}"
            f" | Time: {np.mean(totals[name]):.1f} ms"
        )

    # Save one configuration file per pipeline, then select the final pipeline:
    # the one of A, B, C with the highest mean IoU on the DEVELOPMENT set.
    for name, config in DEFAULT_CONFIGS.items():
        save_config(name, name, config)
    best = max(DEFAULT_CONFIGS, key=lambda name: np.mean(ious[name]))
    save_config(
        "final", best, DEFAULT_CONFIGS[best],
        notes={
            "selected_on": "development set",
            "dev_images": len(dev_pairs),
            "dev_iou_mean": round(float(np.mean(ious[best])), 4),
        },
    )
    print(f"Final pipeline (best of A/B/C on dev): {best} -> saved to configs/final.json")


if __name__ == "__main__":
    main()

