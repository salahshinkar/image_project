
import csv
import importlib
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Support package and direct execution
if __package__:
    from .data import (
        degrade_image,
        get_image_mask_pairs,
        load_ground_truth,
        load_image,
        split_dataset,
    )
    from .metrics import calculate_iou, calculate_mse, calculate_psnr
    from .morphology import measure_connected_components, refine_mask
    try:
        from . import Baseline as baseline_module
    except ImportError:
        from . import pipeline as baseline_module
else:
    import sys

    PROJECT_ROOT_PATH = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT_PATH) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT_PATH))

    from src.data import (
        degrade_image,
        get_image_mask_pairs,
        load_ground_truth,
        load_image,
        split_dataset,
    )
    from src.metrics import calculate_iou, calculate_mse, calculate_psnr
    from src.morphology import measure_connected_components, refine_mask
    try:
        from src import Baseline as baseline_module
    except ImportError:
        from src import pipeline as baseline_module


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"



# 1: Pipeline Auto-Discovery


def _discover_optional_callables(
    module_names: Tuple[str, ...],
    func_names: Tuple[str, ...],
) -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Safely discover callable pipeline entry points across optional modules."""
    found: Dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for attr_name in func_names:
            fn = getattr(mod, attr_name, None)
            if callable(fn) and attr_name not in found:
                found[attr_name] = fn
    return found


def get_available_segmentation_pipelines() -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """
    Collect segmentation baselines from src.Baseline and any Pipeline A/B/C
    functions implemented in src.Baseline, src.Pipeline_a..c, or src.pipeline.
    """
    pipelines: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "trivial_baseline": baseline_module.trivial_segmentation,
        "simple_baseline": baseline_module.simple_segmentation,
    }
    optional_mods = (
        "src.Baseline",
        "src.Pipeline_a",
        "src.Pipeline_b",
        "src.Pipeline_c",
        "src.pipeline",
    )
    optional_funcs = (
        "pipeline_a",
        "pipeline_b",
        "pipeline_c",
        "run_pipeline_a",
        "run_pipeline_b",
        "run_pipeline_c",
        "final_pipeline",
    )
    pipelines.update(_discover_optional_callables(optional_mods, optional_funcs))
    return pipelines


def get_available_restoration_pipelines() -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """
    Collect restoration baselines from src.Baseline and optional pipeline modules.
    """
    pipelines: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "trivial_restoration": baseline_module.trivial_restoration,
        "simple_restoration": baseline_module.simple_restoration,
    }
    optional_mods = (
        "src.Baseline",
        "src.Pipeline_a",
        "src.Pipeline_b",
        "src.Pipeline_c",
        "src.pipeline",
    )
    optional_funcs = (
        "restoration_pipeline_a",
        "restoration_pipeline_b",
        "restoration_pipeline_c",
    )
    pipelines.update(_discover_optional_callables(optional_mods, optional_funcs))
    return pipelines



# 2: Segmentation Evaluation


def _predict_mask(pipeline_fn: Callable, image: np.ndarray) -> np.ndarray:
    """
    Run a pipeline and return its binary 0/1 mask.
    Baselines in Baseline.py return the mask directly, while the pipelines in
    Pipeline_a.py return a dictionary with the mask under the key "mask".
    """
    output = pipeline_fn(image)
    if isinstance(output, dict):
        output = output["mask"]
    return (np.asarray(output) > 0).astype(np.uint8)


def evaluate_segmentation_pipeline(
    pipeline_fn: Callable[[np.ndarray], np.ndarray],
    image_pairs: List[Tuple[Path, Path]],
    pipeline_name: str = "pipeline",
) -> Dict[str, object]:
    """
    Evaluate a segmentation pipeline over image-mask pairs.
    Returns summary statistics (mean, std, best, worst IoU) and per-image rows.
    """
    if len(image_pairs) == 0:
        raise ValueError("image_pairs must not be empty")

    records: List[Dict[str, object]] = []
    for img_path, mask_path in image_pairs:
        image = load_image(img_path)
        gt_mask = load_ground_truth(mask_path)

        t0 = time.perf_counter()
        pred_mask = _predict_mask(pipeline_fn, image)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        iou = calculate_iou(pred_mask, gt_mask)
        pred_stats = measure_connected_components(pred_mask)
        gt_stats = measure_connected_components(gt_mask)
        count_err = abs(int(pred_stats["count"]) - int(gt_stats["count"]))

        records.append(
            {
                "pipeline": pipeline_name,
                "image_name": img_path.stem,
                "image_path": str(img_path),
                "mask_path": str(mask_path),
                "iou": iou,
                "pred_area_px": int(pred_stats["total_area_px"]),
                "gt_area_px": int(gt_stats["total_area_px"]),
                "pred_count": int(pred_stats["count"]),
                "gt_count": int(gt_stats["count"]),
                "abs_count_error": count_err,
                "time_ms": elapsed_ms,
            }
        )

    ious = [float(r["iou"]) for r in records]
    count_errs = [int(r["abs_count_error"]) for r in records]
    times = [float(r["time_ms"]) for r in records]

    best_rec = max(records, key=lambda r: float(r["iou"]))
    worst_rec = min(records, key=lambda r: float(r["iou"]))

    summary = {
        "pipeline": pipeline_name,
        "num_images": len(records),
        "iou_mean": float(np.mean(ious)),
        "iou_std": float(np.std(ious)),
        "best_image": best_rec["image_name"],
        "best_iou": float(best_rec["iou"]),
        "worst_image": worst_rec["image_name"],
        "worst_iou": float(worst_rec["iou"]),
        "mean_abs_count_error": float(np.mean(count_errs)),
        "avg_time_ms": float(np.mean(times)),
    }
    return {"summary": summary, "per_image": records}



# 3: Restoration Evaluation


def evaluate_restoration_pipeline(
    pipeline_fn: Callable[[np.ndarray], np.ndarray],
    image_pairs: List[Tuple[Path, Path]],
    noise_method: str = "gaussian",
    seed: int = 42,
    pipeline_name: str = "restoration",
) -> Dict[str, object]:
    """
    Evaluate a restoration pipeline against clean references and unprocessed input.
    Returns summary statistics (MSE/PSNR mean, std, best, worst) and per-image rows.
    """
    if len(image_pairs) == 0:
        raise ValueError("image_pairs must not be empty")

    records: List[Dict[str, object]] = []
    for idx, (img_path, _) in enumerate(image_pairs):
        clean_img = load_image(img_path)
        degraded_img = degrade_image(
            clean_img, method=noise_method, seed=seed + idx
        )

        t0 = time.perf_counter()
        restored_img = np.asarray(pipeline_fn(degraded_img), dtype=np.uint8)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_mse = calculate_mse(clean_img, degraded_img)
        raw_psnr = calculate_psnr(clean_img, degraded_img)
        res_mse = calculate_mse(clean_img, restored_img)
        res_psnr = calculate_psnr(clean_img, restored_img)

        records.append(
            {
                "pipeline": pipeline_name,
                "noise_method": noise_method,
                "image_name": img_path.stem,
                "unprocessed_mse": raw_mse,
                "unprocessed_psnr": raw_psnr,
                "mse": res_mse,
                "psnr": res_psnr,
                "psnr_gain": res_psnr - raw_psnr,
                "time_ms": elapsed_ms,
            }
        )

    mses = [float(r["mse"]) for r in records]
    psnrs = [float(r["psnr"]) for r in records]
    gains = [float(r["psnr_gain"]) for r in records]
    times = [float(r["time_ms"]) for r in records]

    best_rec = max(records, key=lambda r: float(r["psnr"]))
    worst_rec = min(records, key=lambda r: float(r["psnr"]))

    summary = {
        "pipeline": pipeline_name,
        "noise_method": noise_method,
        "num_images": len(records),
        "mse_mean": float(np.mean(mses)),
        "mse_std": float(np.std(mses)),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_std": float(np.std(psnrs)),
        "psnr_gain_mean": float(np.mean(gains)),
        "best_image": best_rec["image_name"],
        "best_psnr": float(best_rec["psnr"]),
        "worst_image": worst_rec["image_name"],
        "worst_psnr": float(worst_rec["psnr"]),
        "avg_time_ms": float(np.mean(times)),
    }
    return {"summary": summary, "per_image": records}



# 4: Failure Analysis (Worst-K Cases)


def _compute_image_diagnostics(image: np.ndarray) -> Dict[str, float]:
    """Extract simple contrast and illumination spread diagnostics from luminance."""
    gray = (
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if image.ndim == 3
        else image
    ).astype(np.float64)

    p5, p95 = np.percentile(gray, [5, 95])
    contrast_span = float(p95 - p5)

    h, w = gray.shape
    quad_means = [
        float(np.mean(gray[: h // 2, : w // 2])),
        float(np.mean(gray[: h // 2, w // 2 :])),
        float(np.mean(gray[h // 2 :, : w // 2])),
        float(np.mean(gray[h // 2 :, w // 2 :])),
    ]
    illum_spread = max(quad_means) - min(quad_means)
    return {
        "contrast_span": contrast_span,
        "illum_spread": illum_spread,
        "mean_intensity": float(np.mean(gray)),
    }


def categorize_segmentation_failure(
    image: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> str:
    """
    Assign an interpretable failure category to a poorly performing prediction:
    - 'missed_polyp': empty or near-empty prediction
    - 'small_polyp_scale': ground-truth object covers < 2% of the image
    - 'uneven_illumination': strong quadrant brightness imbalance (>= 45 levels)
    - 'low_contrast': narrow 5th-95th intensity span (< 95 levels)
    - 'over_segmentation_glare': predicted area > 2.5x ground-truth area
    - 'fragmented_or_noisy_mask': prediction split into >= 5 components
    - 'boundary_or_texture_mismatch': remaining shape/edge localization errors
    """
    diag = _compute_image_diagnostics(image)
    pred_area = int(np.sum(pred_mask > 0))
    gt_area = int(np.sum(gt_mask > 0))
    total_px = int(gt_mask.size)
    pred_count = int(measure_connected_components(pred_mask)["count"])

    if pred_area == 0 or (gt_area > 0 and pred_area < 0.1 * gt_area):
        return "missed_polyp"
    if gt_area > 0 and (gt_area / max(total_px, 1)) < 0.02:
        return "small_polyp_scale"
    if diag["illum_spread"] >= 45.0:
        return "uneven_illumination"
    if diag["contrast_span"] < 95.0:
        return "low_contrast"
    if gt_area > 0 and pred_area > 2.5 * gt_area:
        return "over_segmentation_glare"
    if pred_count >= 5:
        return "fragmented_or_noisy_mask"
    return "boundary_or_texture_mismatch"


def run_failure_analysis(
    pipeline_fn: Callable[[np.ndarray], np.ndarray],
    image_pairs: List[Tuple[Path, Path]],
    top_k: int = 20,
    pipeline_name: str = "pipeline",
) -> Dict[str, object]:
    """
    Inspect the worst top_k images by IoU, group them into failure categories,
    and identify the most common failure mode.
    """
    eval_result = evaluate_segmentation_pipeline(
        pipeline_fn, image_pairs, pipeline_name=pipeline_name
    )
    per_image = sorted(eval_result["per_image"], key=lambda r: float(r["iou"]))
    worst_records = per_image[: min(top_k, len(per_image))]

    cases: List[Dict[str, object]] = []
    category_counts: Dict[str, int] = {}

    for rec in worst_records:
        image = load_image(Path(str(rec["image_path"])))
        gt_mask = load_ground_truth(Path(str(rec["mask_path"])))
        pred_mask = _predict_mask(pipeline_fn, image)
        category = categorize_segmentation_failure(image, pred_mask, gt_mask)
        diag = _compute_image_diagnostics(image)

        category_counts[category] = category_counts.get(category, 0) + 1
        cases.append(
            {
                "image_name": rec["image_name"],
                "iou": float(rec["iou"]),
                "category": category,
                "pred_area_px": int(rec["pred_area_px"]),
                "gt_area_px": int(rec["gt_area_px"]),
                "pred_count": int(rec["pred_count"]),
                "contrast_span": round(diag["contrast_span"], 2),
                "illum_spread": round(diag["illum_spread"], 2),
            }
        )

    most_common = (
        max(category_counts.items(), key=lambda item: item[1])[0]
        if category_counts
        else "none"
    )
    return {
        "pipeline": pipeline_name,
        "inspected_count": len(cases),
        "category_counts": category_counts,
        "most_common_failure": most_common,
        "worst_cases": cases,
        "summary": eval_result["summary"],
    }



# 5: Multi-Pipeline Comparison & CSV Log


def compare_pipelines(
    image_pairs: List[Tuple[Path, Path]],
    pipelines: Optional[Dict[str, Callable[[np.ndarray], np.ndarray]]] = None,
) -> List[Dict[str, object]]:
    """
    Compare multiple segmentation pipelines on the same image_pairs list.
    Returns one summary dictionary per pipeline sorted by iou_mean descending.
    """
    if pipelines is None:
        pipelines = get_available_segmentation_pipelines()

    summaries: List[Dict[str, object]] = []
    for name, fn in pipelines.items():
        res = evaluate_segmentation_pipeline(fn, image_pairs, pipeline_name=name)
        summaries.append(res["summary"])

    return sorted(summaries, key=lambda s: float(s["iou_mean"]), reverse=True)


def save_records_csv(
    records: List[Dict[str, object]],
    output_path: Path,
) -> Path:
    """Save a list of flat metric dictionaries to a CSV file inside experiments/."""
    if not records:
        raise ValueError("Cannot save empty records list to CSV")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return output_path


def log_experiment_run(
    author: str,
    pipeline: str,
    stage: str,
    method: str,
    parameters: str,
    random_seed: int,
    processing_time_s: float,
    metric_name: str,
    metric_value: float,
    log_file: Optional[Path] = None,
) -> Path:
    """
    Append one experiment row to the shared experiment log CSV matching the
    schema specified in Section 3.5 of the project specification.
    """
    if log_file is None:
        log_file = EXPERIMENTS_DIR / "experiment_log.csv"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "run_id",
        "date",
        "author",
        "pipeline",
        "stage",
        "method",
        "parameters",
        "random_seed",
        "processing_time_s",
        "metric_name",
        "metric_value",
    ]

    existing_rows = 0
    if log_file.exists():
        with log_file.open("r", newline="", encoding="utf-8") as handle:
            existing_rows = max(sum(1 for _ in handle) - 1, 0)

    row = {
        "run_id": f"run_{existing_rows + 1:04d}",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "author": author,
        "pipeline": pipeline,
        "stage": stage,
        "method": method,
        "parameters": parameters,
        "random_seed": random_seed,
        "processing_time_s": round(processing_time_s, 4),
        "metric_name": metric_name,
        "metric_value": round(metric_value, 6),
    }

    write_header = not log_file.exists()
    with log_file.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return log_file



# 6: Main Function

# Pipeline stage that is most likely responsible for each failure category
FAILURE_STAGE = {
    "missed_polyp": "segmentation",
    "small_polyp_scale": "segmentation (polyp too small for a global threshold)",
    "uneven_illumination": "enhancement",
    "low_contrast": "enhancement",
    "over_segmentation_glare": "segmentation (threshold)",
    "fragmented_or_noisy_mask": "morphology",
    "boundary_or_texture_mismatch": "segmentation",
}


def main() -> None:
    """
    Evaluate the baselines, Pipelines A/B/C and the final pipeline on one split.

    Usage:
        python src/evaluate.py               # development set (default)
        python src/evaluate.py --split test  # held-out test set, run ONCE at the end

    Results are saved as CSV files in experiments/<split>/.
    """
    import argparse

    from src.Pipeline_a import PIPELINES, load_final_config

    parser = argparse.ArgumentParser(description="Evaluate all segmentation pipelines")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--top-k", type=int, default=20, help="worst images to inspect")
    args = parser.parse_args()

    pairs = get_image_mask_pairs()
    if len(pairs) == 0:
        raise ValueError("No resized image-mask pairs found. Run data.py first.")
    dev_pairs, test_pairs = split_dataset(pairs, test_size=0.30, random_state=42)
    image_pairs = dev_pairs if args.split == "dev" else test_pairs

    final_name, final_config = load_final_config()
    pipelines = dict(PIPELINES)
    pipelines["final"] = lambda img: PIPELINES[final_name](img, final_config)

    output_dir = EXPERIMENTS_DIR / args.split
    print(f"Split: {args.split} | images: {len(image_pairs)} | final = {final_name}")
    print(f"{'pipeline':<18} {'IoU mean':>8} {'std':>7} {'best':>7} {'worst':>7} {'ms':>7}")

    summaries = []
    for name, fn in pipelines.items():
        result = evaluate_segmentation_pipeline(fn, image_pairs, pipeline_name=name)
        save_records_csv(result["per_image"], output_dir / f"{name}_per_image.csv")
        s = result["summary"]
        summaries.append(s)
        print(
            f"{name:<18} {s['iou_mean']:>8.4f} {s['iou_std']:>7.4f} "
            f"{s['best_iou']:>7.4f} {s['worst_iou']:>7.4f} {s['avg_time_ms']:>7.1f}"
        )
    save_records_csv(summaries, output_dir / "summary.csv")

    print(f"\nFailure analysis: {args.top_k} worst images of the final pipeline")
    analysis = run_failure_analysis(
        pipelines["final"], image_pairs, top_k=args.top_k, pipeline_name="final"
    )
    for case in analysis["worst_cases"]:
        case["stage"] = FAILURE_STAGE[case["category"]]
    save_records_csv(analysis["worst_cases"], output_dir / "final_worst_cases.csv")
    for category, count in sorted(
        analysis["category_counts"].items(), key=lambda item: -item[1]
    ):
        print(f"  {category:<30} {count:>3}  -> stage: {FAILURE_STAGE[category]}")
    most_common = analysis["most_common_failure"]
    print(f"Most common failure: {most_common} (stage: {FAILURE_STAGE[most_common]})")
    print(f"CSV files saved in: {output_dir}")


if __name__ == "__main__":
    main()
