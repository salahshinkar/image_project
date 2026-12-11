# experiments.py
# Section 3.5: parameter studies, ablation studies and noise robustness
# All runs use the DEVELOPMENT set only and are logged in experiments/experiment_log.csv
#
# Usage:
# .\venv\Scripts\python.exe src\experiments.py --author "Omar Hany" --study kernel
# .\venv\Scripts\python.exe src\experiments.py --author "Omar Ehab" --study cutoff
# .\venv\Scripts\python.exe src\experiments.py --author "Abdullah Salah" --study se
# .\venv\Scripts\python.exe src\experiments.py --author "Firas" --study threshold
# .\venv\Scripts\python.exe src\experiments.py --author "Firas" --study ablations
# .\venv\Scripts\python.exe src\experiments.py --author "Salah Saber" --study noise
# Studies: kernel, cutoff, threshold, se, ablations, noise, all


import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG_C
from src.data import add_gaussian_noise, load_ground_truth, load_image
from src.evaluate import log_experiment_run
from src.metrics import calculate_iou
from src.Pipeline_a import pipeline_c, prepare_dataset_split

# Fixed reference configuration: the final pipeline (Pipeline C).
# Every run below changes ONE factor of it and keeps everything else fixed.
REFERENCE = dict(CONFIG_C)

# One-factor-at-a-time parameter studies: (stage, factor, values)
PARAMETER_STUDIES = {
    "kernel": ("denoising", "kernel_size", [3, 5, 7]),
    "cutoff": ("frequency", "cutoff_d0", [30.0, 60.0, 90.0]),
    "threshold": ("segmentation", "segmentation", ["global", "otsu", "adaptive"]),
    "se_size": ("morphology", "se_size", [5, 9, 15]),
    "se_shape": ("morphology", "se_shape", ["ellipse", "rect"]),
}

# Ablation studies: each answers one question; "changes" is what differs
# from the reference configuration
ABLATIONS = [
    ("with vs without enhancement", "enhancement",
     {"enhancement": "none"}),
    ("spatial (median) vs frequency (Butterworth) smoothing", "denoising",
     {"denoise": "butterworth"}),
    ("with vs without morphology", "morphology",
     {"op_order": "none", "fill_holes": False, "min_area": 0, "keep_largest": False}),
    ("closing then opening vs opening then closing", "morphology",
     {"op_order": "open_then_close"}),
    ("with vs without ROI (black border ignored)", "segmentation",
     {"use_roi": False}),
    ("red channel vs gray", "channel",
     {"channel": "gray"}),
]

NOISE_SIGMAS = [10, 25, 40]   # Gaussian noise levels (standard deviation, gray levels)
NOISE_SEEDS = [0, 1, 2]       # random seeds for each noise level


def load_dev_set(limit=None):
    """Load the development images and masks once (RGB uint8, binary 0/1)."""
    dev_pairs, _ = prepare_dataset_split()
    if limit:
        dev_pairs = dev_pairs[:limit]
    return [(load_image(img), load_ground_truth(mask)) for img, mask in dev_pairs]


def evaluate_config(data, config, noise_sigma=None, seed=0):
    """
    Run Pipeline C with one configuration on all images.
    If noise_sigma is given, Gaussian noise with a fixed seed is added first.
    Returns (mean IoU, total processing time in seconds).
    """
    rng = np.random.default_rng(seed)
    ious = []
    start = time.perf_counter()
    for image, ground_truth in data:
        if noise_sigma is not None:
            image = add_gaussian_noise(image, rng, sigma=noise_sigma)
        ious.append(calculate_iou(pipeline_c(image, config)["mask"], ground_truth))
    return float(np.mean(ious)), time.perf_counter() - start


def log_run(author, stage, method, changes, seed, seconds, iou, metric="dev_mean_iou"):
    """Write one row to experiments/experiment_log.csv."""
    log_experiment_run(
        author=author, pipeline="pipeline_c", stage=stage, method=method,
        parameters=json.dumps(changes), random_seed=seed,
        processing_time_s=seconds, metric_name=metric, metric_value=iou,
    )


def run_parameter_study(name, data, author):
    """Change one factor of the reference configuration, one value at a time."""
    stage, factor, values = PARAMETER_STUDIES[name]
    base = dict(REFERENCE)
    if factor == "cutoff_d0":
        base["denoise"] = "butterworth"   # D0 only matters for the frequency filter
    print(f"\n[{name}] {factor} (stage: {stage}), everything else fixed")
    for value in values:
        changes = {factor: value}
        if factor == "cutoff_d0":
            changes["denoise"] = "butterworth"
        iou, seconds = evaluate_config(data, {**base, factor: value})
        log_run(author, stage, f"{factor}={value}", changes, 0, seconds, iou)
        print(f"  {factor} = {value!s:<9} IoU {iou:.4f}  ({seconds:.1f} s)")


def run_ablations(data, author):
    """Answer each ablation question by comparing the reference with one change."""
    reference_iou, reference_s = evaluate_config(data, REFERENCE)
    log_run(author, "all", "reference (final pipeline)", {}, 0, reference_s, reference_iou)
    print(f"\n[ablations] reference (final pipeline) IoU {reference_iou:.4f}")
    for question, stage, changes in ABLATIONS:
        iou, seconds = evaluate_config(data, {**REFERENCE, **changes})
        log_run(author, stage, f"ablation: {question}", changes, 0, seconds, iou)
        print(
            f"  {question:<55} reference {reference_iou:.4f} | changed {iou:.4f}"
            f" | difference {reference_iou - iou:+.4f}"
        )


def run_noise_study(data, author):
    """Final pipeline at 3 Gaussian noise levels x 3 seeds: mean +/- std over seeds."""
    print("\n[noise] final pipeline, Gaussian noise, 3 levels x 3 seeds")
    for sigma in NOISE_SIGMAS:
        ious = []
        for seed in NOISE_SEEDS:
            iou, seconds = evaluate_config(data, REFERENCE, noise_sigma=sigma, seed=seed)
            log_run(author, "all", f"gaussian noise sigma={sigma}",
                    {"noise": "gaussian", "sigma": sigma}, seed, seconds, iou)
            ious.append(iou)
        print(f"  sigma = {sigma:<3} IoU {np.mean(ious):.4f} +/- {np.std(ious):.4f}")


def main():
    """Run the chosen study on the development set and log every run."""
    parser = argparse.ArgumentParser(description="Run experiments on the dev set")
    parser.add_argument("--author", required=True, help="team member running it")
    parser.add_argument(
        "--study", default="all",
        choices=["kernel", "cutoff", "threshold", "se", "ablations", "noise", "all"],
    )
    parser.add_argument("--limit", type=int, help="use only the first N dev images")
    args = parser.parse_args()

    data = load_dev_set(args.limit)
    print(f"Development images: {len(data)} | author: {args.author}")

    studies = ["kernel", "cutoff", "threshold", "se", "ablations", "noise"]
    for study in studies if args.study == "all" else [args.study]:
        if study == "se":
            run_parameter_study("se_size", data, args.author)
            run_parameter_study("se_shape", data, args.author)
        elif study == "ablations":
            run_ablations(data, args.author)
        elif study == "noise":
            run_noise_study(data, args.author)
        else:
            run_parameter_study(study, data, args.author)
    print("\nAll runs logged in experiments/experiment_log.csv")


if __name__ == "__main__":
    main()
