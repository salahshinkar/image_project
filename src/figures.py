# figures.py
# Figures of single methods for the report (development images only, the noise study
# and the failure fix use their own saved results):
#
#   python src/figures.py
#
# Writes experiments/figures/: enhancement.png, frequency.png, restoration.png,
# noise_robustness.png, object_choice.png and failure_stages.png


import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import WORK_SIZE, load_pipeline_config, project_path
from src.data import (
    degrade_image,
    get_image_mask_pairs,
    load_ground_truth,
    load_image,
    resize_image,
    split_dev_test,
)
from src.enhancement import compute_histogram
from src.experiments import restoration_filters
from src.frequency import filter_with_spectra
from src.metrics import calculate_iou, calculate_psnr
from src.pipeline import PIPELINES, enhance, probability_to_mask, unet_probability
from src.plots import (
    plot_enhancement,
    plot_frequency,
    plot_noise_robustness,
    plot_panels,
    plot_restoration,
    plot_stage_rows,
)
from src.utils import to_grayscale

FIGURES = project_path("experiments") / "figures"
ENHANCEMENTS = ["none", "stretch", "gamma", "hist_eq", "clahe", "unsharp"]


def enhancement_figure(image):
    """Every enhancement method of Pipeline C's settings and its histogram."""
    config = load_pipeline_config("pipeline_c")
    images, histograms = {}, {}
    for name in ENHANCEMENTS:
        result = enhance(image, {**config, "enhancement": name})
        title = "original" if name == "none" else name
        images[title], histograms[title] = result, compute_histogram(result)
    plot_enhancement(images, histograms, FIGURES / "enhancement.png")


def frequency_figure(image, cutoff=30, wide_cutoff=60):
    """
    Low-pass filtering in the frequency domain: ideal vs Butterworth (ringing), the
    effect of D0, and the Gaussian low-pass against the equivalent spatial Gaussian.
    """
    gray = to_grayscale(image)
    ideal = filter_with_spectra(gray, "ideal", cutoff)
    butter = filter_with_spectra(gray, "butterworth", cutoff, 2)
    wide = filter_with_spectra(gray, "butterworth", wide_cutoff, 2)
    gauss = filter_with_spectra(gray, "gaussian", cutoff)
    # A Gaussian H(u, v) with D0 is a spatial Gaussian with sigma = N / (2 pi D0)
    sigma = gray.shape[0] / (2 * np.pi * cutoff)
    spatial = cv2.GaussianBlur(gray, (0, 0), sigma)
    difference = np.abs(gauss["output"].astype(int) - spatial.astype(int))
    inner = difference[16:-16, 16:-16]    # the borders differ: the DFT is circular
    row, columns = gray.shape[0] // 2, slice(0, 160)   # across the edge of the border
    profiles = {
        "title": f"Row {row}, columns 0-159: ringing",
        "x": np.arange(gray.shape[1])[columns],
        "lines": {"input": gray[row, columns],
                  f"ideal D0={cutoff}": ideal["output"][row, columns],
                  f"Butterworth D0={cutoff}": butter["output"][row, columns]},
    }
    energy = "high-frequency energy {:.1%} -> {:.1%}"
    rows = [
        [("input (gray)", gray), (f"ideal D0={cutoff}", ideal["output"]),
         (f"Butterworth n=2 D0={cutoff}", butter["output"]),
         (f"Butterworth n=2 D0={wide_cutoff}", wide["output"])],
        [("spectrum (log)", ideal["spectrum_before"]),
         (energy.format(ideal["energy_before"], ideal["energy_after"]),
          ideal["spectrum_after"]),
         (energy.format(butter["energy_before"], butter["energy_after"]),
          butter["spectrum_after"]),
         (energy.format(wide["energy_before"], wide["energy_after"]),
          wide["spectrum_after"])],
        [(f"Gaussian low-pass D0={cutoff}", gauss["output"]),
         (f"spatial Gaussian sigma={sigma:.2f}", spatial),
         (f"|difference| x10 (mean {inner.mean():.2f})",
          np.clip(difference * 10, 0, 255).astype(np.uint8)),
         None],
    ]
    plot_frequency(rows, profiles, FIGURES / "frequency.png")


def restoration_figure(image):
    """Clean, noisy and filtered image for Gaussian and salt-and-pepper noise."""
    filters = restoration_filters()
    chosen = ["median", "arithmetic mean", "butterworth low-pass D0=60"]
    rows = []
    for noise in ("gaussian", "salt_pepper"):
        noisy = degrade_image(image, noise, "medium")
        row = [("clean", image), (f"{noise} (medium) {calculate_psnr(image, noisy):.1f} dB",
                                  noisy)]
        for name in chosen:
            result = filters[name](noisy)
            row.append((f"{name} {calculate_psnr(image, result):.1f} dB", result))
        rows.append(row)
    plot_restoration(rows, FIGURES / "restoration.png")


def noise_figure():
    """Noise robustness of the final pipeline (from experiments/noise_final.csv)."""
    path = project_path("experiments") / "noise_final.csv"
    if not path.exists():
        print("Skipped noise_robustness.png: run python src/experiments.py "
              "--study final_noise first")
        return
    with open(path, encoding="utf-8") as file:
        plot_noise_robustness(list(csv.DictReader(file)), FIGURES / "noise_robustness.png")


def worst_cases(pipeline):
    """Rows of experiments/test/worst_cases.csv of one pipeline (empty if missing)."""
    worst = project_path("experiments") / "test" / "worst_cases.csv"
    if not worst.exists():
        return []
    with open(worst, encoding="utf-8") as file:
        return [row for row in csv.DictReader(file) if row["pipeline"] == pipeline]


def failure_stages_figure():
    """
    Intermediate stages of the worst test image of C and of F in their most common
    failure category. The pipelines are only run again on these two images; nothing is
    evaluated again.
    """
    pairs = {Path(image).stem: (image, mask) for image, mask in get_image_mask_pairs()}
    names = {"roi": "ROI", "channel": "red channel", "denoising": "median 5x5",
             "enhancement": "stretch", "segmentation": "Otsu", "morphology": "morphology",
             "unet": "U-Net probability", "mask": "after morphology"}
    rows = []
    for name, stages in (
            ("pipeline_c", ["roi", "channel", "denoising", "enhancement", "segmentation",
                            "morphology"]),
            ("pipeline_f", ["unet", "threshold", "mask"])):
        cases = worst_cases(name)
        if not cases:
            print("Skipped failure_stages.png: no test results")
            return
        categories = [row["category"] for row in cases]
        common = max(set(categories), key=categories.count)
        case = min((row for row in cases if row["category"] == common),
                   key=lambda row: float(row["iou"]))
        image_path, mask_path = pairs[Path(case["image"]).stem]
        image, truth = load_image(image_path), load_ground_truth(mask_path)
        result = PIPELINES[name](image)
        panels = [(f"{name[-1].upper()}: {common.replace('_', ' ')}", image)]
        for stage in stages:
            if stage == "threshold":    # F before morphology: every object it found
                config = {**load_pipeline_config(name), "refine": False}
                panel = probability_to_mask(result["stages"]["unet"], image.shape[1::-1],
                                            config)
                panels.append((f"p > {config['probability_threshold']}", panel))
                continue
            panel = result["stages"][stage]
            if stage == "unet":
                panel = cv2.resize(panel, image.shape[1::-1])
            panels.append((names[stage], panel))
        iou = calculate_iou(result["mask"], truth)
        panels.append((f"truth (IoU {iou:.2f})", truth))
        rows.append(panels)
    plot_stage_rows(rows, FIGURES / "failure_stages.png")


def object_choice_figure():
    """
    The most common failure of F on its worst test image: the largest object is a
    false region, the most confident one is the polyp. Illustration only: the fix was
    measured on the validation images.
    """
    cases = worst_cases("pipeline_f")
    if not cases:
        print("Skipped object_choice.png: no test results")
        return
    name = min(cases, key=lambda row: float(row["iou"]))["image"]
    pairs = {Path(image).stem: (image, mask) for image, mask in get_image_mask_pairs()}
    image_path, mask_path = pairs[Path(name).stem]
    image, truth = load_image(image_path), load_ground_truth(mask_path)
    probability = unet_probability(resize_image(image, WORK_SIZE))
    config = load_pipeline_config("pipeline_f")
    size = image.shape[1::-1]
    largest = probability_to_mask(probability, size, config)
    confident = probability_to_mask(probability, size,
                                    {**config, "object_choice": "confident"})
    full = cv2.resize(probability, size, interpolation=cv2.INTER_LINEAR)
    plot_panels([
        ("input", image), ("U-Net probability", full),
        (f"largest object IoU {calculate_iou(largest, truth):.2f}", largest),
        (f"most confident IoU {calculate_iou(confident, truth):.2f}", confident),
        ("ground truth", truth),
    ], FIGURES / "object_choice.png")


def main():
    """Make every figure from one development image."""
    parser = argparse.ArgumentParser(description="Figures of single methods")
    parser.add_argument("--image", type=int, default=0,
                        help="position of the image in the development set")
    args = parser.parse_args()
    dev_pairs, _ = split_dev_test()
    image = load_image(dev_pairs[args.image][0])
    print(f"Image: {Path(dev_pairs[args.image][0]).name}")
    enhancement_figure(image)
    frequency_figure(image)
    restoration_figure(image)
    noise_figure()
    object_choice_figure()
    failure_stages_figure()
    print(f"Saved to {FIGURES}")


if __name__ == "__main__":
    main()
