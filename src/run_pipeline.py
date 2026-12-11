# run_pipeline.py
# Single entry point: raw image file -> final pipeline -> mask + measurement + decision
#
# Usage (PowerShell, from image_project root):
#   python src\run_pipeline.py                            # run first image in data/resized_dataset/images
#   python src\run_pipeline.py --limit 5                  # run first 5 images one by one
#   python src\run_pipeline.py --limit 0                  # run all images one by one
#   python src\run_pipeline.py path\to\image.jpg          # run a specific image
#   python src\run_pipeline.py path\to\image.jpg --output mask.png


import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_image
from src.morphology import measure_connected_components
from src.Pipeline_a import IMAGE_SIZE, PIPELINES, load_final_config


def decide(measurement):
    """
    Final decision rule: a polyp is detected if the final mask contains
    at least one object (connected component).
    """
    return "polyp detected" if measurement["count"] > 0 else "no polyp detected"


def run_pipeline(image_path):
    """
    Run the final pipeline (configs/final.json) on one raw image file.

    Steps: load RGB uint8 -> resize to 512x512 (like data.py) -> final pipeline
    -> resize mask back to the original size -> measure objects -> decision.
    Returns the binary 0/1 mask (same height and width as the input image),
    the measurement, the decision, and the time of every stage in ms.
    """
    start = time.perf_counter()
    raw = load_image(image_path)
    height, width = raw.shape[:2]
    image = cv2.resize(raw, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    load_ms = (time.perf_counter() - start) * 1000.0

    pipeline_name, config = load_final_config()
    result = PIPELINES[pipeline_name](image, config)

    start = time.perf_counter()
    mask = cv2.resize(result["mask"], (width, height), interpolation=cv2.INTER_NEAREST)
    measurement = measure_connected_components(mask)
    decision = decide(measurement)
    measure_ms = (time.perf_counter() - start) * 1000.0

    times = {"load_and_resize": load_ms, **result["times_ms"]}
    times["measure_and_decide"] = measure_ms
    times["total"] = sum(times.values())
    return {
        "pipeline": pipeline_name,
        "mask": mask.astype(np.uint8),
        "measurement": measurement,
        "decision": decision,
        "times_ms": times,
    }


def _find_dataset_images(folder, limit=1):
    """Return sorted image paths from a folder (limit <= 0 returns all)."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {folder}. Run src/data.py first or pass an image path."
        )
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No images found in: {folder}")
    return paths if limit <= 0 else paths[:limit]


def _print_result(image_path, result, output_path=None):
    """Print the decision, measurement, and timing for one image."""
    m = result["measurement"]
    print(f"Image      : {image_path}")
    print(f"Pipeline   : {result['pipeline']}")
    print(f"Decision   : {result['decision']}")
    print(f"Objects    : {m['count']}")
    print(f"Total area : {m['total_area_px']} px")
    print(f"Largest    : {m['largest_area_px']} px")
    print(f"BBox (x, y, w, h): {m['bbox']}")
    print("Time per stage (ms):")
    for stage, ms in result["times_ms"].items():
        print(f"  {stage:<20} {ms:8.2f}")

    if output_path:
        cv2.imwrite(str(output_path), result["mask"] * 255)
        print(f"Mask saved to: {output_path}")


def main():
    """Command-line tool: run the final pipeline on one image or dataset images."""
    parser = argparse.ArgumentParser(description="Run the final pipeline on one or more images")
    parser.add_argument(
        "image",
        nargs="?",
        help="path to a raw image or folder (defaults to data/resized_dataset/images)",
    )
    parser.add_argument("--output", help="optional path to save the mask as a PNG (single image)")
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="how many images to run one by one when no single file is given (0 = all)",
    )
    args = parser.parse_args()

    if args.image:
        target = Path(args.image)
        targets = _find_dataset_images(target, args.limit) if target.is_dir() else [target]
    else:
        targets = _find_dataset_images(PROJECT_ROOT / "data" / "resized_dataset" / "images", args.limit)

    for idx, img_path in enumerate(targets):
        if idx > 0:
            print("-" * 50)
        result = run_pipeline(img_path)
        _print_result(img_path, result, output_path=args.output if len(targets) == 1 else None)


if __name__ == "__main__":
    main()
