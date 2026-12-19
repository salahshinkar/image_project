# pipeline.py
# The two baselines and the five pipelines. Every pipeline is one function:
#
#   result = pipeline_c(image)        # image: RGB uint8 0-255
#   result["mask"]                    # uint8 0/1, same height and width as the image
#   result["stages"]                  # output of every stage, for figures
#   result["times_ms"]                # time of every stage
#
#   A  channel -> enhancement -> Otsu inside the ROI
#   B  channel -> denoising -> enhancement -> Otsu inside the ROI
#   C  B (without highlights) -> morphology, hole filling, largest object
#   D  features -> Logistic Regression probability -> threshold -> morphology of C
#   F  U-Net probability -> threshold -> morphology of C
#
# The parameters are in configs/pipeline_<name>.json. The optional config argument
# replaces some of them, for example pipeline_c(image, {"se_size": 5}).


import time

import cv2
import numpy as np

from src import logistic_regression
from src.config import SETTINGS, WORK_SIZE, load_pipeline_config
from src.data import resize_image
from src.enhancement import (
    apply_clahe,
    contrast_stretching,
    gaussian_smoothing,
    gradient_sharpening,
    histogram_equalization,
    image_negative,
    laplacian_sharpening,
    log_transform,
    power_law_transform,
    unsharp_mask,
)
from src.frequency import apply_frequency_filter
from src.morphology import keep_most_confident_object, refine_mask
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
    roi_mask,
)
from src.utils import to_grayscale


class StageRunner:
    """Runs the stages of one pipeline and keeps the output and time of each."""

    def __init__(self):
        """Start with no stages and no stage times."""
        self.stages, self.times_ms = {}, {}

    def run(self, name, function, *args):
        """Run one stage, record it, and return its output."""
        start = time.perf_counter()
        output = function(*args)
        self.times_ms[name] = (time.perf_counter() - start) * 1000.0
        self.stages[name] = output
        return output

    def result(self, mask):
        """Return the dictionary that every pipeline returns."""
        return {"mask": mask, "stages": self.stages, "times_ms": self.times_ms}


def merge_config(name, changes):
    """Return the parameters of a pipeline with optional changes."""
    return {**load_pipeline_config(name), **(changes or {})}


def choose(methods, name):
    """Run the method called name from a {name: function} dictionary."""
    if name not in methods:
        raise ValueError(f"Unknown method {name!r}, choose one of {list(methods)}")
    return methods[name]()


# Stages


def select_channel(image, channel):
    """Return the uint8 channel used for segmentation: "red" or "gray"."""
    return choose({
        "red": lambda: image[..., 0].copy(),
        "gray": lambda: to_grayscale(image),
    }, channel)


def denoise(image, config):
    """Apply the noise filter named by config["denoise"]."""
    size = config["kernel_size"]
    return choose({
        "none": lambda: image.copy(),
        "mean": lambda: arithmetic_mean_filter(image, size),
        "gaussian": lambda: gaussian_smoothing(image, size),
        "median": lambda: median_filter(image, size),
        "alpha_trimmed": lambda: alpha_trimmed_mean_filter(
            image, size, config["alpha_trim"]
        ),
        "butterworth": lambda: apply_frequency_filter(
            image, "butterworth", config["cutoff_d0"], config["order"]
        ),
    }, config["denoise"])


def enhance(image, config):
    """Apply the enhancement named by config["enhancement"]."""
    return choose({
        "none": lambda: image.copy(),
        "negative": lambda: image_negative(image),
        "log": lambda: log_transform(image),
        "gamma": lambda: power_law_transform(image, config["gamma"]),
        "stretch": lambda: contrast_stretching(image),
        "hist_eq": lambda: histogram_equalization(image),
        "clahe": lambda: apply_clahe(
            image, config["clip_limit"], config["tile_grid_size"]
        ),
        "laplacian": lambda: laplacian_sharpening(image),
        "gradient": lambda: gradient_sharpening(image),
        "unsharp": lambda: unsharp_mask(image),
    }, config["enhancement"])


def segment(image, valid, config):
    """Apply the method named by config["segmentation"] inside the valid region."""
    mask = choose({
        "global": lambda: global_threshold(image, config["global_threshold"]),
        "otsu": lambda: otsu_threshold(image, valid)[1],
        "adaptive": lambda: adaptive_threshold(image, config["block_size"], config["c"]),
        "edge": lambda: edge_based_segmentation(image, config["detector"]),
    }, config["segmentation"])
    return mask * valid


def refine(mask, config):
    """Clean a mask with the morphology settings of a configuration."""
    return refine_mask(
        mask, config["op_order"], config["se_shape"], config["se_size"],
        config["min_area"], config["fill_holes"], config["keep_largest"],
    )


def probability_to_mask(probability, size, config):
    """
    Turn a probability map (D and F) into a 0/1 mask of size (width, height):
    resize, threshold, then the morphology of Pipeline C if "refine" is on.
    The object kept is the largest one, or with object_choice "confident" the one
    with the highest mean probability.
    """
    full = cv2.resize(probability, size, interpolation=cv2.INTER_LINEAR)
    mask = (full > config["probability_threshold"]).astype(np.uint8)
    if not config["refine"]:
        return mask
    if config.get("object_choice", "largest") == "largest":
        return refine(mask, config)
    if config["object_choice"] != "confident":
        raise ValueError(f"unknown object_choice {config['object_choice']!r}")
    mask = refine(mask, {**config, "keep_largest": False})
    return keep_most_confident_object(mask, full)


# Baselines


def trivial_baseline(image):
    """Fixed global threshold on the raw gray image."""
    runner = StageRunner()
    threshold = SETTINGS["baselines"]["threshold"]
    return runner.result(runner.run("threshold", global_threshold, image, threshold))


def simple_baseline(image):
    """Otsu threshold followed by one opening."""
    runner = StageRunner()
    _, mask = runner.run("otsu", otsu_threshold, image)
    size = SETTINGS["baselines"]["opening_size"]
    return runner.result(runner.run("opening", refine_mask, mask, "open", "rect", size))


# Classical pipelines


def pipeline_a(image, config=None):
    """Select a channel, enhance the contrast, then threshold inside the ROI."""
    cfg = merge_config("pipeline_a", config)
    runner = StageRunner()
    valid = runner.run("roi", roi_mask, image, cfg)
    channel = runner.run("channel", select_channel, image, cfg["channel"])
    enhanced = runner.run("enhancement", enhance, channel, cfg)
    return runner.result(runner.run("segmentation", segment, enhanced, valid, cfg))


def denoise_and_segment(image, cfg, runner):
    """
    The stages shared by B and C. Noise is removed before the enhancement, so the
    enhancement does not amplify it.
    """
    valid = runner.run("roi", roi_mask, image, cfg)
    channel = runner.run("channel", select_channel, image, cfg["channel"])
    denoised = runner.run("denoising", denoise, channel, cfg)
    enhanced = runner.run("enhancement", enhance, denoised, cfg)
    return runner.run("segmentation", segment, enhanced, valid, cfg)


def pipeline_b(image, config=None):
    """Remove noise, enhance the contrast, then threshold inside the ROI."""
    cfg = merge_config("pipeline_b", config)
    runner = StageRunner()
    return runner.result(denoise_and_segment(image, cfg, runner))


def pipeline_c(image, config=None):
    """Pipeline B with highlights excluded, followed by morphological refinement."""
    cfg = merge_config("pipeline_c", config)
    runner = StageRunner()
    mask = denoise_and_segment(image, cfg, runner)
    return runner.result(runner.run("morphology", refine, mask, cfg))


# Learned pipelines


def logistic_regression_probability(features, valid):
    """Polyp probability of every pixel; 0 outside the ROI."""
    model = logistic_regression.load_model()
    return logistic_regression.predict_probability(features, model) * valid


def pipeline_d(image, config=None):
    """Classify every pixel with Logistic Regression, then clean the mask."""
    cfg = merge_config("pipeline_d", config)
    runner = StageRunner()
    small = runner.run("resize", resize_image, image, WORK_SIZE)
    valid = runner.run("roi", roi_mask, small, cfg)
    features = runner.run(
        "features", logistic_regression.extract_features, small, valid, cfg
    )
    probability = runner.run(
        "classification", logistic_regression_probability, features, valid
    )
    size = image.shape[1::-1]
    return runner.result(runner.run("mask", probability_to_mask, probability, size, cfg))


def unet_probability(image):
    """Polyp probability of every pixel from the trained U-Net."""
    from src import unet    # imported here: the other pipelines do not need TensorFlow

    return unet.predict_probability(image[None], unet.load_model())[0]


def pipeline_f(image, config=None):
    """Segment the image with the trained U-Net (optionally after a median filter),
    then clean the mask."""
    cfg = merge_config("pipeline_f", config)
    runner = StageRunner()
    if cfg["prefilter"]:    # optional median filter against noise (noise study)
        image = runner.run("prefilter", median_filter, image, cfg["prefilter_size"])
    small = runner.run("resize", resize_image, image, WORK_SIZE)
    probability = runner.run("unet", unet_probability, small)
    size = image.shape[1::-1]
    return runner.result(runner.run("mask", probability_to_mask, probability, size, cfg))


BASELINES = {"trivial_baseline": trivial_baseline, "simple_baseline": simple_baseline}
CLASSICAL_PIPELINES = {
    "pipeline_a": pipeline_a, "pipeline_b": pipeline_b, "pipeline_c": pipeline_c,
}
LEARNED_PIPELINES = {"pipeline_d": pipeline_d, "pipeline_f": pipeline_f}
PIPELINES = {**CLASSICAL_PIPELINES, **LEARNED_PIPELINES}
