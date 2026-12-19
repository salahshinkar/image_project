# metrics.py
# Image quality (MSE, PSNR), segmentation scores (IoU, Dice, precision, recall) and the
# absolute count error
# Hand-worked examples: tests/test_metrics.py


import numpy as np


def calculate_mse(original, processed):
    """Mean squared error of two images with the same shape."""
    original = np.asarray(original, dtype=np.float64)
    processed = np.asarray(processed, dtype=np.float64)
    if original.shape != processed.shape:
        raise ValueError("Images must have the same shape")
    return float(np.mean((original - processed) ** 2))


def calculate_psnr(original, processed, max_pixel=255):
    """PSNR = 10 log10(max_pixel^2 / MSE) in dB; infinite for identical images."""
    mse = calculate_mse(original, processed)
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(max_pixel ** 2 / mse))


def segmentation_scores(predicted_mask, ground_truth_mask):
    """
    Compare two binary masks pixel by pixel.
    IoU = TP / (TP + FP + FN), Dice = 2 TP / (2 TP + FP + FN),
    precision = TP / (TP + FP), recall = TP / (TP + FN).
    A score is 1 when its denominator is 0, for example two empty masks.
    """
    predicted = np.asarray(predicted_mask) > 0
    actual = np.asarray(ground_truth_mask) > 0
    if predicted.shape != actual.shape:
        raise ValueError("Masks must have the same shape")
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted)) - tp
    fn = int(np.count_nonzero(actual)) - tp

    def ratio(numerator, denominator):
        """Divide, and return 1.0 when both masks are empty (denominator 0)."""
        return numerator / denominator if denominator else 1.0

    return {
        "iou": ratio(tp, tp + fp + fn),
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
    }


def calculate_iou(predicted_mask, ground_truth_mask):
    """Intersection over Union, the primary metric: |A and B| / |A or B|."""
    return segmentation_scores(predicted_mask, ground_truth_mask)["iou"]


def count_error(predicted_count, true_count):
    """Absolute count error: |predicted number of objects - true number of objects|."""
    return abs(int(predicted_count) - int(true_count))
