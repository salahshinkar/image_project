# logistic_regression.py
# Pipeline D model: pixel features and Logistic Regression prediction in NumPy
# Training is in train.py


from functools import lru_cache

import cv2
import numpy as np

from src.config import project_path, read_json
from src.enhancement import contrast_stretching
from src.segmentation import sobel_gradient

MODEL_PATH = project_path("models") / "pipeline_d_logreg.json"

# "small" and "large" are the two Gaussian sigmas of configs/pipeline_d.json
FEATURE_NAMES = (
    "red", "green", "blue", "lab_l", "lab_a", "lab_b", "saturation", "red_stretched",
    "red_blur_small", "red_blur_large", "lab_a_blur_small", "lab_a_blur_large",
    "red_minus_blur", "lab_a_minus_blur", "local_std", "gradient",
    "red_relative", "lab_a_relative", "x", "y", "radius",
)


def extract_features(image, valid, config):
    """
    Compute one feature vector per pixel of an RGB uint8 image.
    - colour: RGB, Lab, saturation, contrast-stretched red
    - context: two Gaussian blurs and the difference from the large one
    - texture: local standard deviation and Sobel gradient
    - relative colour: z-score against the valid pixels of the same image
    - position: x, y in [-1, 1] and the distance from the centre
    All borders use reflection. Returns float32 (H, W, number of features).
    """
    rgb = image.astype(np.float32) / 255.0
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    red, lab_a = rgb[..., 0], lab[..., 1]

    def relative(channel):
        """Standardise a channel with the mean and std inside the valid region."""
        inside = channel[valid > 0] if np.any(valid) else channel
        return (channel - inside.mean()) / (inside.std() + 1e-6)

    small, large = config["blur_sigmas"]
    red_small, red_large = (cv2.GaussianBlur(red, (0, 0), s) for s in (small, large))
    a_small, a_large = (cv2.GaussianBlur(lab_a, (0, 0), s) for s in (small, large))
    window = (config["texture_window"], config["texture_window"])
    mean = cv2.blur(gray, window)
    local_std = np.sqrt(np.maximum(cv2.blur(gray * gray, window) - mean * mean, 0))
    height, width = gray.shape
    y, x = np.meshgrid(
        np.linspace(-1, 1, height), np.linspace(-1, 1, width), indexing="ij"
    )
    features = (
        red, rgb[..., 1], rgb[..., 2], lab[..., 0], lab_a, lab[..., 2], hsv[..., 1],
        contrast_stretching(image[..., 0]) / 255.0,
        red_small, red_large, a_small, a_large, red - red_large, lab_a - a_large,
        local_std, sobel_gradient(image) / 255.0,
        relative(red), relative(lab_a), x, y, np.hypot(x, y),
    )
    return np.stack(features, axis=-1).astype(np.float32)


@lru_cache(maxsize=1)
def load_model():
    """Load the trained coefficients once."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Train it with src/train.py")
    data = read_json(MODEL_PATH)
    if tuple(data["features"]) != FEATURE_NAMES:
        raise ValueError("The saved model uses other features. Train Pipeline D again.")
    return {
        key: np.array(data[key], dtype=np.float32)
        for key in ("mean", "scale", "coef", "intercept")
    }


def predict_probability(features, model):
    """p = 1 / (1 + exp(-(w . z + b))) with standardized features z = (x - mean) / scale."""
    z = (features - model["mean"]) / model["scale"]
    return 1.0 / (1.0 + np.exp(-(z @ model["coef"] + model["intercept"])))
