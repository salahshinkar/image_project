# train.py
# Training of the learned pipelines: D (Logistic Regression) and F (U-Net)
#
#   python src/train.py --pipeline d --author "Name"
#   python src/train.py --pipeline f --author "Name"
#
# The weights are fitted on the training images. Everything else (regularization, best
# epoch, probability threshold, morphology on/off) is chosen on the validation images.
# The test images are never used here. Settings: configs/pipeline_d.json, pipeline_f.json


import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import logistic_regression
from src.config import (
    CONFIG_DIR,
    IMAGE_SIZE,
    SETTINGS,
    WORK_SIZE,
    load_pipeline_config,
    project_path,
    read_json,
    write_json,
)
from src.data import load_ground_truth, load_work_arrays, split_train_val
from src.experiment_log import log_experiment, save_csv
from src.metrics import calculate_iou
from src.pipeline import probability_to_mask
from src.plots import plot_training_history
from src.segmentation import roi_mask

SEED = SETTINGS["learning"]["seed"]
TRAINING_DIR = project_path("experiments") / "training"


# Shared by both models


def choose_threshold(probabilities, val_pairs, config):
    """
    Try every probability threshold with and without morphology on the validation
    images. Returns the tested combinations, best mean IoU first.
    """
    truths = [load_ground_truth(mask) for _, mask in val_pairs]
    rows = []
    for use_morphology in (False, True):
        for threshold in SETTINGS["learning"]["probability_thresholds"]:
            choice = {"probability_threshold": threshold, "refine": use_morphology}
            settings = {**config, **choice}
            ious = [
                calculate_iou(probability_to_mask(probability, IMAGE_SIZE, settings), truth)
                for probability, truth in zip(probabilities, truths)
            ]
            rows.append({**choice, "val_iou": float(np.mean(ious))})
    return sorted(rows, key=lambda row: -row["val_iou"])


def save_selection(name, best, notes):
    """Store the chosen threshold and morphology switch in the pipeline's config file."""
    path = CONFIG_DIR / f"{name}.json"
    data = read_json(path)
    for key in ("probability_threshold", "refine"):
        data["config"][key] = best[key]
    data["notes"] = {
        **notes, "selected_on": "validation part of the development set",
        "val_iou_mean": round(best["val_iou"], 4),
    }
    write_json(path, data)


# Pipeline D: Logistic Regression


def sample_pixels(images, masks, config, pixels_per_image):
    """Return features and labels of random valid pixels of every training image."""
    rng = np.random.default_rng(SEED)
    rows, labels = [], []
    for image, mask in zip(images, masks):
        valid = roi_mask(image, config)
        index = np.flatnonzero(valid)
        index = rng.choice(index, min(pixels_per_image, index.size), replace=False)
        features = logistic_regression.extract_features(image, valid, config)
        rows.append(features.reshape(-1, features.shape[-1])[index])
        labels.append(mask.ravel()[index])
    return np.concatenate(rows), np.concatenate(labels)


def fit_logistic_regression(features, labels, alpha, max_iter):
    """Standardize the features and fit a class-balanced model with L2 strength alpha."""
    from sklearn.linear_model import LogisticRegression

    mean, scale = features.mean(axis=0), features.std(axis=0) + 1e-6
    classifier = LogisticRegression(
        alpha=alpha, class_weight="balanced", max_iter=max_iter
    )
    classifier.fit((features - mean) / scale, labels)
    return {
        "mean": mean,
        "scale": scale,
        "coef": classifier.coef_[0].astype(np.float32),
        "intercept": np.float32(classifier.intercept_[0]),
    }


def train_logistic_regression(author):
    """Fit one model per alpha and keep the one with the best validation IoU."""
    config = load_pipeline_config("pipeline_d")
    settings = read_json(CONFIG_DIR / "pipeline_d.json")["training"]
    train_pairs, val_pairs = split_train_val()
    images, masks = load_work_arrays(train_pairs)
    features, labels = sample_pixels(images, masks, config, settings["pixels_per_image"])
    print(f"train {len(train_pairs)} images, {len(labels)} pixels | val {len(val_pairs)}")

    models = {}
    seconds = {}
    for alpha in settings["alphas"]:
        start = time.perf_counter()
        models[alpha] = fit_logistic_regression(
            features, labels, alpha, settings["max_iter"]
        )
        seconds[alpha] = time.perf_counter() - start

    # One pass over the validation images gives the probability maps of every model
    maps = {alpha: [] for alpha in models}
    for image in load_work_arrays(val_pairs)[0]:
        valid = roi_mask(image, config)
        x = logistic_regression.extract_features(image, valid, config)
        for alpha, model in models.items():
            maps[alpha].append(logistic_regression.predict_probability(x, model) * valid)

    tested = []
    for alpha in models:
        rows = choose_threshold(maps[alpha], val_pairs, config)
        tested += [{"alpha": alpha, **row} for row in rows]
        print(f"alpha {alpha:<8} val IoU {rows[0]['val_iou']:.4f}")
        log_experiment(
            author, "pipeline_d", "classification", f"logistic regression alpha={alpha}",
            {"alpha": alpha, **rows[0]}, SEED, seconds[alpha],
            "val_mean_iou", rows[0]["val_iou"],
        )

    best = max(tested, key=lambda row: row["val_iou"])
    write_json(logistic_regression.MODEL_PATH, {
        "features": logistic_regression.FEATURE_NAMES,
        **{key: value.tolist() for key, value in models[best["alpha"]].items()},
    })
    save_csv(tested, TRAINING_DIR / "logreg_validation.csv")
    save_selection("pipeline_d", best, {
        "alpha": best["alpha"], "train_images": len(train_pairs),
        "val_images": len(val_pairs),
    })
    print(f"Saved: {best}")


# Pipeline F: U-Net (TensorFlow is imported only when it is needed)


def random_transforms(tf, count, settings):
    """
    Random flip + rotation + zoom + shift about the image centre: 8 numbers per image
    in the format of ImageProjectiveTransformV3 (output pixel -> input pixel).
    """
    width, height = WORK_SIZE
    angle = tf.random.uniform([count], -math.pi, math.pi)
    zoom = tf.random.uniform([count], *settings["zoom"])
    flip = tf.where(tf.random.uniform([count]) < 0.5, -1.0, 1.0)
    cos, sin = tf.cos(angle) * zoom, tf.sin(angle) * zoom
    cx, cy = (width - 1) / 2, (height - 1) / 2
    limit = settings["shift"]
    shift_x = tf.random.uniform([count], -limit, limit) * width
    shift_y = tf.random.uniform([count], -limit, limit) * height
    a, b, c, d = cos * flip, -sin, sin * flip, cos
    zero = tf.zeros([count])
    return tf.stack([
        a, b, cx - a * cx - b * cy + shift_x,
        c, d, cy - c * cx - d * cy + shift_y, zero, zero,
    ], axis=1)


def augment(images, masks, settings):
    """
    Change one training batch at random: image and mask move together, then the
    contrast, brightness and colour of the image change.
    """
    import tensorflow as tf

    count = tf.shape(images)[0]
    transforms = random_transforms(tf, count, settings)

    def warp(batch, interpolation):
        """Apply the batch's random affine transforms with the given interpolation."""
        return tf.raw_ops.ImageProjectiveTransformV3(
            images=batch, transforms=transforms, output_shape=WORK_SIZE[::-1],
            fill_value=0.0, interpolation=interpolation, fill_mode="CONSTANT",
        )

    images = warp(images + 1.0, "BILINEAR") - 1.0       # outside the image = black
    masks = warp(masks, "NEAREST")
    contrast = tf.random.uniform([count, 1, 1, 1], *settings["contrast"])
    limit = settings["brightness"]
    brightness = tf.random.uniform([count, 1, 1, 1], -limit, limit)
    tint = tf.random.uniform([count, 1, 1, 3], -settings["tint"], settings["tint"])
    return tf.clip_by_value(images * contrast + brightness + tint, -1.0, 1.0), masks


def segmentation_loss(target, probability):
    """Binary cross-entropy + soft Dice loss (Dice handles the small polyp area)."""
    import tensorflow as tf

    axes = (1, 2, 3)
    intersection = tf.reduce_sum(target * probability, axis=axes)
    total = tf.reduce_sum(target, axis=axes) + tf.reduce_sum(probability, axis=axes)
    dice = (2.0 * intersection + 1.0) / (total + 1.0)
    entropy = tf.keras.losses.binary_crossentropy(target, probability)
    return tf.reduce_mean(entropy, axis=(1, 2)) + 1.0 - dice


def iou(target, probability):
    """IoU of every image of a batch at threshold 0.5 (Keras averages them)."""
    import tensorflow as tf

    predicted, actual = probability > 0.5, target > 0.5
    intersection = tf.math.count_nonzero(predicted & actual, (1, 2, 3), dtype=tf.float32)
    union = tf.math.count_nonzero(predicted | actual, (1, 2, 3), dtype=tf.float32)
    return tf.math.divide_no_nan(intersection, union)


def make_datasets(unet, train_arrays, val_arrays, settings):
    """Return (train, val) tf.data sets; only train is shuffled and augmented."""
    tf, batch_size = unet.tf, settings["batch_size"]

    def prepare(images, masks):
        """Scale the images to [-1, 1] and give the masks a channel axis."""
        return unet.scale_images(images), tf.cast(masks, tf.float32)[..., None]

    train_set = (
        tf.data.Dataset.from_tensor_slices(train_arrays)
        .shuffle(len(train_arrays[0]), seed=SEED)
        .batch(batch_size, drop_remainder=True).map(prepare)
        .map(lambda x, y: augment(x, y, settings["augmentation"])).prefetch(2)
    )
    val_set = (
        tf.data.Dataset.from_tensor_slices(val_arrays)
        .batch(batch_size).map(prepare).cache()
    )
    return train_set, val_set


def compile_unet(unet, settings, steps):
    """Build the U-Net with AdamW and a warm-up + cosine learning rate."""
    optimizers, rate = unet.keras.optimizers, settings["learning_rate"]
    schedule = optimizers.schedules.CosineDecay(
        rate / 10, steps, warmup_target=rate,
        warmup_steps=int(steps * settings["warmup_fraction"]),
    )
    model = unet.build_unet(settings["base_channels"], settings["dropout"])
    model.compile(
        optimizer=optimizers.AdamW(schedule, weight_decay=settings["weight_decay"]),
        loss=segmentation_loss, metrics=[iou], jit_compile=False,
    )
    return model


def train_unet(author, epochs=None):
    """Train the U-Net and keep the epoch with the best validation IoU."""
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "1"       # faster training, see unet.py
    from src import unet

    keras = unet.keras
    keras.utils.set_random_seed(SEED)
    config = load_pipeline_config("pipeline_f")
    settings = read_json(CONFIG_DIR / "pipeline_f.json")["training"]
    epochs, batch_size = epochs or settings["epochs"], settings["batch_size"]

    train_pairs, val_pairs = split_train_val()
    val_arrays = load_work_arrays(val_pairs)
    train_set, val_set = make_datasets(
        unet, load_work_arrays(train_pairs), val_arrays, settings
    )
    model = compile_unet(unet, settings, len(train_set) * epochs)
    print(f"train {len(train_pairs)} | val {len(val_pairs)} | "
          f"parameters {model.count_params():,} | "
          f"GPUs {len(unet.tf.config.list_physical_devices('GPU'))}", flush=True)

    unet.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    history = model.fit(
        train_set, validation_data=val_set, epochs=epochs, verbose=2, shuffle=False,
        callbacks=[keras.callbacks.ModelCheckpoint(
            unet.MODEL_PATH, monitor="val_iou", mode="max", save_best_only=True
        )],
    ).history
    seconds = time.perf_counter() - start
    curve = [
        {
            "epoch": i + 1, "train_loss": history["loss"][i],
            "val_loss": history["val_loss"][i], "val_iou": history["val_iou"][i],
        }
        for i in range(epochs)
    ]
    save_csv(curve, TRAINING_DIR / "unet_history.csv")
    plot_training_history(curve, TRAINING_DIR / "unet_training.png")

    # Save the best epoch again without the optimizer state (3x smaller file)
    keras.saving.load_model(unet.MODEL_PATH, compile=False).save(unet.MODEL_PATH)
    unet.load_model.cache_clear()
    probabilities = np.concatenate([
        unet.predict_probability(val_arrays[0][i:i + batch_size], unet.load_model())
        for i in range(0, len(val_pairs), batch_size)
    ])
    rows = choose_threshold(probabilities, val_pairs, config)
    best, best_epoch = rows[0], int(np.argmax(history["val_iou"])) + 1
    save_csv(rows, TRAINING_DIR / "unet_validation.csv")
    save_selection("pipeline_f", best, {
        "best_epoch": best_epoch, "parameters": model.count_params(),
        "train_images": len(train_pairs), "val_images": len(val_pairs),
    })
    log_experiment(
        author, "pipeline_f", "cnn", "U-Net",
        {**settings, "epochs": epochs, "best_epoch": best_epoch, **best},
        SEED, seconds, "val_mean_iou", best["val_iou"],
    )
    print(f"Best epoch {best_epoch}: {best} | {seconds:.0f} s")


def main():
    """Command line: train one learned pipeline."""
    parser = argparse.ArgumentParser(description="Train Pipeline D or F")
    parser.add_argument("--pipeline", choices=["d", "f"], required=True)
    parser.add_argument("--author", required=True, help="team member running it")
    parser.add_argument("--epochs", type=int, help="U-Net epochs (default: config file)")
    args = parser.parse_args()
    if args.pipeline == "d":
        train_logistic_regression(args.author)
    else:
        train_unet(args.author, args.epochs)


if __name__ == "__main__":
    main()
