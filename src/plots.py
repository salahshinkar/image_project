# plots.py
# All saved figures. No image processing and no metrics are computed here


import matplotlib.pyplot as plt
import numpy as np

from src.config import SETTINGS
from src.data import load_ground_truth, load_image

LABELS = {
    "trivial_baseline": "Trivial baseline",
    "simple_baseline": "Simple baseline",
    "pipeline_a": "A: Otsu",
    "pipeline_b": "B: A + median",
    "pipeline_c": "C: B + morphology",
    "pipeline_d": "D: Logistic Regression",
    "pipeline_f": "F: U-Net",
}
BLUE, ORANGE = "#257de0", "#f47230"
BASELINE_GRAY, INK, MUTED, GRID = "#c2c2c2", "#191919", "#666666", "#e7e7e7"


# Shared helpers


def style_axis(axis, title, grid="x"):
    """Left title, light grid, no frame."""
    axis.set_title(title, loc="left", color=INK, fontsize=11)
    axis.spines[:].set_visible(False)
    axis.tick_params(colors=MUTED, length=0)
    axis.grid(axis=grid, color=GRID, linewidth=1)
    axis.set_axisbelow(True)


def save_figure(figure, path, dpi=150):
    """Save and close a figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)


def bar_colors(names):
    """Gray for the baselines, blue for the pipelines."""
    return [BASELINE_GRAY if "baseline" in name else BLUE for name in names]


def draw_bars(axis, names, values, text_format):
    """Horizontal bar per pipeline with its value at the end."""
    axis.barh([LABELS[name] for name in names], values, height=0.55,
              color=bar_colors(names))
    for row, value in enumerate(values):
        axis.annotate(format(value, text_format), (value, row), xytext=(5, 0),
                      textcoords="offset points", va="center", color=INK, fontsize=9)


def show_panel(axis, title, panel):
    """Show an RGB image, a gray image or a 0/1 mask without ticks."""
    is_mask = panel.ndim == 2 and panel.max() <= 1
    axis.imshow(panel, cmap="gray", vmin=0, vmax=1 if is_mask else 255)
    axis.set_title(title, fontsize=10, color=INK)
    axis.set_xticks([])
    axis.set_yticks([])


# Comparison of the pipelines


def plot_metrics(summaries, path):
    """One panel per metric, one bar per pipeline."""
    names = [s["pipeline"] for s in summaries]
    metrics = (("iou", "IoU"), ("dice", "Dice"), ("precision", "Precision"),
               ("recall", "Recall"))
    figure, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
    for axis, (key, title) in zip(axes, metrics):
        draw_bars(axis, names, [s[f"{key}_mean"] for s in summaries], ".2f")
        axis.set_xlim(0, 1.12)
        axis.set_xticks([0, 0.5, 1])
        style_axis(axis, title)
    axes[0].invert_yaxis()
    figure.suptitle(f"Mean score per image ({summaries[0]['images']} images)",
                    x=0.01, ha="left", color=INK)
    save_figure(figure, path)


def plot_iou_distribution(results, path):
    """Box plot of the IoU per image of every pipeline."""
    names = list(results)
    figure, axis = plt.subplots(figsize=(8.5, 4))
    boxes = axis.boxplot(
        [[row["iou"] for row in results[name]] for name in names],
        orientation="horizontal", widths=0.5, patch_artist=True,
        medianprops={"color": INK, "linewidth": 2}, boxprops={"linewidth": 0},
        whiskerprops={"color": MUTED}, capprops={"color": MUTED},
        flierprops={"marker": "o", "markersize": 3, "markeredgecolor": MUTED},
    )
    for box, color in zip(boxes["boxes"], bar_colors(names)):
        box.set_facecolor(color)
    axis.set_yticks(range(1, len(names) + 1), [LABELS[name] for name in names])
    axis.invert_yaxis()
    axis.set_xlabel("IoU per image", color=MUTED)
    style_axis(axis, "Spread of IoU: box = middle 50 % of the images, line = median")
    save_figure(figure, path)


def plot_times(summaries, path):
    """Mean processing time per image."""
    values = [s["time_ms_mean"] for s in summaries]
    figure, axis = plt.subplots(figsize=(8.5, 3.6))
    draw_bars(axis, [s["pipeline"] for s in summaries], values, ".1f")
    axis.set_xlim(0, max(values) * 1.12)
    axis.invert_yaxis()
    axis.set_xlabel("ms per image", color=MUTED)
    style_axis(axis, "Mean processing time, all pipelines on the CPU")
    save_figure(figure, path)


def plot_failures(cases, path):
    """Number of worst images in every failure category, one panel per pipeline."""
    names = list(dict.fromkeys(case["pipeline"] for case in cases))
    categories = sorted({case["category"] for case in cases})
    figure, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 3.4), sharey=True)
    for axis, name in zip(axes, names):
        found = [case["category"] for case in cases if case["pipeline"] == name]
        counts = [found.count(category) for category in categories]
        axis.barh([c.replace("_", " ") for c in categories], counts, height=0.55,
                  color=BLUE)
        for row, count in enumerate(counts):
            axis.annotate(str(count), (count, row), xytext=(5, 0), va="center",
                          textcoords="offset points", color=INK, fontsize=9)
        axis.set_xlim(0, SETTINGS["evaluation"]["worst_images"] * 1.12)
        style_axis(axis, LABELS[name])
    axes[0].invert_yaxis()
    figure.suptitle("Failure categories of the worst images", x=0.01, ha="left", color=INK)
    save_figure(figure, path)


def plot_examples(pairs, results, pipelines, path):
    """
    Input, ground truth and every mask for a few images. The images are not picked by
    hand: they sit at fixed percentiles of the IoU averaged over the pipelines.
    """
    average = np.mean([[row["iou"] for row in results[name]] for name in pipelines], axis=0)
    order = np.argsort(average)
    percentiles = SETTINGS["evaluation"]["example_percentiles"]
    columns = len(pipelines) + 2
    figure, axes = plt.subplots(
        len(percentiles), columns, figsize=(2.15 * columns, 2.2 * len(percentiles))
    )
    for axis_row, percentile in zip(axes, percentiles):
        index = order[round(percentile / 100 * (len(order) - 1))]
        image = load_image(pairs[index][0])
        show_panel(axis_row[0], "Input", image)
        show_panel(axis_row[1], "Ground truth", load_ground_truth(pairs[index][1]))
        for axis, (name, function) in zip(axis_row[2:], pipelines.items()):
            title = f"{name[-1].upper()}: IoU {results[name][index]['iou']:.2f}"
            show_panel(axis, title, function(image)["mask"])
        axis_row[0].set_ylabel(f"{percentile}th percentile", color=MUTED)
    figure.suptitle("Examples from hard (top) to easy (bottom)", x=0.01, ha="left", color=INK)
    save_figure(figure, path, dpi=110)


# Training


def plot_training_history(history, path):
    """U-Net loss (train and validation) and validation IoU per epoch."""
    epochs = [int(row["epoch"]) for row in history]
    train_loss, val_loss, val_iou = (
        [float(row[key]) for row in history] for key in ("train_loss", "val_loss", "val_iou")
    )
    best = int(np.argmax(val_iou))
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    left.plot(epochs, train_loss, color=BLUE, linewidth=2, label="Train (augmented)")
    left.plot(epochs, val_loss, color=ORANGE, linewidth=2, label="Validation")
    left.legend(frameon=False, labelcolor=MUTED)
    style_axis(left, "Loss (cross-entropy + Dice)", grid="y")
    right.plot(epochs, val_iou, color=ORANGE, linewidth=2)
    right.plot(epochs[best], val_iou[best], "o", color=ORANGE, markersize=9,
               markeredgecolor="white", markeredgewidth=2)
    right.annotate(f"saved: epoch {epochs[best]}, IoU {val_iou[best]:.3f}",
                   (epochs[best], val_iou[best]), xytext=(0, -28),
                   textcoords="offset points", ha="right", color=INK, fontsize=9)
    right.set_ylim(0, 1)
    style_axis(right, "Validation IoU (threshold 0.5)", grid="y")
    for axis in (left, right):
        axis.set_xlabel("Epoch", color=MUTED)
    save_figure(figure, path)


# Figures of single methods (src/figures.py computes what they show)


def plot_enhancement(images, histograms, path):
    """Every enhancement result (top) and its gray-level histogram (bottom, cut above
    the tissue so that the black-border bar does not hide it)."""
    figure, axes = plt.subplots(2, len(images), figsize=(2.6 * len(images), 5.2))
    for column, name in enumerate(images):
        show_panel(axes[0, column], name, images[name])
        axis = axes[1, column]
        axis.bar(np.arange(256), histograms[name], width=1.0, color=BLUE)
        axis.set_xlim(0, 255)
        # the black border (gray <= 20) is a tall bar near 0: cut it off
        axis.set_ylim(0, 1.15 * max(histograms[name][21:].max(), 1))
        axis.set_yticks([])
        style_axis(axis, "", grid="y")
    axes[1, 0].set_ylabel("pixels", color=MUTED)
    save_figure(figure, path)


def plot_frequency(rows, profiles, path):
    """Grid of images and spectra, with an intensity profile in the last cell."""
    columns = len(rows[0])
    figure, axes = plt.subplots(len(rows), columns, figsize=(2.9 * columns,
                                                              2.9 * len(rows)))
    for row, panels in enumerate(rows):
        for column, panel in enumerate(panels):
            if panel is None:
                axis = axes[row, column]
                colors = [BASELINE_GRAY, ORANGE, BLUE]
                for (name, values), color in zip(profiles["lines"].items(), colors):
                    width = 1 if name == "input" else 2
                    axis.plot(profiles["x"], values, color=color, linewidth=width,
                              label=name)
                axis.legend(frameon=False, labelcolor=MUTED, fontsize=8)
                style_axis(axis, profiles["title"], grid="y")
                axis.set_xlabel("column", color=MUTED)
            else:
                show_panel(axes[row, column], *panel)
    save_figure(figure, path)


def plot_restoration(rows, path):
    """One row per noise type: clean, noisy and filtered images with their PSNR."""
    columns = len(rows[0])
    figure, axes = plt.subplots(len(rows), columns, figsize=(2.6 * columns,
                                                              2.8 * len(rows)))
    for row, panels in enumerate(rows):
        for column, panel in enumerate(panels):
            show_panel(axes[row, column], *panel)
    save_figure(figure, path)


def plot_noise_robustness(rows, path):
    """Mean IoU (+/- std over seeds) against the Gaussian noise level."""
    figure, axis = plt.subplots(figsize=(6.4, 3.8))
    variants = list(dict.fromkeys(row["variant"] for row in rows))
    colors = dict(zip(variants, [BLUE, ORANGE, BASELINE_GRAY]))
    for variant in variants:
        sigmas = sorted({int(row["sigma"]) for row in rows if row["variant"] == variant})
        means, stds = [], []
        for sigma in sigmas:
            scores = [float(row["val_mean_iou"]) for row in rows
                      if row["variant"] == variant and int(row["sigma"]) == sigma]
            means.append(np.mean(scores))
            stds.append(np.std(scores))
        axis.errorbar(sigmas, means, yerr=stds, color=colors[variant], linewidth=2,
                      marker="o", markersize=8, markeredgecolor="white", capsize=3)
        name, _, extra = variant.partition(" + ")
        label = LABELS.get(name, name) + (f" + {extra}" if extra else "")
        axis.annotate(label, (sigmas[-1], means[-1]), xytext=(8, 0),
                      textcoords="offset points", va="center", color=INK, fontsize=9)
    axis.set_ylim(0, 1)
    axis.set_xticks(sigmas)
    axis.set_xlim(-2, sigmas[-1] * 1.55)
    axis.set_xlabel("Gaussian noise sigma (gray levels)", color=MUTED)
    style_axis(axis, "Validation mean IoU under noise (3 seeds)", grid="y")
    save_figure(figure, path)


def plot_panels(panels, path):
    """One row of images, probability maps or masks."""
    figure, axes = plt.subplots(1, len(panels), figsize=(2.8 * len(panels), 3.1))
    for axis, panel in zip(axes, panels):
        show_panel(axis, *panel)
    save_figure(figure, path)


def plot_stage_rows(rows, path):
    """One row of stage images per pipeline; shorter rows are left-aligned."""
    columns = max(len(row) for row in rows)
    figure, axes = plt.subplots(len(rows), columns, figsize=(2.2 * columns,
                                                              2.5 * len(rows)))
    for r, row in enumerate(rows):
        for c in range(columns):
            if c < len(row):
                title, panel = row[c]
                show_panel(axes[r, c], title, panel)
            else:
                axes[r, c].axis("off")
    save_figure(figure, path)
