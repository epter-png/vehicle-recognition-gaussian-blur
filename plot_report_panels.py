"""Build single-column results graphics for the IEEE report."""
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import ImageFilter

from pilot import DATA, WORK, dataset_labels, transform
from plot_errors import load_image


RESULTS = Path(__file__).resolve().parent / "results"
COLUMN_WIDTH = 3.45
INK = "#111111"


def plot_example():
    example = json.loads((RESULTS / "paired_error_example.json").read_text())
    run = json.loads((WORK / "pilot.json").read_text())
    blob, label = load_image(example["image_id"])
    assert dataset_labels(DATA)[label] == example["true_full_label"]
    clean = transform(BytesIO(blob), run["geometry"])
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN_WIDTH, 1.18), layout="constrained")
    for ax, heading, radius in zip(
        axes, ("Clean", "2 px", "5 px"), run["radii"], strict=True
    ):
        image = clean.filter(ImageFilter.GaussianBlur(radius)) if radius else clean
        ax.imshow(image)
        ax.set_title(heading, fontsize=8, pad=2)
        ax.set_axis_off()
    fig.savefig(RESULTS / "report_paired_example.pdf")
    plt.close(fig)


MODELS = (
    ("ResNet-50", "o", "#176678"),
    ("EfficientNet-B3", "s", "#A3432B"),
)


def plot_contrast(path):
    data = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.53), layout="constrained")
    ax.axhline(0, ls="--", lw=.7, color="#647681")
    for model, marker, color in MODELS:
        rows = data.loc[data.model.eq(model)].sort_values("sigma_px")
        y = rows.drop_contrast_pp.to_numpy()
        lower = y - rows.drop_contrast_ci_low_pp.to_numpy()
        upper = rows.drop_contrast_ci_high_pp.to_numpy() - y
        lower_settings = rows.sigma_px <= 2
        ax.plot(rows.sigma_px[lower_settings], y[lower_settings], color=color, lw=.9)
        ax.errorbar(rows.sigma_px, y, yerr=[lower, upper], fmt=marker,
                    color=color, capsize=2, ms=3.5, lw=.9, label=model)
    ax.set_xticks([0, .5, 1, 1.5, 2, 5], ["0", "0.5", "1", "1.5", "2", "5"])
    ax.set_xlim(-.15, 5.15)
    ax.set_yticks([-6, -3, 0, 3, 6])
    ax.set_xlabel("Gaussian standard deviation (pixels)")
    ax.set_ylabel("Full-label drop minus\nmake drop (pp)")
    ax.grid(axis="y", alpha=.24)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False,
              columnspacing=1.3, handletextpad=.25, borderaxespad=0)
    fig.savefig(RESULTS / "report_paired_contrast.pdf")
    plt.close(fig)


def plot_conditional_accuracy(path):
    data = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.80), layout="constrained")
    for model, mark, color in MODELS:
        rows = data.loc[data.model.eq(model)].sort_values("sigma_px")
        y = rows.full_given_make_pct.to_numpy()
        bounds = [y - rows.ci_low_pct.to_numpy(), rows.ci_high_pct.to_numpy() - y]
        ax.errorbar(rows.sigma_px, y, yerr=bounds, fmt=mark, color=color, lw=.9,
                    capsize=2, ms=3.5, label=model)
    ax.set_xticks(range(6))
    ax.set_xticks([.5, 1.5], minor=True)
    ax.set_xlim(-.15, 5.15)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Gaussian standard deviation (pixels)")
    ax.set_ylabel("Conditional accuracy (%)")
    ax.grid(axis="y", alpha=.24)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False,
              columnspacing=1.3, handletextpad=.25, borderaxespad=0)
    fig.savefig(RESULTS / "report_conditional_accuracy.pdf")
    plt.close(fig)


def plot_confusion():
    top = pd.read_csv(RESULTS / "accuracy_by_make.csv").sort_values(
        ["n", "true_make"], ascending=[False, True]
    ).head(10)
    errors = pd.read_csv(RESULTS / "top10_strong_blur_brand_confusion.csv")
    leading = errors.groupby("true_make", sort=False).head(3)
    destinations = leading.strong_make.unique()
    totals = errors.pivot(index="true_make", columns="strong_make", values="count").fillna(0)
    totals = totals.reindex(top.true_make)
    order = totals[destinations].sum().sort_values(ascending=False).index
    display = totals[order].copy()
    display["Other"] = totals.sum(axis=1) - display.sum(axis=1)
    error_counts = totals.sum(axis=1).astype(int)
    rates = 100 * display.div(error_counts, axis=0)
    np.testing.assert_allclose(rates.sum(axis=1), 100)

    names = {"AM General": "AM\nGeneral", "Lamborghini": "Lambor-\nghini"}
    zero_accuracy = set(top.loc[top.strong_make_accuracy_pct.eq(0), "true_make"])
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.25), layout="constrained")
    grid = ax.imshow(rates, cmap="GnBu", vmin=0, vmax=65, aspect="auto")
    ax.set_xticks(range(len(display.columns)), [names.get(c, c) for c in display.columns])
    ax.xaxis.tick_top()
    labels = [f"{n}{'*' if n in zero_accuracy else ''} ({error_counts[n]})" for n in rates.index]
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, pad=2)
    ax.spines[:].set_visible(False)
    for (row, col), rate in np.ndenumerate(rates.to_numpy()):
        red, green, blue, _ = grid.cmap(grid.norm(rate))
        brightness = .2126 * red + .7152 * green + .0722 * blue
        ax.text(col, row, f"{rate:.0f}", color="white" if brightness < .48 else INK,
                va="center", ha="center", fontsize=8)
    bar = fig.colorbar(grid, ax=ax, orientation="horizontal", aspect=30, shrink=.7,
                       pad=.04, ticks=[0, 20, 40, 60])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    fig.savefig(RESULTS / "report_make_confusion.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 8, "axes.labelsize": 8,
        "legend.fontsize": 8, "pdf.fonttype": 42, "text.color": INK,
    })
    plot_example()
    plot_confusion()
    conditional_path = RESULTS / "blur_hierarchy.csv"
    if conditional_path.exists():
        plot_conditional_accuracy(conditional_path)
        plot_contrast(conditional_path)
