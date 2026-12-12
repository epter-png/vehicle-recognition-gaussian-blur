"""Compare clean and blurred accuracies for the ten largest brands."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"
CONDITIONS = (
    ("clean", "(a) Clean images"),
    ("mild", "(b) Mild blur (2 px)"),
    ("strong", "(c) Strong blur (5 px)"),
)
LEVELS = (
    ("make", "Manufacturer label", "#176786", -.17),
    ("full_label", "Full vehicle label", "#A74721", .17),
)


def main():
    print("Reading saved per-manufacturer accuracies.", flush=True)
    rows = pd.read_csv(RESULTS / "accuracy_by_make.csv")
    top = rows.sort_values(["n", "true_make"], ascending=[False, True]).head(10)
    labels = [f"{make} ({n:,})" for make, n in zip(top.true_make, top.n, strict=True)]
    assert len(top) == top.true_make.nunique() == 10
    print("Top 10 by sample size: " + ", ".join(labels), flush=True)

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 5.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=.185, right=.99, top=.91, bottom=.17, wspace=.14)
    positions = np.arange(len(top))

    for ax, (condition, title) in zip(axes, CONDITIONS, strict=True):
        print(f"Drawing {condition} accuracies.", flush=True)
        for level, label, color, offset in LEVELS:
            accuracy = top[f"{condition}_{level}_accuracy_pct"].to_numpy()
            assert np.isfinite(accuracy).all() and ((accuracy >= 0) & (accuracy <= 100)).all()
            bars = ax.barh(positions + offset, accuracy, height=.29, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", padding=2, color=color, fontsize=7.2)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(0, 112)
        ax.set_xticks(np.arange(0, 101, 25))
        ax.grid(axis="x", linewidth=.65, color="#E0E5E8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9DA5AA")
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    handles, legend = axes[0].get_legend_handles_labels()
    fig.supxlabel("Accuracy (%)", y=.085)
    fig.legend(handles, legend, loc="lower center", bbox_to_anchor=(.5, .01), ncol=2, frameon=False)

    comparison = pd.DataFrame({"Brand": top.true_make})
    for condition in ("clean", "strong"):
        comparison[f"{condition} brand (%)"] = top[f"{condition}_make_accuracy_pct"]
        comparison[f"{condition} full (%)"] = top[f"{condition}_full_label_accuracy_pct"]
    comparison["extra brand drop (pp)"] = top.strong_make_drop_pp - top.strong_full_label_drop_pp
    clean_gap = comparison["clean brand (%)"] - comparison["clean full (%)"]
    strong_gap = comparison["strong brand (%)"] - comparison["strong full (%)"]
    np.testing.assert_allclose(comparison["extra brand drop (pp)"], clean_gap - strong_gap)
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.2f}"), flush=True)

    for extension in ("pdf", "png"):
        path = RESULTS / f"top10_brand_accuracy_levels.{extension}"
        fig.savefig(path, dpi=260)
        print(f"Saved {path}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
