"""Plot accuracy drops for the ten most-represented true manufacturers."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
LEVELS = (
    ("make", "Manufacturer label", "#176786", -0.18),
    ("full_label", "Full vehicle label", "#A74721", 0.18),
)
CONDITIONS = (("mild", "(a) Mild blur (2 px)"), ("strong", "(b) Strong blur (5 px)"))

def main():
    print("Reading per-manufacturer accuracy and drop estimates.", flush=True)
    rows = pd.read_csv(RESULTS / "accuracy_by_make.csv")
    top = rows.sort_values(["n", "true_make"], ascending=[False, True]).head(10)
    assert len(top) == top.true_make.nunique() == 10
    labels = [f"{make} ({n:,})" for make, n in zip(top.true_make, top.n, strict=True)]
    print("Top 10 by sample size: " + ", ".join(labels), flush=True)

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 8.2, "axes.titlesize": 9.5,
        "axes.labelsize": 8.5, "legend.fontsize": 8, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 4.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.25, right=.98, top=.91, bottom=.20, wspace=.13)
    positions = np.arange(len(top))

    for ax, (condition, title) in zip(axes, CONDITIONS, strict=True):
        print(f"Drawing {condition} blur drops against the clean baseline.", flush=True)
        for level, label, color, offset in LEVELS:
            drops = top[f"{condition}_{level}_drop_pp"].to_numpy()
            assert np.isfinite(drops).all() and ((drops >= 0) & (drops <= 100)).all()
            ax.barh(positions + offset, drops, height=.28, color=color, label=label)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(0, 100)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.grid(axis="x", linewidth=.65, color="#E0E5E8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9DA5AA")
        ax.tick_params(axis="both", length=2, color="#9DA5AA")
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    axes[1].tick_params(axis="y", length=0)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.supxlabel("Accuracy drop from clean (percentage points)", y=.105, fontsize=8.5)
    fig.legend(handles, legend, loc="lower center", bbox_to_anchor=(.5,.015),
               ncol=2, frameon=False)

    for extension in ("pdf", "png"):
        path = RESULTS / f"top10_brand_accuracy_drops.{extension}"
        fig.savefig(path, dpi=300)
        print(f"Saved {path}", flush=True)
    plt.close(fig)

if __name__ == "__main__":
    main()
