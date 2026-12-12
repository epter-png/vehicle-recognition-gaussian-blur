
"""Make the IEEE-width figure for the paired vehicle-blur experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
COLORS = {"make": "#16678A", "full_label": "#AC4818"}

def main():
    print("Reading accuracy_and_drops.csv and drop_differences.csv", flush=True)
    accuracy = pd.read_csv(RESULTS / "accuracy_and_drops.csv")
    differences = pd.read_csv(RESULTS / "drop_differences.csv").set_index("condition")
    conditions = ["clean", "mild", "strong"]
    assert set(accuracy.condition) == set(conditions)
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 8.3,
        "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
    })

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.08, 2.7), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.15, 1]})
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9DA5AA")
        ax.tick_params(length=2, color="#9DA5AA")
        ax.set_axisbelow(True)
    print("Panel A: drawing the six accuracy estimates and their 95% intervals", flush=True)
    left.set_title("(a) Accuracy by blur level", loc="left", fontweight="bold")
    left.set_ylabel("Top-1 accuracy (%)")
    left.set_xticks(range(3), ["Clean", "Mild (2 px)", "Strong (5 px)"])
    left.set_xlim(-0.35, 2.35)
    left.set_ylim(0, 103)
    left.yaxis.set_major_locator(MultipleLocator(20))
    left.grid(axis="y", color="#E1E6E9", linewidth=.65)
    for level, marker, label, offset in [
        ("make", "o", "Manufacturer", -.07),
        ("full_label", "s", "Full vehicle label", .07),
    ]:
        a = accuracy[accuracy.level == level].set_index("condition").loc[conditions]
        value = a.accuracy_pct.to_numpy()
        errors = [value - a.accuracy_ci_low_pct, a.accuracy_ci_high_pct - value]
        left.errorbar(np.arange(3) + offset, value, yerr=errors, color=COLORS[level],
                      fmt=marker, markersize=3.4, capsize=2.5, elinewidth=1, label=label)
    left.legend(frameon=False, loc="upper right")

    print("Panel B: drawing paired differences in accuracy drops", flush=True)
    right.set_title("(b) Difference in drops", loc="left", fontweight="bold")
    right.set_xlabel("Full-label drop minus make drop (pp)")
    right.set_yticks([1, 0], ["Mild", "Strong"])
    right.set_ylim(-.48, 1.48)
    right.set_xlim(-5.4, 7.1)
    right.xaxis.set_major_locator(MultipleLocator(2))
    right.grid(axis="x", color="#E1E6E9", linewidth=.65)
    right.axvline(0, color="#4B555D", linestyle="--", linewidth=.9)
    for condition, y in [("mild", 1), ("strong", 0)]:
        line = differences.loc[condition]
        v = line.difference_pp
        right.errorbar(v, y, xerr=[[v-line.ci_low_pp], [line.ci_high_pp-v]], fmt="D",
                       color="#313C4D", markersize=5, capsize=3, elinewidth=1.1)
        right.annotate(f"{v:+.2f}", (v, y), xytext=(0, 10), textcoords="offset points",
                       ha="center", color="#313C4D")

    for ext in ("pdf", "png"):
        path = RESULTS / f"paired_blur_results.{ext}"
        fig.savefig(path, dpi=300)
        print(f"Saved {path}", flush=True)
    plt.close(fig)

if __name__ == "__main__":
    main()
