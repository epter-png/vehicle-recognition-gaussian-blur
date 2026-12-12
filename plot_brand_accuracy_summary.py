"""Combine absolute accuracy and clean-to-blur drops in one figure."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"
TASKS = (("make", "Make recognition"), ("full_label", "Full-label recognition"))
CONDITIONS = (("clean", "Clean"), ("mild", "2 px"), ("strong", "5 px"))
PAPER, INK, MUTED = "#FFFFFF", "#192F3B", "#516671"
BLUE = LinearSegmentedColormap.from_list(
    "accuracy", ["#F5F2FA", "#DFD5ED", "#AA96C9", "#625083", "#37274E"]
)


def main():
    print("Loading the top ten manufacturers and their saved accuracies.", flush=True)
    data = pd.read_csv(RESULTS / "accuracy_by_make.csv")
    top = data.sort_values(["n", "true_make"], ascending=[False, True]).head(10)
    assert len(top) == top.true_make.nunique() == 10
    plt.rcParams.update({"font.family": "Times New Roman", "text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(9.2, 5.48), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, .88))
    ax.axis("off")
    ax.text(.045, .781, "True make", size=10, weight="bold")
    ax.text(.204, .781, "Images", size=10.0, color=MUTED, ha="right")
    starts = (.218, .337, .456, .594, .713, .832)
    width = .111
    for i, row in enumerate(top.itertuples(index=False)):
        y = .735 - .061 * i
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((.038, y - .026), .172, .052, color="#F3EFF7", lw=0))
        ax.text(.045, y, row.true_make, va="center", size=10.6)
        ax.text(.204, y, f"{row.n:,}", va="center", ha="right", size=10.0, color=MUTED)

    for t, (task, title) in enumerate(TASKS):
        print(f"Drawing the accuracy and drop cells for {title.lower()}.", flush=True)
        start = 3 * t
        ax.text((starts[start] + starts[start + 2] + width) / 2, .831, title,
                size=11.6, weight="bold", ha="center")
        for j, (condition, heading) in enumerate(CONDITIONS):
            x = starts[start + j]
            ax.text(x + width / 2, .781, heading, size=10.1, color=MUTED, ha="center")
            values = top[f"{condition}_{task}_accuracy_pct"].to_numpy()
            assert np.isfinite(values).all() and ((values >= 0) & (values <= 100)).all()
            if condition != "clean":
                drops = top[f"{condition}_{task}_drop_pp"].to_numpy()
                np.testing.assert_allclose(drops, top[f"clean_{task}_accuracy_pct"] - values)
            for i, value in enumerate(values):
                y = .735 - .061 * i
                ax.add_patch(plt.Rectangle((x, y - .026), width, .052, color=BLUE(value / 100), lw=0))
                color = "white" if value >= 62 else INK
                ax.text(x + width / 2, y + (.007 if j else 0), f"{value:.1f}%",
                        size=11.0, color=color, ha="center", va="center", weight="bold")
                if j:
                    ax.text(x + width / 2, y - .013, f"{-drops[i]:+.1f} pp",
                            size=9.8, color=color, ha="center", va="center")

    scale = fig.add_axes([.049, .110, .277, .017])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 100), cmap=BLUE),
                       cax=scale, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=9.6, colors=MUTED)
    ax.text(.050, .130, "Accuracy (%)", size=10.1, weight="bold")
    ax.text(.374, .109, "Percentages are actual accuracies.", size=10.1, color=MUTED)
    ax.text(.374, .083, "Smaller numbers show the change from clean in percentage points.",
             size=10.1, color=MUTED)
    for extension in ("png", "pdf"):
        path = RESULTS / f"top10_brand_accuracy_summary.{extension}"
        fig.savefig(path, dpi=235, facecolor=PAPER)
        print(f"Saved {path}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
