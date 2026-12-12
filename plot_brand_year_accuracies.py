"""Show actual clean and strong-blur accuracy by brand and model year."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"
EARLY, LATE = "2009 and earlier", "2010 and later"
TASKS = (("make", "Brand recognition"), ("full_label", "Full vehicle recognition"))
PAPER = "#F5F7F8"
INK, MUTED = "#142D39", "#526978"
CLEAN, STRONG = "#176678", "#AA4527"


def main():
    print("Reading the verified per-brand, per-year-group accuracy table.", flush=True)
    rows = pd.read_csv(RESULTS / "top10_brand_year_accuracy_drops.csv")
    makes = rows.true_make.drop_duplicates().tolist()
    assert len(makes) == 10 and len(rows) == 20
    stats = rows.set_index(["true_make", "year_group"])
    early, late = (stats.xs(group, level="year_group") for group in (EARLY, LATE))
    comparable = early.n.gt(0) & late.n.gt(0)

    print("Checking how baseline and endpoint differences add up to the drop difference.", flush=True)
    for task, title in TASKS:
        clean_gap = late[f"clean_{task}_pct"] - early[f"clean_{task}_pct"]
        end_gap = late[f"strong_{task}_pct"] - early[f"strong_{task}_pct"]
        drop_gap = late[f"{task}_drop_pp"] - early[f"{task}_drop_pp"]
        np.testing.assert_allclose(drop_gap[comparable], (clean_gap - end_gap)[comparable])
        result = pd.DataFrame({
            "Late minus early: clean": clean_gap, "strong": end_gap, "drop": drop_gap
        })
        print(title + "\n" + result.loc[comparable].round(2).to_string(), flush=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12.2, 7.45), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    x_positions = (.205, .390, .598, .783)
    width = .165

    ax.text(.050, .931, "Vehicle recognition before and after strong blur",
            fontsize=23, weight="bold")
    ax.text(.050, .881, "The ten most represented manufacturers  /  Model-year groups  /  5 px blur",
            fontsize=11, color=MUTED)
    ax.text(.050, .827, "Accuracy (%)", fontsize=10, weight="bold")
    ax.text(.175, .827, "Clean", color=CLEAN, fontsize=10, weight="bold")
    ax.text(.221, .827, "→", color=MUTED, fontsize=10)
    ax.text(.247, .827, "Strong blur", color=STRONG, fontsize=10, weight="bold")
    ax.text(.050, .725, "TRUE BRAND", color=MUTED, fontsize=8, weight="bold")
    ax.hlines(.707, .05, .947, color="#CBD7DC", linewidth=.9)

    for task_index, (task, title) in enumerate(TASKS):
        print(f"Drawing actual accuracies for {title.lower()}.", flush=True)
        first = 2 * task_index
        ax.text((x_positions[first] + x_positions[first + 1] + width) / 2, .776,
                title, fontsize=13, weight="bold", ha="center")
        for offset, group in enumerate((EARLY, LATE)):
            x = x_positions[first + offset]
            ax.text(x + .014, .725, group, fontsize=9, color=MUTED)
            for i, make in enumerate(makes):
                y = .673 - i * .057
                row = stats.loc[(make, group)]
                ax.add_patch(FancyBboxPatch(
                    (x, y - .024), width, .048, boxstyle="round,pad=0,rounding_size=.008",
                    linewidth=.6, edgecolor="#DDE6E8", facecolor="white" if row.n else "#EBEFF1",
                ))
                if task_index == 0 and offset == 0:
                    ax.text(.050, y + .005, make, va="center", fontsize=10.5, weight="bold")
                    ax.text(.050, y - .014, f"n = {early.at[make, 'n']}  /  {late.at[make, 'n']}",
                            va="center", fontsize=8, color=MUTED)
                if row.n == 0:
                    ax.text(x + .014, y, "No test images", va="center", fontsize=8, color=MUTED)
                    continue
                clean, strong = row[[f"clean_{task}_pct", f"strong_{task}_pct"]]
                assert 0 <= clean <= 100 and 0 <= strong <= 100
                ax.text(x + .014, y + .005, f"{clean:.1f}", fontsize=10, color=CLEAN, va="center")
                ax.text(x + .067, y + .005, "→", fontsize=8, color=MUTED, va="center")
                ax.text(x + .091, y + .005, f"{strong:.1f}", fontsize=10, color=STRONG, va="center")
                start, span = x + .014, width - .028
                ax.hlines(y - .011, start, start + span, linewidth=2, color="#DFE8EB")
                ax.hlines(y - .011, start, start + span * clean / 100, linewidth=2, color=CLEAN)
                ax.scatter([start + span * strong / 100], [y - .011], s=13, color=STRONG, zorder=4)

    ax.text(.050, .085, "Sample sizes are listed early / late. Each mini scale spans 0% to 100%.",
            fontsize=9, color=MUTED)
    ax.text(.050, .057, "The blue line ends at clean accuracy. The orange dot marks accuracy under strong blur.",
            fontsize=9, color=MUTED)
    for extension in ("png", "pdf"):
        path = RESULTS / f"top10_brand_year_accuracy_levels.{extension}"
        fig.savefig(path, dpi=240, facecolor=PAPER)
        print(f"Saved {path}", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
