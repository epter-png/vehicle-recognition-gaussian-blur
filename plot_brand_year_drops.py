"""Compare paired accuracy drops by manufacturer and model-year group."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"
PAPER = "#F7F5EF"
INK = "#18303C"
MUTED = "#48616A"
EARLY = "2009 and earlier"
LATE = "2010 and later"
GROUPS = ((EARLY, "#087C78", "o", -.14), (LATE, "#A24231", "D", .14))
TASKS = (("make", "Brand accuracy"), ("full_label", "Full vehicle accuracy"))


def main():
    print("Reading the saved clean and 5 px predictions for each test image.", flush=True)
    data = pd.read_csv(RESULTS / "predictions.csv")
    assert len(data) == data.image_id.nunique() == 8017
    counts = data.groupby("true_make").size().rename("n").reset_index()
    makes = counts.sort_values(["n", "true_make"], ascending=[False, True]).true_make.head(10)
    subset = data[data.true_make.isin(makes)].copy()
    years = subset.true_full_label.str.extract(r"(\d{4})$")[0].astype(int)
    subset["year_group"] = np.where(years.le(2009), EARLY, LATE)
    for task, _ in TASKS:
        for condition in ("clean", "strong"):
            subset[f"{condition}_{task}_pct"] = (
                100 * subset[f"{condition}_{task}"].eq(subset[f"true_{task}"])
            )
    groups = subset.groupby(["true_make", "year_group"])
    columns = [f"{condition}_{task}_pct" for task, _ in TASKS for condition in ("clean", "strong")]
    summary = groups[columns].mean()
    summary.insert(0, "n", groups.size())
    for task, _ in TASKS:
        summary[f"{task}_drop_pp"] = summary[f"clean_{task}_pct"] - summary[f"strong_{task}_pct"]
    index = pd.MultiIndex.from_product([makes, [EARLY, LATE]], names=summary.index.names)
    summary = summary.reindex(index)
    summary["n"] = summary.n.fillna(0).astype(int)
    assert summary.n.sum() == len(subset)
    assert summary.loc[summary.n.eq(0), columns].isna().all().all()
    print("Grouped by true brand and model year. Drops are in percentage points.", flush=True)
    print(summary[["n", "make_drop_pp", "full_label_drop_pp"]].round(2).to_string(), flush=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12.2, 6.6), facecolor=PAPER)
    layout = fig.add_gridspec(1, 3, width_ratios=(.97, 1.48, 1.48), left=.055, right=.958,
                              bottom=.23, top=.765, wspace=.18)
    name_ax = fig.add_subplot(layout[0])
    axes = [fig.add_subplot(layout[i], sharey=name_ax) for i in (1, 2)]
    name_ax.set_xlim(0, 1)
    name_ax.set_ylim(len(makes) - .5, -.5)
    name_ax.axis("off")
    name_ax.set_title("Test images by year group", loc="left", fontsize=11, fontweight="bold", pad=16)
    for row, make in enumerate(makes):
        name_ax.text(0, row, make, va="center", fontsize=9.5)
        for x, (group, color, _, _) in zip((.71, .95), GROUPS, strict=True):
            n = summary.at[(make, group), "n"]
            name_ax.text(x, row, str(n), ha="right", va="center", color=color,
                         fontsize=9, fontweight="bold")

    for ax, (task, title) in zip(axes, TASKS, strict=True):
        print(f"Drawing {title.lower()} drops.", flush=True)
        values = summary[f"{task}_drop_pp"].unstack("year_group").reindex(makes)
        for row, (early, late) in enumerate(zip(values[EARLY], values[LATE], strict=True)):
            if np.isfinite(early) and np.isfinite(late):
                ax.plot([early, late], [row - .14, row + .14], color="#9AA9AA",
                        linewidth=1.2, zorder=2)
        for group, color, marker, offset in GROUPS:
            ax.scatter(values[group], np.arange(len(makes)) + offset, s=47, marker=marker,
                       color=color, edgecolor=PAPER, linewidth=.55, zorder=3)
        ax.set_facecolor(PAPER)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=16)
        ax.set_xlim(48, 102)
        ax.set_xticks([50, 60, 70, 80, 90, 100])
        ax.set_yticks(range(len(makes)))
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.tick_params(axis="x", length=0, labelsize=9, labelcolor=MUTED)
        ax.grid(color="#D8DFDA", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    assert summary[["make_drop_pp", "full_label_drop_pp"]].min().min() >= 48

    fig.text(.055, .916, "How accuracy drops vary by vehicle model year", fontsize=22,
             fontweight="bold")
    fig.text(.056, .868, "Same test images before and after strong blur (5 px)",
             fontsize=11, color=MUTED)
    fig.text(.59, .156, "Accuracy drop from clean to strong blur (percentage points)",
             ha="center", fontsize=10, color=MUTED)
    handles = [Line2D([], [], linestyle="none", marker=marker, markersize=7,
                      markerfacecolor=color, markeredgecolor=color, label=group)
               for group, color, marker, _ in GROUPS]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.05, .086),
               ncol=2, frameon=False, fontsize=10)
    fig.text(.056, .034, "The GMC test images are all from 2010 or later.",
             fontsize=9, color=MUTED)

    for extension in ("png", "pdf"):
        path = RESULTS / f"top10_brand_year_accuracy_drops.{extension}"
        fig.savefig(path, dpi=240, facecolor=PAPER)
        print(f"Saved {path}", flush=True)
    plt.close(fig)
    path = RESULTS / "top10_brand_year_accuracy_drops.csv"
    summary.to_csv(path)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
