"""Visualize the destinations of strong-blur manufacturer errors."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"
INK = "#152C39"
MUTED = "#405B63"
ACCENT = "#A14331"
PAPER = "#F7F5EF"


def main():
    print("Reading per-image predictions for the 5 px experiment.", flush=True)
    predictions = pd.read_csv(
        RESULTS / "predictions.csv", usecols=["image_id", "true_make", "strong_make"]
    )
    assert len(predictions) == predictions.image_id.nunique() == 8017
    assert not predictions.isna().any().any()

    sizes = predictions.groupby("true_make").size().rename("n").reset_index()
    top = sizes.sort_values(["n", "true_make"], ascending=[False, True]).head(10)
    makes = top.true_make.tolist()
    selected = predictions[predictions.true_make.isin(makes)]
    wrong = selected[selected.true_make != selected.strong_make]
    counts = pd.crosstab(wrong.true_make, wrong.strong_make).reindex(makes, fill_value=0)
    errors = counts.sum(axis=1)
    assert (errors > 0).all()
    zero_makes = errors[errors.eq(top.set_index("true_make").n)].index
    assert len(zero_makes) == 3
    print(f"Analyzing {len(wrong):,} errors out of {len(selected):,} images across ten brands.", flush=True)

    ranked = (
        wrong.groupby(["true_make", "strong_make"]).size().rename("count").reset_index()
        .sort_values(["true_make", "count", "strong_make"], ascending=[True, False, True])
    )
    ranked["row_percent"] = 100 * ranked["count"] / ranked.true_make.map(errors)
    leaders = ranked.groupby("true_make", sort=False).head(3)
    destinations = leaders.strong_make.unique()
    destinations = counts[destinations].sum().sort_values(ascending=False, kind="stable").index
    display = counts[destinations].copy()
    remainder = errors - display.sum(axis=1)
    if remainder.any():
        display["Other"] = remainder
    rates = display.div(errors, axis=0) * 100
    np.testing.assert_allclose(rates.sum(axis=1), 100)

    print("Most frequent wrong predictions for each true brand:", flush=True)
    for make in makes:
        entries = leaders[leaders.true_make.eq(make)]
        items = [f"{r.strong_make} {r.count}/{errors[make]} ({r.row_percent:.1f}%)"
                 for r in entries.itertuples(index=False)]
        print(f"{make}: " + ", ".join(items), flush=True)

    print(f"Rendering the heatmap with {len(destinations)} named prediction columns.", flush=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12.8, 6.8), facecolor=PAPER)
    ax = fig.add_axes([.177, .26, .54, .53])
    map_colors = LinearSegmentedColormap.from_list(
        "ink_teal", ["#F0F1E7", "#A6D5C8", "#38928E", "#0C515F", "#102F45"]
    )
    grid = ax.pcolormesh(rates.to_numpy(), cmap=map_colors, vmin=0, vmax=100,
                         linewidth=.7, edgecolors=PAPER)
    ax.set_xlim(0, display.shape[1])
    ax.set_ylim(len(makes), 0)
    ax.set_xticks(np.arange(display.shape[1]) + .5, display.columns, rotation=37, ha="right")
    ax.set_yticks(np.arange(len(makes)) + .5, [f"{make}   {errors[make]:,}" for make in makes])
    ax.tick_params(axis="both", length=0, labelsize=9, labelcolor=INK, pad=6)
    ax.spines[:].set_visible(False)
    for tick, make in zip(ax.get_yticklabels(), makes, strict=True):
        if make in zero_makes:
            tick.set_color(ACCENT)
            tick.set_weight("bold")
    for (row, col), value in np.ndenumerate(rates.to_numpy()):
        if value >= 1:
            ax.text(col + .5, row + .5, f"{value:.0f}%", ha="center", va="center",
                    color="white" if value >= 48 else INK, fontsize=8, fontweight="medium")

    fig.text(.045, .925, "Where the model sends its brand mistakes", fontsize=23,
             fontweight="bold")
    fig.text(.046, .874, "Strong blur (5 px)  /  Ten true brands with the most test images",
             fontsize=11, color=MUTED)
    fig.text(.176, .809, "PREDICTED BRAND", fontsize=9, color=MUTED, fontweight="bold")
    fig.text(.046, .809, "TRUE BRAND   /   ERRORS", fontsize=8, color=MUTED, fontweight="bold")
    fig.text(.75, .801, "ZERO CORRECT", fontsize=10, fontweight="bold", color=ACCENT)
    for index, make in enumerate(zero_makes):
        entries = leaders[leaders.true_make.eq(make)].head(2)
        top_two = entries.row_percent.sum()
        y = .733 - .165 * index
        fig.text(.75, y, make, fontsize=12, fontweight="bold")
        for line, entry in enumerate(entries.itertuples(index=False), start=1):
            fig.text(.75, y - .031 * line, f"{entry.strong_make}  {entry.row_percent:.1f}%",
                     fontsize=10, color=MUTED)
        fig.text(.75, y - .096, f"{top_two:.1f}% went to these two brands",
                 fontsize=8.7, color=ACCENT)

    legend_ax = fig.add_axes([.751, .26, .19, .017])
    colorbar = fig.colorbar(grid, cax=legend_ax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, labelsize=8)
    fig.text(.75, .197, "Share of that row's errors (%)", fontsize=9, color=MUTED)
    fig.text(.046, .092, "Each row sums to 100% of that brand's errors. Named columns include every brand that ranks in the top three for any row.",
             fontsize=8.3, color=MUTED)
    fig.text(.046, .064, "Other combines the remaining predicted brands. Cells below 1% are unlabelled.",
             fontsize=8.3, color=MUTED)

    for extension in ("png", "pdf"):
        path = RESULTS / f"top10_strong_blur_brand_confusion.{extension}"
        fig.savefig(path, dpi=240, facecolor=PAPER)
        print(f"Saved {path}", flush=True)
    plt.close(fig)
    path = RESULTS / "top10_strong_blur_brand_confusion.csv"
    ranked.to_csv(path, index=False)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
