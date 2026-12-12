"""Plot strong-blur accuracy among images classified correctly when clean."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"
PAPER, INK, MUTED = "#F8F7F3", "#18323B", "#4F6570"
GROUPS = (("2009 and earlier", "#137F79"), ("2010 and later", "#A84631"))
TASKS = (("make", "Brand recognition"), ("full_label", "Full vehicle recognition"))


def main():
    print("Reading matched clean and 5 px predictions.", flush=True)
    data = pd.read_csv(RESULTS / "predictions.csv")
    assert len(data) == data.image_id.nunique() == 8017
    sizes = data.groupby("true_make").size().rename("n").reset_index()
    makes = sizes.sort_values(["n", "true_make"], ascending=[False, True]).true_make.head(10)
    data = data[data.true_make.isin(makes)].copy()
    year = data.true_full_label.str.extract(r"(\d{4})$")[0].astype(int)
    early, late = [group for group, _ in GROUPS]
    data["year_group"] = np.where(year.le(2009), early, late)
    index = pd.MultiIndex.from_product([makes, [early, late]], names=["true_make", "year_group"])
    tables = {}
    for task, title in TASKS:
        eligible = data[data[f"clean_{task}"].eq(data[f"true_{task}"])].copy()
        eligible["still_correct"] = eligible[f"strong_{task}"].eq(eligible[f"true_{task}"])
        counts = eligible.groupby(["true_make", "year_group"]).still_correct.agg(
            eligible_n="size", still_correct_n="sum"
        ).reindex(index, fill_value=0)
        assert counts.eligible_n.sum() == len(eligible)
        assert counts.still_correct_n.le(counts.eligible_n).all()
        counts["retention_pct"] = 100 * counts.still_correct_n / counts.eligible_n.replace(0, np.nan)
        tables[task] = counts
        print(f"{title}: {len(eligible):,} eligible images across the ten brands.", flush=True)
        print(counts.round(2).to_string(), flush=True)
        audi = counts.loc["Audi", "retention_pct"]
        print(f"Audi, early minus late: {audi[early] - audi[late]:.2f} percentage points.", flush=True)

    peak = max(table.retention_pct.max() for table in tables.values())
    upper = max(10, int(np.ceil(peak / 5)) * 5)
    print(f"Drawing both tasks on a shared 0–{upper}% scale.", flush=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12.5, 7.1), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    fig.text(.048, .928, "How much correct recognition survives strong blur?",
             size=22, weight="bold")
    fig.text(.049, .880, "Only images correctly classified when clean  /  Strong blur (5 px)",
             size=11, color=MUTED)
    col_starts = (.188, .380, .580, .772)
    span = .173
    for i, make in enumerate(makes):
        y = .684 - .060 * i
        shade = "#E3F0EB" if make == "Audi" else ("#FFFFFF" if i % 2 == 0 else "#F0F1EE")
        ax.add_patch(plt.Rectangle((.038, y - .025), .921, .053, color=shade, lw=0))
        ax.text(.049, y, make, va="center", size=10, weight="bold" if make == "Audi" else "normal")
    ax.text(.049, .736, "TRUE BRAND", size=8, weight="bold", color=MUTED)
    for t, (task, title) in enumerate(TASKS):
        start = 2 * t
        ax.text((col_starts[start] + col_starts[start + 1] + span) / 2, .800, title,
                ha="center", size=13, weight="bold")
        for g, (group, color) in enumerate(GROUPS):
            x = col_starts[start + g]
            ax.text(x, .736, group, size=9, weight="bold", color=color)
            for i, make in enumerate(makes):
                y = .684 - .060 * i
                row = tables[task].loc[(make, group)]
                if row.eligible_n == 0:
                    ax.text(x, y, "No eligible images", size=8, va="center", color=MUTED)
                    continue
                rate = row.retention_pct
                ax.text(x, y + .008, f"{rate:.1f}%", size=10, va="center", color=color,
                        weight="bold")
                ax.text(x + .067, y + .008,
                        f"{int(row.still_correct_n)} / {int(row.eligible_n)}",
                        size=8, va="center", color=MUTED)
                ax.hlines(y - .012, x, x + span, color="#D6DFDE", linewidth=2)
                end = x + span * rate / upper
                ax.hlines(y - .012, x, end, color=color, linewidth=2)
                ax.scatter(end, y - .012, s=12, color=color, zorder=3)
    fig.text(.049, .078, "Fractions show images still correct / images correct when clean. Eligibility is computed separately for each task.",
             size=8.5, color=MUTED)
    fig.text(.049, .049, f"All mini scales span 0% to {upper}%. GMC has no early model-year images in the test set.",
             size=8.5, color=MUTED)
    for extension in ("png", "pdf"):
        path = RESULTS / f"top10_brand_year_retention.{extension}"
        fig.savefig(path, dpi=235, facecolor=PAPER)
        print(f"Saved {path}", flush=True)
    plt.close(fig)
    path = RESULTS / "top10_brand_year_retention.csv"
    pd.concat(tables, names=["task"]).to_csv(path)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
