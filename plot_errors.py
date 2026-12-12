"""Summarize off-clean prediction errors and illustrate one paired example."""
import csv
from io import BytesIO
import json
from pathlib import Path
import re
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from PIL import ImageFilter

from pilot import DATA, WORK, dataset_labels, transform

RESULTS = Path(__file__).resolve().parent / "results"
CATEGORIES = ("Fully correct", "Make only correct", "Make also wrong")
CONDITIONS = ("mild", "strong")

def classify(row, condition):
    full_correct = row[f"{condition}_full_label"] == row["true_full_label"]
    make_correct = row[f"{condition}_make"] == row["true_make"]
    if full_correct:
        assert make_correct
        return CATEGORIES[0]
    return CATEGORIES[1] if make_correct else CATEGORIES[2]

def summarize(rows):
    summary = []
    for condition in CONDITIONS:
        observed = [classify(row, condition) for row in rows]
        print(f"\n{condition.capitalize()} Gaussian blur", flush=True)
        for category in CATEGORIES:
            count = observed.count(category)
            percentage = 100 * count / len(rows)
            print(f"  {category:<20} {count:>5,}  ({percentage:5.2f}%)", flush=True)
            summary.append({"condition": condition, "category": category,
                            "count": count, "denominator": len(rows),
                            "percentage": percentage})
        assert sum(row["count"] for row in summary if row["condition"] == condition) == len(rows)

    with (RESULTS / "error_transitions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

def select_example(rows):
    candidates = [row for row in rows
                  if classify(row, "mild") == CATEGORIES[1]
                  and classify(row, "strong") == CATEGORIES[2]]
    assert candidates
    def model_without_year(label):
        return re.sub(r" \d{4}$", "", label)
    year_only = [row for row in candidates if
                 model_without_year(row["true_full_label"]) ==
                 model_without_year(row["mild_full_label"])]
    eligible = year_only or candidates
    return min(eligible, key=lambda row: int(row["image_id"])), bool(year_only)

def load_image(image_id):
    offset = int(image_id)
    for path in sorted(WORK.glob("test-*.parquet")):
        file = pq.ParquetFile(path)
        if offset >= file.metadata.num_rows:
            offset -= file.metadata.num_rows
            continue
        for index in range(file.num_row_groups):
            count = file.metadata.row_group(index).num_rows
            if offset >= count:
                offset -= count
                continue
            row = file.read_row_group(index, columns=["image", "label"]).slice(offset, 1).to_pylist()[0]
            return row["image"]["bytes"], row["label"]
    raise IndexError(f"Unknown image ID: {image_id}")

def draw_example(row, run, year_only):
    blob, label = load_image(row["image_id"])
    assert dataset_labels(DATA)[label] == row["true_full_label"]
    image = transform(BytesIO(blob), run["geometry"])
    panels = ("clean", "mild", "strong")
    headings = ("Clean", "Mild blur (2 px)", "Strong blur (5 px)")
    outcome = ("Full label correct", "Only make correct", "Make also wrong")
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.0))
    fig.suptitle(f"True label: {row['true_full_label']}", y=.97, fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=.035, right=.965, bottom=.23, top=.78, wspace=.13)
    for ax, condition, heading, state, radius in zip(
        axes, panels, headings, outcome, run["radii"], strict=True
    ):
        shown = image.filter(ImageFilter.GaussianBlur(radius)) if radius else image
        ax.imshow(shown)
        ax.set_title(heading, fontsize=9)
        ax.set_axis_off()
        caption = fill(row[f"{condition}_full_label"], width=27)
        ax.text(.5, -.055, caption, transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax.text(.5, -.25, state, transform=ax.transAxes, ha="center", va="top", fontsize=8,
                color="#394D58")
        print(f"  {heading}: {row[f'{condition}_full_label']} | {state}", flush=True)
    for extension in ("png", "pdf"):
        path = RESULTS / f"paired_error_example.{extension}"
        fig.savefig(path, dpi=300)
        print(f"Saved {path.name}", flush=True)
    plt.close(fig)
    with (RESULTS / "paired_error_example.json").open("w", encoding="utf-8") as f:
        json.dump({"selection": "First test ID with the required three outcomes; "
                    "prefer a model that differs only by year under mild blur",
                   "year_only_at_mild": year_only, **row}, f, indent=2)

def main():
    print("Reading paired predictions from the completed experiment.", flush=True)
    with (RESULTS / "predictions.csv").open(newline="", encoding="utf-8") as f:
        predictions = list(csv.DictReader(f))
    clean_correct = [row for row in predictions
                     if row["clean_full_label"] == row["true_full_label"]]
    assert len(predictions) == 8017 and len(clean_correct) == 7168
    print(f"Selected {len(clean_correct):,}/{len(predictions):,} photos "
          "with the full label correct on the clean image.", flush=True)
    summarize(clean_correct)
    print("\nSaved error_transitions.csv. Selecting one illustrative photo.", flush=True)
    example, year_only = select_example(clean_correct)
    print(f"Image {example['image_id']} | true label: {example['true_full_label']}", flush=True)
    run = json.loads((WORK / "pilot.json").read_text())
    assert run["radii"] == [0, 2, 5]
    draw_example(example, run, year_only)

if __name__ == "__main__":
    main()
