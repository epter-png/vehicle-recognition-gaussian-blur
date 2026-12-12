"""Describe blur sensitivity by true manufacturer using saved predictions."""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
CONDITIONS = ("clean", "mild", "strong")
LEVELS = ("make", "full_label")

def main():
    print("Reading saved predictions; this step does not run the model.", flush=True)
    predictions = pd.read_csv(RESULTS / "predictions.csv")
    assert len(predictions) == predictions.image_id.nunique() == 8017
    correctness = {
        f"{condition}_{level}_accuracy_pct":
            100 * predictions[f"{condition}_{level}"].eq(predictions[f"true_{level}"])
        for condition in CONDITIONS for level in LEVELS
    }
    scores = pd.DataFrame(correctness)
    scores["true_make"] = predictions["true_make"]
    grouped = scores.groupby("true_make", sort=False)
    summary = grouped.mean()
    summary.insert(0, "n", grouped.size())
    for condition in CONDITIONS[1:]:
        for level in LEVELS:
            summary[f"{condition}_{level}_drop_pp"] = (
                summary[f"clean_{level}_accuracy_pct"] -
                summary[f"{condition}_{level}_accuracy_pct"]
            )

    summary = summary.reset_index().sort_values(["n", "true_make"], ascending=[False, True])
    assert len(summary) == 49 and summary.n.sum() == len(predictions)
    path = RESULTS / "accuracy_by_make.csv"
    summary.to_csv(path, index=False)
    print("Computed percentages for 49 true brands. Showing the 10 with the most images.", flush=True)

    for row in summary.head(10).itertuples(index=False):
        print(f"{row.true_make:14} n={row.n:3d} | "
              f"make: {row.clean_make_accuracy_pct:5.1f} -> "
              f"{row.mild_make_accuracy_pct:5.1f} -> {row.strong_make_accuracy_pct:5.1f}% | "
              f"full: {row.clean_full_label_accuracy_pct:5.1f} -> "
              f"{row.mild_full_label_accuracy_pct:5.1f} -> "
              f"{row.strong_full_label_accuracy_pct:5.1f}%", flush=True)
    print(f"Saved {path.name}", flush=True)

if __name__ == "__main__":
    main()
