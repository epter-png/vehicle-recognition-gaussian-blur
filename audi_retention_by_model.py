"""Count Audi images still correct after strong blur, by exact true label."""
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "results"
EARLY, LATE = "2009 and earlier", "2010 and later"
TASKS = (("make", "Brand recognition"), ("full_label", "Full vehicle recognition"))


def main():
    print("Reading Audi's matched clean and 5 px predictions.", flush=True)
    predictions = pd.read_csv(RESULTS / "predictions.csv")
    assert len(predictions) == predictions.image_id.nunique() == 8017
    audi = predictions[predictions.true_make.eq("Audi")].copy()
    audi["model_year"] = audi.true_full_label.str.extract(r"(\d{4})$")[0].astype(int)
    audi["year_group"] = np.where(audi.model_year.le(2009), EARLY, LATE)
    keys = ["year_group", "model_year", "true_full_label"]
    audi_groups = audi.groupby(keys)
    counts = audi_groups.size().rename("all_images_n").to_frame()
    prior = pd.read_csv(RESULTS / "top10_brand_year_retention.csv")
    prior = prior[prior.true_make.eq("Audi")].set_index(["task", "year_group"])
    for task, title in TASKS:
        clean = audi[f"clean_{task}"].eq(audi[f"true_{task}"])
        strong = audi[f"strong_{task}"].eq(audi[f"true_{task}"])
        audi["clean_correct"] = clean
        audi["still_correct"] = clean & strong
        task_counts = audi.groupby(keys)[["clean_correct", "still_correct"]].sum()
        totals = task_counts.groupby(level="year_group").sum().reindex([EARLY, LATE])
        np.testing.assert_array_equal(
            totals.to_numpy(), prior.loc[task].reindex([EARLY, LATE])[["eligible_n", "still_correct_n"]].to_numpy()
        )
        print(f"\n{title} | clean correct and still correct at 5 px:", flush=True)
        print(task_counts.to_string(), flush=True)
        counts = counts.join(task_counts.add_prefix(f"{task}_"))

    path = RESULTS / "audi_retention_by_model.csv"
    counts.to_csv(path)
    print(f"\nSaved {path}", flush=True)


if __name__ == "__main__":
    main()
