"""Add lower Gaussian blur settings and summarize hierarchical accuracy."""
from concurrent.futures import ThreadPoolExecutor
import json
import re

import numpy as np
import pandas as pd

from compare_architectures import load_efficientnet
from experiment import BOOTSTRAP_DRAWS, RESULTS, SEED, score_test_set, write_csv
from pilot import DATA, MODEL_DATA, WORK, dataset_labels


NEW_CONDITIONS = ("sigma05", "sigma10", "sigma15")
RADII = (("clean", 0), ("sigma05", .5), ("sigma10", 1), ("sigma15", 1.5),
         ("mild", 2), ("strong", 5))
MATCH_KEYS = ["image_id", "source_path", "true_full_label", "true_make"]
YEAR = re.compile(r" [0-9]{4}$")


def checked_predictions(original, extension):
    base = pd.read_csv(original)
    extended = pd.read_csv(extension)
    for frame in (base, extended):
        assert len(frame) == frame.image_id.nunique() == 8017
    return base.merge(extended, on=MATCH_KEYS, validate="one_to_one").sort_values("image_id")


def condition_summary(model, data):
    assert len(data) == 8017
    class_sizes = data.groupby("true_full_label").image_id.transform("size").to_numpy()
    right = []
    for condition, sigma in RADII:
        truth = data.true_full_label
        prediction = data[f"{condition}_full_label"]
        assert truth.str.contains(YEAR).all() and prediction.str.contains(YEAR).all()
        full = prediction.eq(truth)
        year_ignored = prediction.str.replace(YEAR, "", regex=True).eq(
            truth.str.replace(YEAR, "", regex=True)
        )
        make = data[f"{condition}_make"].eq(data.true_make)
        assert (full <= year_ignored).all() and (year_ignored <= make).all()
        right.append(np.column_stack((make, year_ignored, full)))
    right = np.stack(right, axis=1)

    rng = np.random.default_rng(SEED)
    n = len(right)
    ci_samples = np.empty((BOOTSTRAP_DRAWS, len(RADII)))
    drop_samples = np.empty((BOOTSTRAP_DRAWS, len(RADII), 3))
    for start in range(0, BOOTSTRAP_DRAWS, 32):
        stop = min(start + 32, BOOTSTRAP_DRAWS)
        idx = rng.integers(0, n, size=(stop - start, n), dtype=np.int32)
        counts = right[idx].sum(axis=1)
        ci_samples[start:stop] = counts[:, :, 2] / counts[:, :, 0]
        drop_samples[start:stop] = 100 * (counts[:, :1] - counts) / n
    low, high = 100 * np.percentile(ci_samples, [2.5, 97.5], axis=0)
    drop_low, drop_high = np.percentile(drop_samples, [2.5, 97.5], axis=0)
    drops = 100 * (right[:, :1].sum(axis=0) - right.sum(axis=0)) / n
    contrast_low, contrast_high = np.percentile(
        drop_samples[:, :, 2] - drop_samples[:, :, 0], [2.5, 97.5], axis=0
    )
    rows = []
    for i, (condition, sigma) in enumerate(RADII):
        make_n, yearless_n, full_n = map(int, right[:, i].sum(axis=0))
        accuracy = 100 * full_n / make_n
        weighted = np.sum(right[:, i] / class_sizes[:, None], axis=0)
        rows.append(dict(
            model=model, sigma_px=sigma, n=n, make_n=make_n, year_ignored_n=yearless_n,
            full_n=full_n, make_accuracy_pct=100 * make_n / n,
            year_ignored_accuracy_pct=100 * yearless_n / n, full_accuracy_pct=100 * full_n / n,
            full_given_make_pct=accuracy, ci_low_pct=low[i], ci_high_pct=high[i],
            make_drop_pp=drops[i, 0], make_drop_ci_low_pp=drop_low[i, 0],
            make_drop_ci_high_pp=drop_high[i, 0], full_drop_pp=drops[i, 2],
            full_drop_ci_low_pp=drop_low[i, 2], full_drop_ci_high_pp=drop_high[i, 2],
            drop_contrast_pp=drops[i, 2] - drops[i, 0],
            drop_contrast_ci_low_pp=contrast_low[i], drop_contrast_ci_high_pp=contrast_high[i],
            class_balanced_full_given_make_pct=100 * weighted[2] / weighted[0],
        ))
        print(f"{model} σ={sigma:g}: make {100 * make_n / n:.2f}%, "
              f"year ignored {100 * yearless_n / n:.2f}%, full {100 * full_n / n:.2f}%, "
              f"full given make {accuracy:.2f}% ({full_n}/{make_n})", flush=True)
    return rows


def error_destinations(model, data):
    wrong = {
        condition: data.loc[data[f"{condition}_make"].ne(data.true_make), f"{condition}_make"]
        for condition in ("clean", "mild", "strong")
    }
    leaders = wrong["strong"].value_counts().head(3).index
    for condition, labels in wrong.items():
        for make in leaders:
            count = int(labels.eq(make).sum())
            yield dict(model=model, condition=condition, predicted_make=make,
                       count=count, wrong_n=len(labels), share_pct=100 * count / len(labels))


def main():
    public = dataset_labels(DATA)
    pilot = json.loads((WORK / "pilot.json").read_text())
    pilot["radii"] = [.5, 1, 1.5]
    resnet_output = RESULTS / "resnet_blur_extension.csv"
    efficientnet_output = RESULTS / "efficientnet_blur_extension.csv"

    def score_resnet():
        print("ResNet-50 starting the three added blur settings.", flush=True)
        rows, elapsed = score_test_set(pilot, public, dataset_labels(MODEL_DATA),
                                       conditions=NEW_CONDITIONS)
        write_csv(resnet_output, rows)
        print(f"ResNet-50 extension saved after {elapsed:.1f}s.", flush=True)

    def score_efficientnet():
        predictor, labels, _ = load_efficientnet(public)
        print("EfficientNet-B3 starting the three added blur settings.", flush=True)
        rows, elapsed = score_test_set(pilot, public, labels, predictor, NEW_CONDITIONS)
        write_csv(efficientnet_output, rows)
        print(f"EfficientNet-B3 extension saved after {elapsed:.1f}s.", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        resnet_job = pool.submit(score_resnet)
        efficientnet_job = pool.submit(score_efficientnet)
        resnet_job.result()
        efficientnet_job.result()

    stats, destinations = [], []
    for model, original, extension in (
        ("ResNet-50", RESULTS / "predictions.csv", resnet_output),
        ("EfficientNet-B3", RESULTS / "efficientnet_predictions.csv", efficientnet_output),
    ):
        predictions = checked_predictions(original, extension)
        stats.extend(condition_summary(model, predictions))
        destinations.extend(error_destinations(model, predictions))
    write_csv(RESULTS / "blur_hierarchy.csv", stats)
    write_csv(RESULTS / "blur_error_concentration.csv", destinations)
    print("Saved the six-setting hierarchy and error-concentration tables.", flush=True)


if __name__ == "__main__":
    main()
