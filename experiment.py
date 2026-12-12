
"""Run the paired blur experiment and bootstrap image-level accuracy changes."""
import csv
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import ImageFilter
import pyarrow.parquet as pq

from pilot import DATA, MODEL_DATA, WORK, dataset_labels, model_session, predict, transform

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONDITIONS = ("clean", "mild", "strong")
LEVELS = ("make", "full_label")
EXPECTED_ROWS = 8041
BOOTSTRAP_DRAWS = 5000
SEED = 507
BATCH_SIZE = 24
MULTIWORD_MAKES = ("AM General", "Aston Martin", "Land Rover")


def manufacturer(category):
    return next(
        (make for make in MULTIWORD_MAKES if category.startswith(make + " ")),
        category.split()[0],
    )


def write_csv(path, records):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def pilot_examples(pilot):
    return {
        idx: json.loads((WORK / "pilot-images" / f"{idx}.json").read_text())["label"]
        for idx in pilot["indices"]
    }


def score_test_set(pilot, public_labels, model_labels, image_predictor=None, conditions=CONDITIONS):
    paths = sorted(WORK.glob("test-*.parquet"))
    files = [pq.ParquetFile(path) for path in paths]
    assert len(files) == 2
    assert sum(f.metadata.num_rows for f in files) == EXPECTED_ROWS
    omitted = pilot_examples(pilot)
    assert len(omitted) == 24
    matched_omitted = set()
    if image_predictor is None:
        image_predictor = partial(predict, model_session(), normalization=pilot["normalization"])
    records = []
    image_id = 0
    started = perf_counter()
    next_log = 500

    for file in files:
        label_metadata = json.loads(file.schema_arrow.metadata[b"huggingface"])
        label_order = label_metadata["info"]["features"]["label"]["names"]
        assert label_order == public_labels
        for batch in file.iter_batches(batch_size=BATCH_SIZE, columns=["image", "label"]):
            clean_images = []
            batch_records = []
            for row in batch.to_pylist():
                idx = image_id
                image_id += 1
                label = row["label"]
                if idx in omitted:
                    assert label == omitted[idx], f"Pilot label mismatch at image {idx}"
                    matched_omitted.add(idx)
                    continue
                image = row["image"]
                clean_images.append(transform(BytesIO(image["bytes"]), pilot["geometry"]))
                category = public_labels[label]
                batch_records.append({
                    "image_id": idx, "source_path": image["path"],
                    "true_full_label": category, "true_make": manufacturer(category)
                })

            if not batch_records:
                continue
            for condition, radius in zip(conditions, pilot["radii"], strict=True):
                images = [im.filter(ImageFilter.GaussianBlur(radius)) for im in clean_images] if radius else clean_images
                ids = image_predictor(images)
                for record, cls in zip(batch_records, ids, strict=True):
                    category = model_labels[cls]
                    record[f"{condition}_full_label"] = category
                    record[f"{condition}_make"] = manufacturer(category)
            records.extend(batch_records)
            if len(records) >= next_log:
                print(f"{len(records):,}/8,017 images scored in {perf_counter()-started:.1f}s", flush=True)
                next_log += 500

    assert matched_omitted == set(omitted)
    assert len(records) == EXPECTED_ROWS - len(omitted)
    assert len({r["image_id"] for r in records}) == len(records)
    assert not (set(omitted) & {r["image_id"] for r in records})
    return records, perf_counter() - started


def bootstrap(records):
    correct = np.array([
        [[r[f"{condition}_{level}"] == r[f"true_{level}"]
          for level in LEVELS] for condition in CONDITIONS]
        for r in records
    ], dtype=np.int8)
    assert np.all(correct[:, :, 1] <= correct[:, :, 0])
    n = len(correct)
    rng = np.random.default_rng(SEED)
    acceleration = np.empty((BOOTSTRAP_DRAWS, len(CONDITIONS), len(LEVELS)), dtype=float)

    for start in range(0, BOOTSTRAP_DRAWS, 32):
        stop = min(start + 32, BOOTSTRAP_DRAWS)
        idx = rng.integers(0, n, size=(stop - start, n), dtype=np.int32)
        acceleration[start:stop] = correct[idx].mean(axis=1)

    accuracy = correct.mean(axis=0)
    drop = accuracy[0] - accuracy
    replicate_drops = acceleration[:, :1, :] - acceleration
    bounds_accuracy = np.percentile(acceleration, [2.5, 97.5], axis=0)
    bounds_drop = np.percentile(replicate_drops, [2.5, 97.5], axis=0)

    results = []
    for c, condition in enumerate(CONDITIONS):
        for k, level in enumerate(LEVELS):
            results.append({
                "condition": condition, "level": level, "n": n,
                "correct": int(correct[:, c, k].sum()),
                "accuracy_pct": 100 * accuracy[c, k],
                "accuracy_ci_low_pct": 100 * bounds_accuracy[0, c, k],
                "accuracy_ci_high_pct": 100 * bounds_accuracy[1, c, k],
                "drop_pp": 100 * drop[c, k],
                "drop_ci_low_pp": 100 * bounds_drop[0, c, k],
                "drop_ci_high_pp": 100 * bounds_drop[1, c, k],
            })

    differences = []
    for c in (1, 2):
        gap = replicate_drops[:, c, 1] - replicate_drops[:, c, 0]
        low, high = np.percentile(gap, [2.5, 97.5])
        differences.append({
            "condition": CONDITIONS[c], "contrast": "full-label drop minus make drop",
            "difference_pp": 100 * (drop[c, 1] - drop[c, 0]),
            "ci_low_pp": 100 * low, "ci_high_pp": 100 * high,
        })

    baselines = []
    for level in LEVELS:
        labels, counts = np.unique([r[f"true_{level}"] for r in records], return_counts=True)
        i = int(np.argmax(counts))
        baselines.append({
            "level": level, "classes_observed": len(labels), "majority_label": labels[i],
            "majority_count": int(counts[i]),
            "majority_accuracy_pct": 100 * counts[i] / n,
        })
    return results, differences, baselines


def main():
    pilot = json.loads((WORK / "pilot.json").read_text())
    assert pilot["geometry"] == "square" and pilot["normalization"] == "imagenet"
    assert pilot["radii"] == [0, 2, 5]
    public_labels = dataset_labels(DATA)
    model_labels = dataset_labels(MODEL_DATA)
    assert len(set(public_labels)) == len(set(model_labels)) == 196
    assert set(public_labels) == set(model_labels)

    RESULTS.mkdir(exist_ok=True)
    records, elapsed = score_test_set(pilot, public_labels, model_labels)
    write_csv(RESULTS / "predictions.csv", records)
    results, differences, baselines = bootstrap(records)
    write_csv(RESULTS / "accuracy_and_drops.csv", results)
    write_csv(RESULTS / "drop_differences.csv", differences)
    write_csv(RESULTS / "majority_baselines.csv", baselines)
    (RESULTS / "experiment.json").write_text(json.dumps({
        "dataset": DATA, "model_label_order_source": MODEL_DATA,
        "model": "zededa/resnet50-cars",
        "model_revision": "f9c0525ba686311fc344038eece4c65b2069cf21",
        "model_sha256": sha256((WORK / "resnet50_cars_enhanced.onnx").read_bytes()).hexdigest(),
        "test_rows": EXPECTED_ROWS, "scored_images": len(records),
        "pilot_image_ids_excluded": pilot["indices"], "resize_px": [224, 224],
        "normalization": pilot["normalization"], "blur_radii_px": pilot["radii"],
        "inference_seconds": elapsed, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": SEED,
    }, indent=2))
    for table in (results, differences, baselines):
        for row in table:
            print(row, flush=True)


if __name__ == "__main__":
    main()
