"""Compare two pretrained car classifiers on the same blurred test images."""
import csv
from functools import partial
from hashlib import sha256
import json
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageFilter

from experiment import (
    BOOTSTRAP_DRAWS, CONDITIONS, LEVELS, RESULTS, SEED, bootstrap,
    manufacturer, score_test_set, write_csv,
)
from pilot import DATA, WORK, dataset_labels, make_batch, pilot_row, transform


MODEL = "twincar-group2/twincar-classifier"
REVISION = "e7877a0c51b1f412cb6e7731c215ed24ddcacdfe"
CHECKPOINT = WORK / "efficientnet_b3_stanford300_augv2_best.pt"
CHECKSUM = "d390d46ea5671f47fc70aa89db1fa579afd11ccc5a0284fa6777c9154edddbf6"


def predict_efficientnet(images, *, model, device, torch):
    resized = [image.resize((300, 300), Image.Resampling.BILINEAR) for image in images]
    batch = torch.from_numpy(make_batch(resized)).to(device, memory_format=torch.channels_last)
    with torch.inference_mode():
        return model(batch).argmax(dim=1).cpu().numpy()


def pilot_speed(pilot, public_labels, model_labels, predictor):
    samples = [pilot_row(index) for index in pilot["indices"]]
    images = [transform(path, pilot["geometry"]) for _, path in samples]
    target = [public_labels[entry["label"]] for entry, _ in samples]
    predicted = [model_labels[idx] for idx in predictor(images)]
    clean_correct = sum(truth == guess for truth, guess in zip(target, predicted, strict=True))
    print(f"Pilot clean full-label accuracy: {clean_correct}/{len(images)}.", flush=True)
    if clean_correct < len(images) / 3:
        raise RuntimeError("Pilot accuracy is too low to proceed without checking preprocessing.")
    started = perf_counter()
    for radius in pilot["radii"]:
        corrupted = [image.filter(ImageFilter.GaussianBlur(radius)) for image in images] if radius else images
        predictor(corrupted)
    elapsed = perf_counter() - started
    estimate = elapsed * 8017 / len(images)
    print(f"Estimated full inference: {estimate / 60:.1f} min plus dataset I/O.", flush=True)
    if estimate > 1200:
        raise RuntimeError("Pilot estimates over 20 minutes of inference.")


def compare_drops(resnet, efficientnet):
    keys = ("image_id", "source_path", "true_make", "true_full_label")
    for first, second in zip(resnet, efficientnet, strict=True):
        if any(str(first[key]) != str(second[key]) for key in keys):
            raise ValueError(f"Unpaired image at EfficientNet row {second['image_id']}.")

    def correct(rows):
        return np.array([
            [[row[f"{condition}_{level}"] == row[f"true_{level}"] for level in LEVELS]
             for condition in CONDITIONS] for row in rows
        ], dtype=np.int8)

    difference = correct(efficientnet) - correct(resnet)
    drops = difference[:, :1, :] - difference[:, 1:, :]
    rng = np.random.default_rng(SEED)
    n = len(drops)
    replicates = np.empty((BOOTSTRAP_DRAWS, 2, 2))
    for start in range(0, BOOTSTRAP_DRAWS, 32):
        stop = min(start + 32, BOOTSTRAP_DRAWS)
        indices = rng.integers(0, n, size=(stop - start, n), dtype=np.int32)
        replicates[start:stop] = drops[indices].mean(axis=1)
    low, high = np.percentile(replicates, [2.5, 97.5], axis=0)
    observed = drops.mean(axis=0)
    return [
        dict(condition=condition, level=level, n=n,
             efficientnet_minus_resnet_drop_pp=100 * observed[c, k],
             ci_low_pp=100 * low[c, k], ci_high_pp=100 * high[c, k])
        for c, condition in enumerate(CONDITIONS[1:])
        for k, level in enumerate(LEVELS)
    ]


def load_efficientnet(public_labels):
    local_deps = WORK / "architecture-deps"
    if local_deps.is_dir():
        sys.path.insert(0, str(local_deps))
    import timm
    import torch

    print("Verifying EfficientNet-B3 checkpoint and label order.", flush=True)
    if sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Checkpoint checksum does not match the published manifest.")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    assert checkpoint["model_arch"] == "efficientnet_b3" and checkpoint["image_size"] == 300
    model_labels = [label.replace("Ram C_V", "Ram C/V") for label in checkpoint["class_names"]]
    assert len(set(model_labels)) == len(set(public_labels)) == 196
    assert set(model_labels) == set(public_labels)
    metadata_makes = {row["fine_class_name"].replace("Ram C_V", "Ram C/V"): row["make"]
                      for row in checkpoint["label_mappings"]}
    assert metadata_makes == {label: manufacturer(label) for label in model_labels}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(6)
    model = timm.create_model("efficientnet_b3", pretrained=False, num_classes=196)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.eval().to(device, memory_format=torch.channels_last)
    print(f"Running on {device}; all 196 labels matched.", flush=True)
    predictor = partial(predict_efficientnet, model=model, device=device, torch=torch)
    return predictor, model_labels, device


def main():
    public_labels = dataset_labels(DATA)
    predictor, model_labels, device = load_efficientnet(public_labels)
    pilot = json.loads((WORK / "pilot.json").read_text())
    pilot_speed(pilot, public_labels, model_labels, predictor)

    print("Scoring the same 8,017 held-out images at 0, 2, and 5 px.", flush=True)
    predictions, elapsed = score_test_set(pilot, public_labels, model_labels, predictor)
    with (RESULTS / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        resnet = list(csv.DictReader(handle))
    contrasts = compare_drops(resnet, predictions)
    accuracy, differences, _ = bootstrap(predictions)
    write_csv(RESULTS / "efficientnet_predictions.csv", predictions)
    write_csv(RESULTS / "efficientnet_accuracy_and_drops.csv", accuracy)
    write_csv(RESULTS / "efficientnet_drop_differences.csv", differences)
    write_csv(RESULTS / "architecture_drop_comparison.csv", contrasts)
    metadata = dict(model=MODEL, revision=REVISION, checkpoint_sha256=CHECKSUM, n=len(predictions),
                    blur_canvas_px=224, model_input_px=300, blur_radii_px=pilot["radii"],
                    device=str(device), inference_seconds=elapsed)
    (RESULTS / "efficientnet_experiment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for row in accuracy:
        print(f"{row['condition']:6} {row['level']:10} accuracy {row['accuracy_pct']:6.2f}%  "
              f"drop {row['drop_pp']:6.2f} pp", flush=True)
    for row in contrasts:
        print(row, flush=True)
    print(f"Saved matched results after {elapsed:.1f} seconds of inference.", flush=True)


if __name__ == "__main__":
    main()
