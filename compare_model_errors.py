"""Compare both checkpoints' error transitions and strong-blur wrong makes."""
from collections import Counter
import csv

import numpy as np

from experiment import BOOTSTRAP_DRAWS, RESULTS, SEED, write_csv
from plot_errors import CATEGORIES, CONDITIONS, classify


def load_predictions(filename):
    with (RESULTS / filename).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["image_id"]: row for row in rows}
    assert len(rows) == len(by_id) == 8017
    return by_id


def paired_intervals(changes):
    rng = np.random.default_rng(SEED)
    samples = np.empty((BOOTSTRAP_DRAWS, len(CATEGORIES)))
    n = len(changes)
    for start in range(0, BOOTSTRAP_DRAWS, 32):
        stop = min(start + 32, BOOTSTRAP_DRAWS)
        indices = rng.integers(n, size=(stop - start, n), dtype=np.int32)
        samples[start:stop] = changes[indices].mean(axis=1)
    return 100 * np.percentile(samples, [2.5, 97.5], axis=0)


def main():
    print("Loading matched predictions from both checkpoints.", flush=True)
    resnet = load_predictions("predictions.csv")
    efficientnet = load_predictions("efficientnet_predictions.csv")
    assert resnet.keys() == efficientnet.keys()
    eligible = []
    for image_id, first in resnet.items():
        second = efficientnet[image_id]
        for key in ("source_path", "true_make", "true_full_label"):
            assert first[key] == second[key]
        if all(row["clean_full_label"] == row["true_full_label"] for row in (first, second)):
            eligible.append((first, second))
    n = len(eligible)
    assert n > 0
    print(f"Both checkpoints got the clean full label right on {n:,} images.", flush=True)

    transitions = []
    for condition in CONDITIONS:
        outcomes = np.array([[classify(row, condition) for row in image] for image in eligible])
        indicators = (outcomes[:, :, None] == CATEGORIES).astype(np.int8)
        counts = indicators.sum(axis=0)
        assert counts.sum(axis=1).tolist() == [n, n]
        difference = indicators[:, 1, :] - indicators[:, 0, :]
        low, high = paired_intervals(difference)
        print(f"{condition.capitalize()} blur, shared clean-correct subset:", flush=True)
        for i, category in enumerate(CATEGORIES):
            res_count, eff_count = map(int, counts[:, i])
            delta = 100 * (eff_count - res_count) / n
            transitions.append(dict(
                condition=condition, outcome=category, common_n=n,
                resnet_count=res_count, resnet_pct=100 * res_count / n,
                efficientnet_count=eff_count, efficientnet_pct=100 * eff_count / n,
                efficientnet_minus_resnet_pp=delta, ci_low_pp=low[i], ci_high_pp=high[i],
            ))
            print(f"  {category}: ResNet {res_count:,} ({100 * res_count / n:.2f}%) | "
                  f"EfficientNet {eff_count:,} ({100 * eff_count / n:.2f}%) | "
                  f"difference {delta:+.2f} pp [{low[i]:+.2f}, {high[i]:+.2f}]", flush=True)

    destinations = []
    print("Strong-blur wrong make destinations on the full test set:", flush=True)
    for model, rows in (("ResNet-50", resnet), ("EfficientNet-B3", efficientnet)):
        wrong = Counter(
            row["strong_make"] for row in rows.values() if row["strong_make"] != row["true_make"]
        )
        denominator = wrong.total()
        ranked = sorted(wrong.items(), key=lambda item: (-item[1], item[0]))
        for rank, (make, count) in enumerate(ranked, start=1):
            destinations.append(dict(
                model=model, rank=rank, wrong_predicted_make=make, count=count,
                wrong_make_n=denominator, share_pct=100 * count / denominator,
            ))
        top_three = sum(count for _, count in ranked[:3])
        print(f"  {model}: {denominator:,} wrong makes; top three account for "
              f"{100 * top_three / denominator:.2f}%.", flush=True)
        for make, count in ranked[:3]:
            print(f"    {make}: {count:,} ({100 * count / denominator:.2f}%)", flush=True)

    write_csv(RESULTS / "architecture_error_transitions.csv", transitions)
    write_csv(RESULTS / "architecture_strong_wrong_makes.csv", destinations)
    print("Saved architecture_error_transitions.csv and architecture_strong_wrong_makes.csv.", flush=True)


if __name__ == "__main__":
    main()
