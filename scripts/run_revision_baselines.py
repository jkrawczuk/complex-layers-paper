#!/usr/bin/env python3
"""Evaluate unlayered L1 logistic regression and random forest on revision splits."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pb.experiments.cv_run import build_splitter
from pb.experiments.cv_worker import classification_metrics, minority_class_label, standardize_train_test
from pb.layers.utils import load_data


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_lr_predictions(bundle):
    with (bundle / "raw_predictions.csv").open(newline="", encoding="utf-8") as file:
        return {
            (int(row["split_id"]), row["set"], int(row["sample_index"])): (
                int(row["y_true"]), int(row["pred_n1"])
            )
            for row in csv.DictReader(file)
        }


def evaluate_dataset(dataset, out_dir):
    X, labels = load_data(ROOT / "data" / f"{dataset}.csv")
    encoder = LabelEncoder().fit(labels)
    y = encoder.transform(labels)
    splitter, _ = build_splitter(10, 10, 42)
    lr_bundles = {
        f"lr_l1_target{target}": ROOT / "results" / "revision" / dataset / "logreg" / f"target{target}"
        for target in (5, 25)
    }
    lr_predictions = {name: read_lr_predictions(bundle) for name, bundle in lr_bundles.items()}
    lr_calibration = {
        name: {row["split_id"]: row for row in json.loads((bundle / "split_summaries.json").read_text())}
        for name, bundle in lr_bundles.items()
    }
    raw, metrics = [], []
    for split_id, (train, test) in enumerate(splitter.split(X, y), 1):
        repeat, fold = divmod(split_id - 1, 10)
        X_train, X_test = standardize_train_test(X[train], X[test])
        forest = RandomForestClassifier(
            n_estimators=500, max_features="sqrt", class_weight="balanced",
            random_state=42, n_jobs=1,
        )
        forest.fit(X_train, y[train])
        minority = minority_class_label(y[train])
        for set_name, indices, features in (("train", train, X_train), ("test", test, X_test)):
            predictions = {"random_forest": forest.predict(features)}
            for name, source in lr_predictions.items():
                values = [source[(split_id, set_name, int(index))] for index in indices]
                truth, pred = np.asarray(values).T
                if not np.array_equal(truth, y[indices]):
                    raise RuntimeError(f"Original LR split does not match {dataset}, {split_id}.")
                predictions[name] = pred
            for name, pred in predictions.items():
                identity = {
                    "dataset": dataset, "model": name, "split_id": split_id,
                    "repeat_id": repeat + 1, "fold_id": fold + 1, "set": set_name,
                }
                calibration = lr_calibration.get(name, {}).get(split_id, {})
                for index, truth, prediction in zip(indices, y[indices], pred):
                    raw.append({
                        **identity, "sample_index": int(index),
                        "y_true": int(truth), "y_pred": int(prediction),
                    })
                metrics.append({
                    **identity,
                    "C": calibration.get("C", ""),
                    "selected_features": calibration.get("first_neuron_features", ""),
                    "positive_class": str(encoder.classes_[1]),
                    "negative_class": str(encoder.classes_[0]),
                    "minority_class": str(encoder.classes_[minority]),
                    **classification_metrics(y[indices], pred, minority),
                })
        if split_id % 10 == 0:
            print(f"{dataset}: {split_id}/100 folds", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "raw_predictions.csv", raw)
    write_csv(out_dir / "per_split_metrics.csv", metrics)
    summary = []
    metric_names = list(classification_metrics(y, y, minority_class_label(y)))
    for name in sorted({row["model"] for row in metrics}):
        rows = [row for row in metrics if row["model"] == name and row["set"] == "test"]
        result = {"dataset": dataset, "model": name, "coverage": len(rows)}
        for metric in metric_names:
            values = [row[metric] for row in rows]
            result[metric] = float(np.mean(values))
            result[f"{metric}_std"] = float(np.std(values, ddof=1))
        summary.append(result)
    write_csv(out_dir / "results.csv", summary)
    (out_dir / "config.json").write_text(json.dumps({
        "folds": 10, "repeats": 10, "seed": 42,
        "standardize": "training-fold mean and standard deviation",
        "lr": "unlayered first-neuron predictions from the matching revision runs",
        "lr_sources": {name: str(bundle.relative_to(ROOT)) for name, bundle in lr_bundles.items()},
        "random_forest": forest.get_params(),
        "class_labels": {i: str(label) for i, label in enumerate(encoder.classes_)},
    }, indent=2), encoding="utf-8")
    return summary


def main():
    out = ROOT / "results" / "revision_baselines"
    combined = []
    for dataset in ("colon_cancer", "synthetic_signal"):
        combined.extend(evaluate_dataset(dataset, out / dataset))
    write_csv(out / "results.csv", combined)


if __name__ == "__main__":
    main()
