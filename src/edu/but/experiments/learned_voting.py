import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from edu.but.experiments.cv_metrics import (
    _load_class_labels,
    _load_neuron_summary,
    _mean_std,
    _metadata_from_run_stats,
    _minority_class,
    _pivot_predictions,
    _read_csv,
)
from edu.but.experiments.cv_worker import classification_metrics


STRATEGIES = {
    "learned_margin_l2": "coef_l2_norm",
    "learned_margin_linf": "l1_norm",
}


def _balanced_sample_weights(y):
    values, counts = np.unique(y, return_counts=True)
    weights = np.empty(y.size, dtype=float)
    for value, count in zip(values, counts):
        weights[y == value] = y.size / (len(values) * count)
    return weights / weights.sum()


def _learn_simplex_weights(score_matrix, y_signed, regularization):
    n_neurons = score_matrix.shape[1]
    sample_weights = _balanced_sample_weights(y_signed)

    def objective(alpha):
        margin = y_signed * (score_matrix @ alpha)
        loss = np.sum(sample_weights * np.logaddexp(0.0, -margin))
        return float(loss + regularization * np.dot(alpha, alpha))

    if n_neurons == 1:
        alpha = np.ones(1)
        return alpha, True, 0, objective(alpha)

    initial = np.full(n_neurons, 1.0 / n_neurons)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_neurons,
        constraints={"type": "eq", "fun": lambda alpha: np.sum(alpha) - 1.0},
        options={"ftol": 1e-10, "maxiter": 1000, "disp": False},
    )
    alpha = np.clip(np.asarray(result.x, dtype=float), 0.0, None)
    total = float(alpha.sum())
    if not np.isfinite(total) or total <= 0.0:
        alpha = initial
        success = False
    else:
        alpha /= total
        success = bool(result.success)
    return alpha, success, int(result.nit), objective(alpha)


def _predict(score_matrix, alpha, first_neuron_predictions):
    ensemble_score = score_matrix @ alpha
    predictions = (ensemble_score > 0.0).astype(int)
    ties = ensemble_score == 0.0
    predictions[ties] = first_neuron_predictions[ties]
    return predictions


def _write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["weight_metric"], int(row["n_neurons"]))].append(row)

    output = []
    metric_keys = [
        "fit_time_sec",
        "objective",
        "nonzero_weights",
        "vote_accuracy",
        "vote_balanced_accuracy",
        "vote_minority_precision",
        "vote_minority_recall",
        "vote_minority_f1",
        "vote_train_accuracy",
        "vote_train_balanced_accuracy",
    ]
    for (strategy, depth), depth_rows in sorted(grouped.items()):
        item = {
            "weight_metric": strategy,
            "n_neurons": depth,
            "coverage_n": len(depth_rows),
            "optimizer_success_n": sum(r["optimizer_success"] for r in depth_rows),
        }
        for key in metric_keys:
            mean, std = _mean_std(r[key] for r in depth_rows)
            item[key] = mean
            item[f"{key}_std"] = std
        output.append(item)
    return output


def compute_learned_margin_voting(bundle_dir: Path, regularization=0.01):
    bundle_dir = Path(bundle_dir)
    raw_rows = _read_csv(bundle_dir / "raw_predictions.csv")
    neuron_rows = _read_csv(bundle_dir / "neuron_summary.csv")
    if not raw_rows:
        raise ValueError(f"No raw predictions in {bundle_dir}")

    meta = _metadata_from_run_stats(bundle_dir, raw_rows)
    labels = _load_class_labels(bundle_dir)
    predictions, scores, truth = _pivot_predictions(raw_rows)
    summaries = _load_neuron_summary(neuron_rows)
    rows = []

    for split_key in sorted(scores):
        train_indices = sorted(truth[split_key]["train"])
        test_indices = sorted(truth[split_key]["test"])
        y_train = np.asarray([int(truth[split_key]["train"][i]) for i in train_indices])
        y_test = np.asarray([int(truth[split_key]["test"][i]) for i in test_indices])
        y_signed = 2.0 * y_train - 1.0
        minority_encoded, minority_label = _minority_class(
            [str(v) for v in y_train], labels
        )
        built_n = max(scores[split_key]["train"])

        for strategy, norm_key in STRATEGIES.items():
            train_columns = []
            test_columns = []
            for depth in range(1, built_n + 1):
                norm = summaries[(split_key, depth)][norm_key]
                if norm is None or not np.isfinite(norm) or norm <= 0.0:
                    raise ValueError(
                        f"Invalid {norm_key} for split {split_key}, neuron {depth}."
                    )
                train_columns.append(
                    [scores[split_key]["train"][depth][i] / norm for i in train_indices]
                )
                test_columns.append(
                    [scores[split_key]["test"][depth][i] / norm for i in test_indices]
                )
                train_matrix = np.asarray(train_columns, dtype=float).T
                test_matrix = np.asarray(test_columns, dtype=float).T

                start = time.perf_counter()
                alpha, success, iterations, objective = _learn_simplex_weights(
                    train_matrix, y_signed, regularization
                )
                fit_time = float(time.perf_counter() - start)
                first_train = np.asarray(
                    [int(predictions[split_key]["train"][1][i]) for i in train_indices]
                )
                first_test = np.asarray(
                    [int(predictions[split_key]["test"][1][i]) for i in test_indices]
                )
                train_pred = _predict(train_matrix, alpha, first_train)
                test_pred = _predict(test_matrix, alpha, first_test)
                train_metrics = classification_metrics(
                    y_train, train_pred, int(minority_encoded)
                )
                test_metrics = classification_metrics(
                    y_test, test_pred, int(minority_encoded)
                )
                rows.append(
                    {
                        **meta,
                        "weight_metric": strategy,
                        "split_id": split_key[0],
                        "repeat_id": split_key[1],
                        "fold_id": split_key[2],
                        "n_neurons": depth,
                        "minority_class": minority_label,
                        "regularization": regularization,
                        "weights": ";".join(f"{value:.10g}" for value in alpha),
                        "nonzero_weights": int(np.count_nonzero(alpha > 1e-8)),
                        "optimizer_success": success,
                        "optimizer_iterations": iterations,
                        "objective": objective,
                        "fit_time_sec": fit_time,
                        "vote_accuracy": test_metrics["accuracy"],
                        "vote_balanced_accuracy": test_metrics["balanced_accuracy"],
                        "vote_minority_precision": test_metrics["minority_precision"],
                        "vote_minority_recall": test_metrics["minority_recall"],
                        "vote_minority_f1": test_metrics["minority_f1"],
                        "vote_train_accuracy": train_metrics["accuracy"],
                        "vote_train_balanced_accuracy": train_metrics["balanced_accuracy"],
                    }
                )

    metrics_dir = bundle_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    per_split_fields = list(rows[0])
    aggregate_rows = _aggregate(rows)
    aggregate_fields = list(aggregate_rows[0])
    _write_csv(metrics_dir / "learned_margin_per_split_metrics.csv", rows, per_split_fields)
    _write_csv(metrics_dir / "learned_margin_results.csv", aggregate_rows, aggregate_fields)
    with (metrics_dir / "learned_margin_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_bundle_dir": str(bundle_dir),
                "training_data": "in-split training scores only",
                "test_data_use": "evaluation only",
                "constraints": "alpha_i >= 0; sum_i alpha_i = 1",
                "objective": "class-balanced logistic loss + lambda * ||alpha||_2^2",
                "regularization": regularization,
                "strategies": STRATEGIES,
                "optimizer": "SLSQP",
                "tie_break": "first neuron prediction",
            },
            handle,
            indent=2,
        )
    print(f"saved learned-margin metrics: {metrics_dir}")
    return metrics_dir
