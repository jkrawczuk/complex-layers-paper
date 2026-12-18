import time

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

from pb.experiments.ground_truth import summarize_feature_recovery
from pb.layers.complex import ComplexL1NeuronsClassifier

_PAR_X = None
_PAR_Y = None


def features_for_neuron(counts, n_neuron):
    if n_neuron < 1:
        return None
    if len(counts) < n_neuron:
        return None
    return float(counts[n_neuron - 1])


def objective_for_neuron(objectives, n_neuron):
    if n_neuron < 1:
        return None
    if len(objectives) < n_neuron:
        return None
    value = objectives[n_neuron - 1]
    if value is None:
        return None
    return value


def class_counts_as_str(y_values):
    labels, counts = np.unique(y_values, return_counts=True)
    return ";".join(f"{label}:{int(count)}" for label, count in zip(labels, counts))


def minority_class_label(y_values):
    labels, counts = np.unique(y_values, return_counts=True)
    if len(labels) == 0:
        raise ValueError("Expected at least one class label.")
    return labels[np.argmin(counts)]


def classification_metrics(y_true, y_pred, minority_label):
    labels = sorted(set(y_true) | set(y_pred) | {minority_label})
    negative, positive = labels[0], labels[-1]
    return {
        "sensitivity": float(recall_score(y_true, y_pred, pos_label=positive, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=negative, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "minority_precision": float(
            precision_score(y_true, y_pred, pos_label=minority_label, zero_division=0)
        ),
        "minority_recall": float(
            recall_score(y_true, y_pred, pos_label=minority_label, zero_division=0)
        ),
        "minority_f1": float(f1_score(y_true, y_pred, pos_label=minority_label, zero_division=0)),
    }


def init_worker(X, y):
    global _PAR_X, _PAR_Y
    _PAR_X = X
    _PAR_Y = y


def standardize_train_test(X_train, X_test):
    mean = X_train.mean(axis=0)
    scale = X_train.std(axis=0, ddof=1)
    scale = np.where(scale == 0.0, 1.0, scale)
    return (X_train - mean) / scale, (X_test - mean) / scale


def calibrate_c(X_train, y_train, clf, target):
    """Search the sparsity path using training labels and feature counts only."""
    if not 1 <= target <= X_train.shape[1]:
        raise ValueError("Target feature count must be between 1 and the number of features.")
    y_encoded = LabelEncoder().fit_transform(y_train)
    weights = clf._build_sample_weight(y_encoded)
    trials = {}

    def evaluate(C):
        if C not in trials:
            clf.C = C
            estimator = clf._make_base_estimator()
            estimator.fit(X_train, y_encoded, sample_weight=weights)
            coefficients = np.asarray(estimator.coef_).reshape(1, -1)
            trials[C] = int(np.count_nonzero(np.abs(coefficients) > clf.zero_threshold))
        return trials[C]

    # Fixed geometric search, independent of the dataset and previous full-data fits.
    low, high = 0.125, 1.0
    evaluate(low)
    max_c = 256.0 if clf.base_model == "logreg" else 64.0
    while evaluate(high) < target and high < max_c:
        low = high
        high *= 2
    for _ in range(12):
        if target in trials.values():
            break
        if trials[high] < target:
            # The requested width may be unavailable along the sparsity path.
            # Refine around the closest observed width rather than extrapolating.
            ordered = sorted(trials)
            best = min(ordered, key=lambda C: (abs(trials[C] - target), C))
            index = ordered.index(best)
            low = ordered[max(0, index - 1)]
            high = ordered[min(len(ordered) - 1, index + 1)]
            if low == high:
                break
        mid = float(np.sqrt(low * high))
        if mid in trials:
            break
        count = evaluate(mid)
        if count < target:
            low = mid
        else:
            high = mid
    usable = [(C, count) for C, count in trials.items() if count > 0]
    if not usable:
        raise RuntimeError("Calibration did not find a nonzero first neuron.")
    selected_c, selected_count = min(
        usable, key=lambda pair: (abs(pair[1] - target), pair[0])
    )
    clf.C = selected_c
    return selected_c, selected_count, trials


def run_single_split(task):
    split_idx = task["split_idx"]
    repeat_idx = task["repeat_idx"]
    fold_idx = task["fold_idx"]
    train_idx = task["train_idx"]
    test_idx = task["test_idx"]
    cfg = task["cfg"]

    X = _PAR_X
    y = _PAR_Y
    if X is None or y is None:
        raise RuntimeError("Worker data not initialized.")

    fit_start = time.perf_counter()
    X_train = X[train_idx]
    X_test = X[test_idx]
    if cfg.get("standardize_features", False):
        X_train, X_test = standardize_train_test(X_train, X_test)

    clf = ComplexL1NeuronsClassifier(
        n_neurons=cfg["n_neurons"],
        base_model=cfg["base_model"],
        C=cfg["C"],
        class_weight_mode=cfg.get("class_weight_mode", "balanced"),
        max_iter=5000,
        random_state=cfg["random_state"],
        verbose=cfg["verbose"],
    )
    target = cfg.get("target_features")
    trials = {}
    calibrated_count = None
    if target is not None:
        _, calibrated_count, trials = calibrate_c(X_train, y[train_idx], clf, target)
    clf.fit(X_train, y[train_idx])
    if calibrated_count is not None and len(clf.get_feature_groups()[0]) != calibrated_count:
        raise RuntimeError("First-neuron width changed after calibration.")
    fit_time_sec = float(time.perf_counter() - fit_start)

    P_test = clf.vote_matrix(X_test)
    P_train = clf.vote_matrix(X_train)
    built_n = int(P_test.shape[1])
    counts_full = [len(g) for g in clf.get_feature_groups()]
    feature_groups_full = [np.asarray(g, dtype=int) for g in clf.get_feature_groups()]
    input_feature_groups_full = [
        np.asarray(g, dtype=int) for g in clf.get_input_feature_groups()
    ]
    objectives_full = [
        getattr(n, "common_objective_", getattr(n, "final_objective_", None))
        for n in clf.neurons_
    ]
    gt = cfg.get("ground_truth")

    y_train = y[train_idx]
    y_test = y[test_idx]
    y_train_enc = clf._label_encoder.transform(y_train)
    y_test_enc = clf._label_encoder.transform(y_test)
    minority_label = minority_class_label(y_train)
    class_counts_train = class_counts_as_str(y_train)
    class_counts_test = class_counts_as_str(y_test)

    per_n_rows = []
    raw_prediction_rows = []
    neuron_summary_rows = []
    selected_feature_rows = []
    raw_by_set_sample = {}
    for sample_index, y_true in zip(train_idx, y_train_enc):
        raw_by_set_sample[("train", int(sample_index))] = {
            "split_id": split_idx,
            "repeat_id": repeat_idx,
            "fold_id": fold_idx,
            "set": "train",
            "sample_index": int(sample_index),
            "y_true": int(y_true),
        }
    for sample_index, y_true in zip(test_idx, y_test_enc):
        raw_by_set_sample[("test", int(sample_index))] = {
            "split_id": split_idx,
            "repeat_id": repeat_idx,
            "fold_id": fold_idx,
            "set": "test",
            "sample_index": int(sample_index),
            "y_true": int(y_true),
        }
    pred_n1 = None
    pred_n2 = None
    cumulative_selected = set()
    for n in range(1, min(cfg["n_neurons"], built_n) + 1):
        y_pred_test = clf.predict_with_votes(P_test, n)
        y_pred_train = clf.predict_with_votes(P_train, n)
        vote_test_metrics = classification_metrics(y_test, y_pred_test, minority_label)
        vote_train_metrics = classification_metrics(y_train, y_pred_train, minority_label)

        neuron_pred_test = P_test[:, n - 1].astype(int)
        neuron_pred_train = P_train[:, n - 1].astype(int)
        neuron_pred_labels_test = clf._label_encoder.inverse_transform(neuron_pred_test)
        neuron_pred_labels_train = clf._label_encoder.inverse_transform(neuron_pred_train)
        neuron_test_metrics = classification_metrics(y_test, neuron_pred_labels_test, minority_label)
        neuron_train_metrics = classification_metrics(y_train, neuron_pred_labels_train, minority_label)

        objective_n = objective_for_neuron(objectives_full, n)
        loss_n = objective_n[0] if isinstance(objective_n, tuple) and len(objective_n) > 0 else None
        l1_n = objective_n[1] if isinstance(objective_n, tuple) and len(objective_n) > 1 else None
        feature_n = features_for_neuron(counts_full, n)
        selected_n = feature_groups_full[n - 1]
        cumulative_selected.update(int(v) for v in selected_n.tolist())

        recovery_n = None
        cumulative_recovery = None
        if gt is not None:
            recovery_n = summarize_feature_recovery(selected_n, gt)
            cumulative_recovery = summarize_feature_recovery(sorted(cumulative_selected), gt)

        for sample_index, y_true, y_pred in zip(
            train_idx,
            y_train_enc,
            neuron_pred_train,
        ):
            raw_by_set_sample[("train", int(sample_index))][f"pred_n{n}"] = int(y_pred)
        for sample_index, y_true, y_pred in zip(
            test_idx,
            y_test_enc,
            neuron_pred_test,
        ):
            raw_by_set_sample[("test", int(sample_index))][f"pred_n{n}"] = int(y_pred)

        neuron_summary_rows.append(
            {
                "split_id": split_idx,
                "repeat_id": repeat_idx,
                "fold_id": fold_idx,
                "n_neuron": n,
                "features_nth_neuron": feature_n,
                "informative_selected_nth": None
                if recovery_n is None
                else recovery_n["informative_selected"],
                "noise_selected_nth": None if recovery_n is None else recovery_n["noise_selected"],
                "feature_precision_nth": None if recovery_n is None else recovery_n["precision"],
                "feature_recall_nth": None if recovery_n is None else recovery_n["recall"],
                "feature_weight_recall_nth": None
                if recovery_n is None
                else recovery_n["weighted_recall"],
                "noise_fraction_nth": None if recovery_n is None else recovery_n["noise_fraction"],
                "cumulative_informative_selected": None
                if cumulative_recovery is None
                else cumulative_recovery["informative_selected"],
                "cumulative_feature_precision": None
                if cumulative_recovery is None
                else cumulative_recovery["precision"],
                "cumulative_feature_recall": None
                if cumulative_recovery is None
                else cumulative_recovery["recall"],
                "cumulative_feature_weight_recall": None
                if cumulative_recovery is None
                else cumulative_recovery["weighted_recall"],
                "cumulative_noise_fraction": None
                if cumulative_recovery is None
                else cumulative_recovery["noise_fraction"],
                "loss": loss_n,
                "l1_norm": l1_n,
            }
        )

        neuron = clf.neurons_[n - 1]
        coef = np.asarray(getattr(neuron, "coef_", []), dtype=float).reshape(-1)
        input_features = input_feature_groups_full[n - 1]
        if coef.size:
            coef_by_feature = {
                int(feature): float(coef[local_idx])
                for local_idx, feature in enumerate(input_features)
                if local_idx < coef.size
            }
        else:
            coef_by_feature = {}
        for feature_index in selected_n:
            selected_feature_rows.append(
                {
                    "split_id": split_idx,
                    "repeat_id": repeat_idx,
                    "fold_id": fold_idx,
                    "n_neuron": n,
                    "feature_index": int(feature_index),
                    "coefficient": coef_by_feature.get(int(feature_index), ""),
                }
            )

        per_n_rows.append(
            {
                "n_neurons": n,
                "minority_class": str(minority_label),
                "vote_accuracy": vote_test_metrics["accuracy"],
                "vote_balanced_accuracy": vote_test_metrics["balanced_accuracy"],
                "vote_minority_precision": vote_test_metrics["minority_precision"],
                "vote_minority_recall": vote_test_metrics["minority_recall"],
                "vote_minority_f1": vote_test_metrics["minority_f1"],
                "vote_train_accuracy": vote_train_metrics["accuracy"],
                "vote_train_balanced_accuracy": vote_train_metrics["balanced_accuracy"],
                "vote_train_minority_precision": vote_train_metrics["minority_precision"],
                "vote_train_minority_recall": vote_train_metrics["minority_recall"],
                "vote_train_minority_f1": vote_train_metrics["minority_f1"],
                "neuron_accuracy": neuron_test_metrics["accuracy"],
                "neuron_balanced_accuracy": neuron_test_metrics["balanced_accuracy"],
                "neuron_minority_precision": neuron_test_metrics["minority_precision"],
                "neuron_minority_recall": neuron_test_metrics["minority_recall"],
                "neuron_minority_f1": neuron_test_metrics["minority_f1"],
                "neuron_train_accuracy": neuron_train_metrics["accuracy"],
                "neuron_train_balanced_accuracy": neuron_train_metrics["balanced_accuracy"],
                "neuron_train_minority_precision": neuron_train_metrics["minority_precision"],
                "neuron_train_minority_recall": neuron_train_metrics["minority_recall"],
                "neuron_train_minority_f1": neuron_train_metrics["minority_f1"],
                "features_nth_neuron": feature_n,
                "informative_selected_nth": None if recovery_n is None else recovery_n["informative_selected"],
                "noise_selected_nth": None if recovery_n is None else recovery_n["noise_selected"],
                "feature_precision_nth": None if recovery_n is None else recovery_n["precision"],
                "feature_recall_nth": None if recovery_n is None else recovery_n["recall"],
                "feature_weight_recall_nth": None
                if recovery_n is None
                else recovery_n["weighted_recall"],
                "noise_fraction_nth": None if recovery_n is None else recovery_n["noise_fraction"],
                "cumulative_informative_selected": None
                if cumulative_recovery is None
                else cumulative_recovery["informative_selected"],
                "cumulative_feature_precision": None
                if cumulative_recovery is None
                else cumulative_recovery["precision"],
                "cumulative_feature_recall": None
                if cumulative_recovery is None
                else cumulative_recovery["recall"],
                "cumulative_feature_weight_recall": None
                if cumulative_recovery is None
                else cumulative_recovery["weighted_recall"],
                "cumulative_noise_fraction": None
                if cumulative_recovery is None
                else cumulative_recovery["noise_fraction"],
                "loss": loss_n,
                "l1_norm": l1_n,
                "split_id": split_idx,
                "repeat_id": repeat_idx,
                "fold_id": fold_idx,
                "n_neurons_requested": cfg["n_neurons"],
                "n_neurons_built_in_split": built_n,
                "y_train_size": int(len(train_idx)),
                "y_test_size": int(len(test_idx)),
                "class_counts_train": class_counts_train,
                "class_counts_test": class_counts_test,
            }
        )
        if n == 1:
            pred_n1 = y_pred_test.tolist()
        elif n == 2:
            pred_n2 = y_pred_test.tolist()

    split_summary = {
        "split_id": split_idx,
        "repeat_id": repeat_idx,
        "fold_id": fold_idx,
        "n_neurons_requested": cfg["n_neurons"],
        "n_neurons_built_in_split": built_n,
        "fit_time_sec": round(fit_time_sec, 6),
        "C": clf.C,
        "target_features": target,
        "first_neuron_features": counts_full[0],
        "calibration_trials": [{"C": C, "features": count} for C, count in sorted(trials.items())],
        "minority_class": str(minority_label),
        "y_train_size": int(len(train_idx)),
        "y_test_size": int(len(test_idx)),
        "class_counts_train": class_counts_train,
        "class_counts_test": class_counts_test,
        "class_label_0": str(clf._label_encoder.classes_[0]),
        "class_label_1": str(clf._label_encoder.classes_[1]),
    }
    if cfg["base_model"] == "cpl":
        certificates = [neuron.model_.certificate_ for neuron in clf.neurons_]
        split_summary["cpl_max_absolute_gap"] = max(abs(cert["absolute_gap"]) for cert in certificates)
        split_summary["cpl_max_relative_gap"] = max(abs(cert["relative_gap"]) for cert in certificates)
        split_summary["cpl_certified_neurons"] = sum(neuron.model_.certified_ for neuron in clf.neurons_)
    if cfg["base_model"] == "logreg":
        split_summary["logreg_max_kkt_violation"] = max(neuron.kkt_violation_ for neuron in clf.neurons_)
    for _, row in sorted(raw_by_set_sample.items(), key=lambda item: (item[0][0], item[0][1])):
        raw_prediction_rows.append(row)
    return {
        "split_id": split_idx,
        "repeat_id": repeat_idx,
        "fold_id": fold_idx,
        "built_n": built_n,
        "per_n_rows": per_n_rows,
        "split_summary": split_summary,
        "raw_prediction_rows": raw_prediction_rows,
        "neuron_summary_rows": neuron_summary_rows,
        "selected_feature_rows": selected_feature_rows,
        "pred_n1": pred_n1,
        "pred_n2": pred_n2,
    }
