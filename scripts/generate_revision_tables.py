#!/usr/bin/env python3
"""Generate manuscript-ready LaTeX table fragments from the revised results."""
import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/tables"
DATASETS = [("colon_cancer", "Colon cancer"), ("synthetic_signal", "Synthetic")]
MODELS = [("cpl", "CPL"), ("svm", "SVM"), ("logreg", "LR")]
METRICS = ("accuracy", "balanced_accuracy", "sensitivity", "specificity")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_table(name, columns, headers, rows):
    lines = [r"\begin{tabular}{" + columns + "}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def avg(rows, metric):
    return mean(float(row[metric]) for row in rows)


def fmt(value):
    return f"{value:.4f}"


def source_summary(bundle, folds, groups):
    """Partition additions through depth three by block membership at depth one."""
    block = {j: k for k, group in enumerate(groups) for j in group}
    if len(block) != sum(map(len, groups)):
        raise ValueError("Synthetic blocks must be disjoint")
    supports = {split: (set(), set()) for split in folds}
    for row in read_csv(bundle / "selected_features.csv"):
        split, n, j = (int(row[key]) for key in ("split_id", "n_neuron", "feature_index"))
        if n > 3:
            continue
        first, added = supports[split]
        if n not in folds[split] or j in first or j in added:
            raise ValueError(f"Inconsistent support in {bundle}, split {split}")
        (first if n == 1 else added).add(j)

    totals = []
    for split, fold in folds.items():
        first, added = supports[split]
        end = min(3, max(fold))
        for n, selected in ((1, first), (end, first | added)):
            expected = sum(float(fold[k]["features_nth_neuron"]) for k in range(1, n + 1))
            if (len(selected) != expected or
                    len(selected & block.keys()) != float(fold[n]["cumulative_informative_selected"])):
                raise ValueError(f"Feature count mismatch in {bundle}, split {split}, depth {n}")
        represented = {block[j] for j in first if j in block}
        extra = [block[j] for j in added if j in block]
        new_blocks = set(extra) - represented
        same = sum(k in represented for k in extra)
        change = float(fold[end]["vote_balanced_accuracy"]) - float(fold[1]["vote_balanced_accuracy"])
        totals.append((len(represented), len(represented) + len(new_blocks),
                       same, len(extra) - same, len(added) - len(extra),
                       bool(new_blocks), change if not new_blocks else 0, change))
    before, after, same, new, noise, gained, unchanged_delta, delta = map(mean, zip(*totals))
    return [*(f"{v:.2f}" for v in (before, after, same, new, noise)),
            f"{100*gained:.0f}", f"{100*unchanged_delta:+.1f}", f"{100*delta:+.1f}"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((ROOT / "data/synthetic_signal.metadata.json").read_text())
    calibration, recovery, sources = [], [], []
    for dataset, dataset_label in DATASETS:
        predictive, class_metrics = [], []
        for model, label in MODELS:
            for target in (5, 25):
                bundle = ROOT / "results/revision" / dataset / model / f"target{target}"
                summaries = json.loads((bundle / "split_summaries.json").read_text())
                widths = [r["first_neuron_features"] for r in summaries]
                cs = [r["C"] for r in summaries]
                calibration.append([dataset_label, label, target,
                                    f"{mean(widths):.2f}", f"{min(widths)}--{max(widths)}",
                                    sum(w == target for w in widths),
                                    f"{median(cs):.3g}", f"{min(cs):.3g}--{max(cs):.3g}"])
                folds = {}
                for row in read_csv(bundle / "metrics/per_split_metrics.csv"):
                    folds.setdefault(int(row["split_id"]), {})[int(row["n_neurons"])] = row
                assert len(folds) == 100
                first = [fold[1] for fold in folds.values()]
                three = [fold[min(3, max(fold))] for fold in folds.values()]
                full = [fold[max(fold)] for fold in folds.values()]
                predictive.append([label, target, *[
                    fmt(avg(rows, "vote_accuracy")) for rows in (first, three, full)
                ], *[fmt(avg(rows, "vote_balanced_accuracy")) for rows in (first, three, full)],
                    sum(max(fold) >= 3 for fold in folds.values())])
                class_metrics.append([label, target, *[
                    fmt(avg(rows, "vote_" + metric))
                    for metric in ("sensitivity", "specificity")
                    for rows in (first, three)
                ]])
                if dataset == "synthetic_signal":
                    sources.append([label, target, *source_summary(
                        bundle, folds, metadata["informative_feature_groups"])])
                    five = [fold[min(5, max(fold))] for fold in folds.values()]
                    recovery.append([label, target, *[
                        fmt(avg(rows, metric))
                        for metric in ("cumulative_feature_recall", "cumulative_feature_precision")
                        for rows in (first, three, five)
                    ]])
        if dataset == "synthetic_signal":
            # Each synthetic test fold is balanced, so the two metrics coincide.
            assert all(row[2:5] == row[5:8] for row in predictive)
            write_table(f"{dataset}_prediction.tex", "lrrrrr",
                        ["Model", "Target", "BA 1", "BA 3", "BA full", "Cov. 3"],
                        [row[:2] + row[5:] for row in predictive])
        else:
            write_table(f"{dataset}_prediction.tex", "lrrrrrrrr",
                        ["Model", "Target", "Acc. 1", "Acc. 3", "Acc. full",
                         "BA 1", "BA 3", "BA full", "Cov. 3"], predictive)
        if dataset == "colon_cancer":
            write_table("colon_class_metrics.tex", "lrrrrr",
                        ["Model", "Target", "Sens. 1", "Sens. 3", "Spec. 1", "Spec. 3"],
                        class_metrics)
    write_table("calibration.tex", "llrrrrrr",
                ["Dataset", "Model", "Target", "Mean", "Range", "Exact", "Median $C$", "Range $C$"],
                calibration)
    write_table("synthetic_recovery.tex", "lrrrrrrr",
                ["Model", "Target", "Rec. 1", "Rec. 3", "Rec. 5", "Prec. 1", "Prec. 3", "Prec. 5"],
                recovery)
    write_table("synthetic_sources.tex", "lrrrrrrrrr",
                ["Model", "Target", "$B_1$", "$B_3$", "Same", "New", "Noise",
                 r"Gain (\%)", r"$\Delta_0$", r"$\Delta$"], sources)
    baseline_names = {"lr_l1_target5": "LR L1 (5)", "lr_l1_target25": "LR L1 (25)",
                      "random_forest": "Random forest"}
    baselines = []
    dataset_names = dict(DATASETS)
    for row in read_csv(ROOT / "results/revision_baselines/results.csv"):
        baselines.append([dataset_names[row["dataset"]], baseline_names[row["model"]],
                          *[fmt(float(row[key])) for key in METRICS]])
    write_table("baselines.tex", "llrrrr", ["Dataset", "Method", "Accuracy", "BA", "Sensitivity", "Specificity"],
                baselines)


if __name__ == "__main__":
    main()
