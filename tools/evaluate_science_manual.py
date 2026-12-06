#!/usr/bin/env python3
"""Evaluate observable AE runtime signals against independent manual labels.

This is a diagnostic readout, not WaveTrainer training. Labels come from the
separate `science_manual_v1` annotation wave, not from OpenAlex topics. The
report keeps `human_verified=false` and compares several controls:

* majority label;
* a fixed hashed lexical baseline built from the same query text;
* AE runtime features (intent, scalars, path, per-tick trace and their unions).

A grouped cross-validation is included because the fixed test split has only
eight records (five after removing cross-split near-duplicates). Thresholds are
chosen per feature group on the training fold only; an absolute floor is not
used because ridge scores are not calibrated across groups.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

SPLITS = ("train", "val", "test")
LEXICAL_WIDTH = 512
TRACE_NODES = 64
TRACE_TICKS = 3
TRACE_CONTEXT = 4
CONTEXT_COMMAND_FIELDS = ("requested_root", "spawn_parent", "spawn_strength",
                          "graph_shift", "confidence")


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _hash_index(value: str, width: int = LEXICAL_WIDTH) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "big") % width


def lexical_features(text: str) -> list[float]:
    """Fixed hashed unigram/bigram features; no fitting on the corpus."""
    tokens = re.findall(r"[^\W_]+", _normalized(text), flags=re.UNICODE)
    out = [0.0] * LEXICAL_WIDTH
    for token in tokens:
        out[_hash_index("u:" + token)] += 1.0
    for left, right in zip(tokens, tokens[1:]):
        out[_hash_index("b:" + left + "\x00" + right)] += 1.0
    norm = math.sqrt(sum(value * value for value in out))
    if norm > 0:
        out = [value / norm for value in out]
    return out


def trace_features(observed: dict[str, Any]) -> list[float]:
    """Fixed-width summary of per-tick node state, context and edge activity."""
    trace = observed.get("wave_trace") or {}
    ticks = trace.get("ticks") or []
    out: list[float] = []
    for index in range(TRACE_TICKS):
        tick = ticks[index] if index < len(ticks) else {}
        values = [float(value) for value in tick.get("node_values", [])][:TRACE_NODES]
        values += [0.0] * (TRACE_NODES - len(values))
        out.extend(values)
        context = [float(value) for value in tick.get("context", [])][:TRACE_CONTEXT]
        context += [0.0] * (TRACE_CONTEXT - len(context))
        edges = tick.get("edges") or []
        activities = [abs(float(edge.get("activity", 0.0))) for edge in edges]
        feedback = [abs(float(edge.get("activity", 0.0)))
                    for edge in edges if edge.get("feedback")]
        out.extend([
            float(tick.get("temperature", 0.0)),
            float(tick.get("active_nodes", 0)),
            float(tick.get("mean_abs_state", 0.0)),
            *context,
            float(sum(activities)),
            float(max(activities) if activities else 0.0),
            float(sum(activities) / len(activities) if activities else 0.0),
            float(sum(1 for value in activities if value > 0.0)),
            float(len(feedback)),
            float(sum(feedback)),
        ])
    command = trace.get("context_command") or {}
    out.extend(float(command.get(field, 0.0)) for field in CONTEXT_COMMAND_FIELDS)
    return out


def runtime_groups(row: dict[str, Any]) -> dict[str, list[float]]:
    observed = row["runtime_observed"]
    intent = [float(value) for value in observed["intent_vector"]]
    scalars = [
        float(observed["wave_temperature"]), float(observed["matched_morphemes"]),
        float(observed["centroid_id"]), float(observed["centroid_hops"]),
        float(observed["max_flow"]), float(observed["path_bottleneck"]),
        float(observed["latency_us"]), float(bool(observed["nl_consistent"])),
    ]
    path = [0.0] * 64
    for node in observed["optimal_path"]:
        if 0 <= int(node) < len(path):
            path[int(node)] += 1.0
    trace = trace_features(observed)
    return {
        "runtime_intent": intent,
        "runtime_scalars": scalars,
        "runtime_path": path,
        "runtime_trace": trace,
        "runtime_all": intent + scalars + path,
        "runtime_plus_trace": intent + scalars + path + trace,
    }


def _standardize(train: np.ndarray, all_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return (train - mean) / scale, (all_rows - mean) / scale


def _ridge(train_x: np.ndarray, train_y: np.ndarray, all_x: np.ndarray,
           ridge: float) -> np.ndarray:
    train_x, all_x = _standardize(train_x, all_x)
    design = np.concatenate([np.ones((len(train_x), 1)), train_x], axis=1)
    gram = design.T @ design + ridge * np.eye(design.shape[1])
    gram[0, 0] -= ridge
    weights = np.linalg.solve(gram, design.T @ train_y)
    all_design = np.concatenate([np.ones((len(all_x), 1)), all_x], axis=1)
    return all_design @ weights


def _threshold(scores: np.ndarray, truth: np.ndarray, floor: float = 0.0) -> float:
    """Scale-aware threshold: half the median training score of positives.

    An absolute floor cannot be shared across feature groups, because ridge
    scores have different scales (intent, lexical and trace features are not
    calibrated to each other). The previous `max(0.5, ...)` rule silently
    predicted nothing for low-variance groups.
    """
    positive = scores[truth > 0]
    if positive.size == 0:
        return max(0.0, floor)
    return max(max(0.0, floor), float(np.median(positive)) * 0.5)


def _metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    tp = float(np.logical_and(pred, truth).sum())
    fp = float(np.logical_and(pred, ~truth).sum())
    fn = float(np.logical_and(~pred, truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact = float(np.all(pred == truth, axis=1).mean()) if len(truth) else 0.0
    per_label = []
    for index in range(truth.shape[1]):
        p, t = pred[:, index], truth[:, index]
        ltp = float(np.logical_and(p, t).sum())
        lfp = float(np.logical_and(p, ~t).sum())
        lfn = float(np.logical_and(~p, t).sum())
        lp = ltp / (ltp + lfp) if ltp + lfp else 0.0
        lr = ltp / (ltp + lfn) if ltp + lfn else 0.0
        if t.any() or p.any():
            per_label.append(2 * lp * lr / (lp + lr) if lp + lr else 0.0)
    macro = float(np.mean(per_label)) if per_label else 0.0
    return {
        "micro_precision": precision, "micro_recall": recall,
        "micro_f1": f1, "macro_f1": macro, "exact_match": exact,
    }


def _per_label_metrics(pred: np.ndarray, truth: np.ndarray, labels: list[str]) -> dict[str, Any]:
    pred, truth = pred.astype(bool), truth.astype(bool)
    result = {}
    for index, label in enumerate(labels):
        p, t = pred[:, index], truth[:, index]
        tp = float(np.logical_and(p, t).sum())
        fp = float(np.logical_and(p, ~t).sum())
        fn = float(np.logical_and(~p, t).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {
            "support": int(t.sum()), "predicted": int(p.sum()),
            "precision": precision, "recall": recall, "f1": f1,
        }
    return result


def _majority_predictions(train_y: np.ndarray, count: int, labels: list[str],
                          prevalence_threshold: float = 0.5) -> np.ndarray:
    prevalence = train_y.mean(axis=0) if len(train_y) else np.zeros(len(labels))
    selected = prevalence >= prevalence_threshold
    if not selected.any():
        selected = np.zeros(len(labels), dtype=bool)
        selected[int(np.argmax(prevalence))] = True
    return np.broadcast_to(selected, (count, len(labels))).copy()


def _majority_top1(train_y: np.ndarray, count: int, labels: list[str]) -> np.ndarray:
    prevalence = train_y.mean(axis=0) if len(train_y) else np.zeros(len(labels))
    selected = np.zeros(len(labels), dtype=bool)
    selected[int(np.argmax(prevalence))] = True
    return np.broadcast_to(selected, (count, len(labels))).copy()


def _load(annotation_path: Path, observations_path: Path):
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    manifest = json.loads(observations_path.read_text(encoding="utf-8"))
    labels = annotations.get("label_schema")
    rows = annotations.get("samples")
    observed = manifest.get("samples")
    if not isinstance(labels, list) or not labels:
        raise ValueError("annotation file has no label_schema")
    if not isinstance(rows, list) or not rows:
        raise ValueError("annotation file has no samples")
    if not isinstance(observed, list) or not observed:
        raise ValueError("observation manifest has no samples")
    observed_by_id = {row["id"]: row for row in observed if isinstance(row, dict) and "id" in row}
    joined = []
    for row in rows:
        ident = row.get("id")
        if ident not in observed_by_id:
            raise ValueError(f"annotation id {ident!r} has no observation")
        observed_row = observed_by_id[ident]
        if observed_row.get("split") != row.get("split"):
            raise ValueError(f"split mismatch for {ident!r}")
        flags = set(row.get("flags") or [])
        labels_row = row.get("labels")
        if not isinstance(labels_row, list) or not labels_row:
            raise ValueError(f"{ident!r} has no labels")
        joined.append((row, observed_row, flags))
    return annotations, labels, joined


def _diagnostics(joined) -> dict[str, Any]:
    """Describe which runtime observables actually vary across queries."""
    observed = [row[1]["runtime_observed"] for row in joined]
    names = ["wave_temperature", "matched_morphemes", "centroid_id", "centroid_hops",
             "max_flow", "path_bottleneck", "latency_us"]
    scalars = {}
    for name in names:
        values = np.asarray([float(row[name]) for row in observed], dtype=np.float64)
        scalars[name] = {
            "mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "max": float(values.max()),
            "unique_values": int(len(np.unique(values))),
        }
    intents = np.asarray([[float(value) for value in row["intent_vector"]] for row in observed],
                         dtype=np.float64)
    centered = intents - intents.mean(axis=0)
    paths = [tuple(int(node) for node in row["optimal_path"]) for row in observed]
    path_counts: dict[str, int] = {}
    for path in paths:
        key = ",".join(str(node) for node in path)
        path_counts[key] = path_counts.get(key, 0) + 1
    node_presence = np.zeros(64, dtype=int)
    for path in paths:
        for node in set(path):
            if 0 <= node < 64:
                node_presence[node] += 1
    return {
        "records": len(observed),
        "intent": {
            "dimensions": int(intents.shape[1]),
            "matrix_rank": int(np.linalg.matrix_rank(centered)),
            "unique_rows": int(len({tuple(np.round(row, 8)) for row in intents})),
            "per_dimension_std": [float(value) for value in intents.std(axis=0)],
            "singular_values": [float(value) for value in
                                np.linalg.svd(centered, compute_uv=False)],
        },
        "scalars": scalars,
        "nl_consistent_rate": float(np.mean([bool(row["nl_consistent"]) for row in observed])),
        "optimal_path": {
            "unique_paths": len(path_counts),
            "paths": path_counts,
            "nodes_present_in_all_paths": [int(node) for node, count in enumerate(node_presence)
                                           if count == len(observed)],
            "distinct_nodes": int(np.count_nonzero(node_presence)),
        },
        "wave_trace": _trace_diagnostics(observed),
    }


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "unique_values": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()), "std": float(array.std()),
        "min": float(array.min()), "max": float(array.max()),
        "unique_values": int(len(np.unique(array))),
    }


def _trace_diagnostics(observed: list[dict[str, Any]]) -> dict[str, Any]:
    """Check whether the newly exposed trace actually varies across queries."""
    traces = [row["wave_trace"] for row in observed
              if isinstance(row.get("wave_trace"), dict)
              and row["wave_trace"].get("enabled")]
    result: dict[str, Any] = {
        "records": len(observed), "records_with_trace": len(traces),
    }
    if not traces:
        return result

    result["node_count"] = int(max(int(trace.get("node_count", 0)) for trace in traces))
    result["vector_dimension"] = int(max(int(trace.get("vector_dimension", 0))
                                         for trace in traces))
    ticks = []
    for index in range(TRACE_TICKS):
        temperatures, active, mean_abs, nonzero = [], [], [], []
        edge_sums, unique_activities, context_norms = [], [], []
        node_matrix = []
        for trace in traces:
            items = trace.get("ticks") or []
            tick = items[index] if index < len(items) else {}
            values = np.asarray([float(value) for value in tick.get("node_values", [])],
                                dtype=np.float64)
            node_matrix.append(np.pad(values, (0, max(0, TRACE_NODES - len(values))))[:TRACE_NODES])
            context = np.asarray([float(value) for value in tick.get("context", [])],
                                 dtype=np.float64)
            edges = [abs(float(edge.get("activity", 0.0)))
                     for edge in (tick.get("edges") or [])]
            temperatures.append(float(tick.get("temperature", 0.0)))
            active.append(float(tick.get("active_nodes", 0)))
            mean_abs.append(float(tick.get("mean_abs_state", 0.0)))
            nonzero.append(float(np.count_nonzero(values)))
            edge_sums.append(float(sum(edges)))
            unique_activities.append(float(len(np.unique(edges))))
            context_norms.append(float(np.linalg.norm(context)))
        matrix = np.asarray(node_matrix, dtype=np.float64)
        ticks.append({
            "tick": index,
            "temperature": _summary(temperatures),
            "active_nodes": _summary(active),
            "mean_abs_state": _summary(mean_abs),
            "nonzero_nodes": _summary(nonzero),
            "edge_activity_sum": _summary(edge_sums),
            "unique_edge_activities": _summary(unique_activities),
            "context_l2": _summary(context_norms),
            "unique_node_vectors": int(len({tuple(np.round(row, 8)) for row in matrix})),
            "node_matrix_rank": int(np.linalg.matrix_rank(matrix - matrix.mean(axis=0))),
        })
    result["ticks"] = ticks

    commands = []
    for trace in traces:
        command = trace.get("context_command") or {}
        commands.append(tuple(float(command.get(field, 0.0))
                              for field in CONTEXT_COMMAND_FIELDS))
    result["context_command"] = {
        "unique_rows": int(len(set(commands))),
        "fields": {field: _summary([row[index] for row in commands])
                   for index, field in enumerate(CONTEXT_COMMAND_FIELDS)},
    }
    return result


def _matrix(joined, labels: list[str], feature: str) -> tuple[np.ndarray, np.ndarray]:
    index = {label: i for i, label in enumerate(labels)}
    x, y = [], []
    for annotation, observed, _flags in joined:
        if feature == "lexical":
            x.append(lexical_features(observed["query"]))
        else:
            x.append(runtime_groups(observed)[feature])
        row = np.zeros(len(labels))
        for label in annotation["labels"]:
            row[index[label]] = 1.0
        y.append(row)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def evaluate(annotation_path: str | Path, observations_path: str | Path, *,
             ridge: float = 1.0, threshold: float = 0.0,
             folds: int = 5) -> dict[str, Any]:
    annotation_path, observations_path = Path(annotation_path), Path(observations_path)
    annotations, labels, all_joined = _load(annotation_path, observations_path)
    if folds < 2:
        raise ValueError("folds must be at least 2")

    excluded = {annotation["id"] for annotation, _observed, flags in all_joined
                if "retraction_notice" in flags}
    joined = [row for row in all_joined if row[0]["id"] not in excluded]
    # The fixed split contains cross-split near-duplicates; keep the full split
    # for comparability and add a clean subset that drops them.
    clean_joined = [row for row in joined
                    if not ("cross_split_near_duplicate" in row[2] and row[0]["split"] == "test")]

    feature_groups = ["runtime_intent", "runtime_scalars", "runtime_path", "runtime_trace",
                      "runtime_all", "runtime_plus_trace", "lexical", "runtime_plus_lexical",
                      "trace_plus_lexical"]

    def matrix_for(rows, feature):
        if feature in {"runtime_plus_lexical", "trace_plus_lexical"}:
            runtime_feature = ("runtime_all" if feature == "runtime_plus_lexical"
                               else "runtime_plus_trace")
            runtime_x, y = _matrix(rows, labels, runtime_feature)
            lexical_x, _ = _matrix(rows, labels, "lexical")
            return np.concatenate([runtime_x, lexical_x], axis=1), y
        return _matrix(rows, labels, feature)

    def fixed_split(rows):
        index = {split: [i for i, (annotation, _observed, _flags) in enumerate(rows)
                         if annotation.get("split") == split] for split in SPLITS}
        train = np.asarray(index["train"], dtype=int)
        result: dict[str, Any] = {
            "counts": {split: len(index[split]) for split in SPLITS},
            "features": {},
        }
        if not len(train):
            raise ValueError("no train rows after exclusions")
        for feature in feature_groups:
            x, y = matrix_for(rows, feature)
            scores = _ridge(x[train], y[train], x, ridge)
            selected = _threshold(scores[train], y[train], threshold)
            pred = scores >= selected
            result["features"][feature] = {
                "dimensions": int(x.shape[1]),
                "threshold": selected,
                "splits": {split: _metrics(pred[index[split]], y[index[split]])
                           for split in SPLITS},
                "per_label": {split: _per_label_metrics(pred[index[split]], y[index[split]], labels)
                              for split in SPLITS},
            }
        train_y = y[train]
        majority = _majority_predictions(train_y, len(rows), labels)
        result["baseline_majority"] = {
            split: _metrics(majority[index[split]], y[index[split]]) for split in SPLITS
        }
        top1 = _majority_top1(train_y, len(rows), labels)
        result["baseline_top1"] = {
            split: _metrics(top1[index[split]], y[index[split]]) for split in SPLITS
        }
        return result

    def fold_masks_for(rows):
        groups: dict[str, list[int]] = {}
        for index, (annotation, _observed, _flags) in enumerate(rows):
            group = annotation.get("near_duplicate_group") or annotation["id"]
            groups.setdefault(group, []).append(index)
        ordered = sorted(groups, key=lambda value: hashlib.sha256(value.encode()).digest())
        fold_of_group = {group: index % folds for index, group in enumerate(ordered)}
        return [np.asarray([fold_of_group[annotation.get("near_duplicate_group") or annotation["id"]] == fold
                            for annotation, _observed, _flags in rows], dtype=bool)
                for fold in range(folds)]

    def grouped_predictions(x, y, fold_masks):
        pred = np.zeros_like(y, dtype=bool)
        fold_metrics = []
        for test_mask in fold_masks:
            train_mask = ~test_mask
            if not train_mask.any() or not test_mask.any():
                continue
            scores = _ridge(x[train_mask], y[train_mask], x, ridge)
            selected = _threshold(scores[train_mask], y[train_mask], threshold)
            pred[test_mask] = scores[test_mask] >= selected
            fold_metrics.append(_metrics(pred[test_mask], y[test_mask]))
        return pred, fold_metrics

    def grouped_cv(rows, feature):
        x, y = matrix_for(rows, feature)
        pred, fold_metrics = grouped_predictions(x, y, fold_masks_for(rows))
        return {
            "micro_f1_pooled": _metrics(pred, y)["micro_f1"],
            "micro_f1_mean": float(np.mean([row["micro_f1"] for row in fold_metrics])),
            "micro_f1_std": float(np.std([row["micro_f1"] for row in fold_metrics])),
            "macro_f1_pooled": _metrics(pred, y)["macro_f1"],
            "exact_match_pooled": _metrics(pred, y)["exact_match"],
            "folds": folds,
            "per_label": _per_label_metrics(pred, y, labels),
        }

    def permutation_control(rows, feature, repeats=10, seed=0):
        """Shuffle feature rows across queries; semantic signal should collapse."""
        x, y = matrix_for(rows, feature)
        fold_masks = fold_masks_for(rows)
        real = grouped_cv(rows, feature)["micro_f1_pooled"]
        rng = np.random.default_rng(seed)
        values = []
        for _ in range(repeats):
            shuffled = x[rng.permutation(len(x))]
            pred, _fold_metrics = grouped_predictions(shuffled, y, fold_masks)
            values.append(_metrics(pred, y)["micro_f1"])
        return {
            "real_micro_f1": real,
            "permuted_mean": float(np.mean(values)),
            "permuted_std": float(np.std(values)),
            "permuted_min": float(np.min(values)),
            "permuted_max": float(np.max(values)),
            "repeats": repeats,
            "seed": seed,
        }

    def cv_majority(rows, top1_only=False):
        groups: dict[str, list[int]] = {}
        for index, (annotation, _observed, _flags) in enumerate(rows):
            group = annotation.get("near_duplicate_group") or annotation["id"]
            groups.setdefault(group, []).append(index)
        ordered = sorted(groups, key=lambda value: hashlib.sha256(value.encode()).digest())
        fold_of_group = {group: index % folds for index, group in enumerate(ordered)}
        _x, y = _matrix(rows, labels, "runtime_all")
        pred = np.zeros_like(y, dtype=bool)
        fold_metrics = []
        for fold in range(folds):
            test_mask = np.asarray([fold_of_group[annotation.get("near_duplicate_group") or annotation["id"]] == fold
                                    for annotation, _observed, _flags in rows], dtype=bool)
            train_mask = ~test_mask
            if not train_mask.any() or not test_mask.any():
                continue
            if top1_only:
                pred[test_mask] = _majority_top1(y[train_mask], int(test_mask.sum()), labels)
            else:
                pred[test_mask] = _majority_predictions(y[train_mask], int(test_mask.sum()), labels)
            fold_metrics.append(_metrics(pred[test_mask], y[test_mask]))
        return {
            "micro_f1_pooled": _metrics(pred, y)["micro_f1"],
            "micro_f1_mean": float(np.mean([row["micro_f1"] for row in fold_metrics])),
            "micro_f1_std": float(np.std([row["micro_f1"] for row in fold_metrics])),
            "macro_f1_pooled": _metrics(pred, y)["macro_f1"],
            "exact_match_pooled": _metrics(pred, y)["exact_match"],
            "folds": folds,
        }

    report = {
        "format": "ae-science-manual-readout-v1",
        "label_source": annotations.get("name"),
        "annotator": annotations.get("annotator"),
        "human_verified": annotations.get("human_verified"),
        "review_status": annotations.get("review_status"),
        "source_sha256": annotations.get("source_sha256"),
        "label_count": len(labels),
        "labels": labels,
        "ridge": ridge,
        "threshold_rule": ("max(floor, 0.5 * median training score of positive labels); "
                           "default floor is 0 because scores are not calibrated across groups"),
        "baseline_majority_rule": ("labels with train prevalence >= 0.5, fallback to the single "
                                   "most frequent label"),
        "excluded_retraction_ids": sorted(excluded),
        "observability_diagnostics": _diagnostics(joined),
        "fixed_split": fixed_split(joined),
        "fixed_split_clean_test": fixed_split(clean_joined),
        "fixed_split_note": ("train metrics are in-sample; val/test are held out. "
                             "clean_test drops cross-split near-duplicates from test only."),
        "grouped_cv": {
            "counts": {"samples": len(joined), "labels": len(labels)},
            "baseline_majority": cv_majority(joined),
            "baseline_top1": cv_majority(joined, top1_only=True),
            "features": {feature: grouped_cv(joined, feature) for feature in feature_groups},
        },
        "permutation_controls": {
            "note": ("Feature rows are shuffled across queries before the same grouped CV. "
                     "A real semantic signal should beat its own permutation distribution."),
            "features": {
                feature: permutation_control(joined, feature)
                for feature in ("runtime_intent", "runtime_trace", "runtime_all",
                                "runtime_plus_trace", "lexical")
            },
        },
        "note": ("Independent annotation wave, but assistant-produced and not human-verified. "
                 "Results remain a diagnostic readout, not proof of factual or causal quality."),
    }
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="optional score floor; 0 keeps the threshold scale-aware")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = evaluate(args.annotations, args.observations, ridge=args.ridge,
                          threshold=args.threshold, folds=args.folds)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
