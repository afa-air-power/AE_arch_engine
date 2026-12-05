#!/usr/bin/env python3
"""Evaluate observable AE runtime signals against weak science topics.

This is a diagnostic multi-label readout, not factual QA and not WaveTrainer
training. Labels remain weak metadata topics; reports preserve that limitation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _features(row: dict[str, Any]) -> list[float]:
    observed = row["runtime_observed"]
    vector = list(observed["intent_vector"])
    scalars = [
        observed["wave_temperature"], observed["matched_morphemes"],
        observed["centroid_id"], observed["centroid_hops"],
        observed["max_flow"], observed["path_bottleneck"], observed["latency_us"],
        float(observed["nl_consistent"]),
    ]
    path = [0.0] * 64
    for node in observed["optimal_path"]:
        if 0 <= node < len(path):
            path[node] += 1.0
    return vector + scalars + path


def _metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    tp = float(np.logical_and(pred, truth).sum())
    fp = float(np.logical_and(pred, ~truth).sum())
    fn = float(np.logical_and(~pred, truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact = float(np.all(pred == truth, axis=1).mean()) if len(truth) else 0.0
    return {"micro_precision": precision, "micro_recall": recall, "micro_f1": f1, "exact_match": exact}


def evaluate(path: str | Path, *, ridge: float = 1.0, threshold: float = 0.5) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("manifest must contain samples")
    topics = sorted({topic for row in rows for topic in row.get("weak_topics", [])})
    if not topics:
        raise ValueError("manifest has no weak topics")
    topic_index = {topic: i for i, topic in enumerate(topics)}
    x = np.asarray([_features(row) for row in rows], dtype=np.float64)
    y = np.zeros((len(rows), len(topics)), dtype=np.float64)
    for i, row in enumerate(rows):
        for topic in row.get("weak_topics", []):
            y[i, topic_index[topic]] = 1.0
    splits = np.asarray([row.get("split", "train") for row in rows], dtype=object)
    # A deterministic group split is required; the collector emits split_group.
    train, val, test = (splits == name for name in ("train", "val", "test"))
    if not train.any() or not val.any() or not test.any():
        raise ValueError("manifest requires non-empty train/val/test splits")
    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    scale[scale < 1e-12] = 1.0
    xn = (x - mean) / scale
    ones = np.ones((len(xn), 1))
    design = np.concatenate([ones, xn], axis=1)
    gram = design[train].T @ design[train] + ridge * np.eye(design.shape[1])
    gram[0, 0] -= ridge
    weights = np.linalg.solve(gram, design[train].T @ y[train])
    scores = design @ weights
    # Threshold selected on train only; no held-out tuning.
    train_threshold = float(np.median(scores[train][y[train] > 0])) if np.any(y[train] > 0) else threshold
    selected_threshold = max(threshold, train_threshold * 0.5)
    pred = scores >= selected_threshold
    majority_prob = y[train].mean(axis=0)
    majority = np.broadcast_to(majority_prob >= selected_threshold, y.shape)
    report = {
        "format": "ae-science-runtime-readout-v1",
        "label_kind": "weak_metadata_topics",
        "human_verified": False,
        "feature_names": [f"intent_{i}" for i in range(16)] + [
            "wave_temperature", "matched_morphemes", "centroid_id", "centroid_hops",
            "max_flow", "path_bottleneck", "latency_us", "nl_consistent",
        ] + [f"path_node_{i}" for i in range(64)],
        "split_counts": {name: int(mask.sum()) for name, mask in (("train", train), ("val", val), ("test", test))},
        "topic_count": len(topics), "topics": topics, "ridge": ridge,
        "threshold": selected_threshold,
        "baseline_majority": {name: _metrics(majority[mask], y[mask].astype(bool)) for name, mask in (("train", train), ("val", val), ("test", test))},
        "runtime_readout": {name: _metrics(pred[mask], y[mask].astype(bool)) for name, mask in (("train", train), ("val", val), ("test", test))},
        "observability": payload.get("wave_trace", {}),
        "note": "Weak-label diagnostic only; no claim of factual QA or causal wave improvement.",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ridge", type=float, default=1.0)
    args = parser.parse_args()
    report = evaluate(args.manifest, ridge=args.ridge)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
