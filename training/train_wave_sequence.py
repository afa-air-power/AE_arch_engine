#!/usr/bin/env python3
"""Synthetic multi-tick regression with the scalar native WaveTrainer.

The teacher and student share a fixed directed topology, but not weights or
coefficients. This is a controlled experiment, not a production benchmark.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SPLITS = ("train", "val", "test")
NODES = 3
TICKS = 4
TOPOLOGY = ((0, 1), (1, 2), (2, 0), (0, 2))


def _model(ae, *, teacher=False):
    model = ae.WaveTrainer(NODES)
    weights = (0.55, -0.4, 0.3, 0.25) if teacher else (0.15, -0.1, 0.1, 0.08)
    model.edges = [ae.WaveTrainingEdge(source, destination, weight)
                   for (source, destination), weight in zip(TOPOLOGY, weights)]
    model.activation_kinds = [ae.WaveActivationKind.TANH_POLYNOMIAL,
                              ae.WaveActivationKind.IDENTITY,
                              ae.WaveActivationKind.SOFT_SIGN]
    if teacher:
        model.coefficients = [[0.08, 0.8, 0.12, 0, 0, 0],
                              [-0.06, 0.7, -0.08, 0, 0, 0],
                              [0.04, 1.15, 0.1, 0, 0, 0]]
    return model


def _dataset(ae, seed, count=90):
    rng = random.Random(seed)
    teacher = _model(ae, teacher=True)
    samples = []
    for _ in range(count):
        inputs = [[rng.uniform(-0.65, 0.65) for _ in range(NODES)] for _ in range(TICKS)]
        samples.append({"inputs": inputs, "target": list(teacher.predict(inputs))})
    ids = list(range(count))
    rng.shuffle(ids)
    train_end, val_end = count * 6 // 10, count * 8 // 10
    return samples, {"train": ids[:train_end], "val": ids[train_end:val_end], "test": ids[val_end:]}


def _metric(model, samples, ids):
    mse = sum(2 * model.loss(samples[i]["inputs"], samples[i]["target"]) / NODES for i in ids) / len(ids)
    return {"mse": mse, "rmse": mse ** 0.5}


def _parameters(model):
    return {"nodes": NODES, "vector_dimension": 1,
            "edges": [{"source": e.source, "destination": e.destination, "weight": e.weight} for e in model.edges],
            "coefficients": [list(row) for row in model.coefficients],
            "activation_types": [str(kind).split('.')[-1] for kind in model.activation_kinds],
            "temperature_gain": model.temperature_gain, "temperature_limit": model.temperature_limit,
            "damping": model.damping}


def run_experiment(*, seed=2025, epochs=120, checkpoint="wave_sequence_checkpoint.json"):
    import ae_mind_pybind as ae

    if epochs < 1:
        raise ValueError("epochs must be positive")
    samples, split_ids = _dataset(ae, seed)
    model = _model(ae)
    baseline = {name: _metric(model, samples, split_ids[name]) for name in SPLITS}
    for _ in range(epochs):
        for i in split_ids["train"]:
            sample = samples[i]
            model.train_step(sample["inputs"], sample["target"], 0.04, 0.5)
    trained = {name: _metric(model, samples, split_ids[name]) for name in SPLITS}
    result = {"experiment": "synthetic_wave_sequence", "synthetic": True,
              "config": {"seed": seed, "epochs": epochs, "sample_count": len(samples),
                         "sequence_length": TICKS, "learning_rate": 0.04, "max_gradient_norm": 0.5,
                         "split_method": "seeded_shuffle_then_slice", "teacher": _parameters(_model(ae, teacher=True))},
              "split_ids": split_ids, "metrics": {"baseline": baseline, "trained": trained},
              "checkpoint": _parameters(model)}
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--checkpoint", type=Path, default=Path("wave_sequence_checkpoint.json"))
    args = parser.parse_args()
    result = run_experiment(seed=args.seed, epochs=args.epochs, checkpoint=args.checkpoint)
    for split in SPLITS:
        print(f"{split}: baseline_mse={result['metrics']['baseline'][split]['mse']:.8f} "
              f"trained_mse={result['metrics']['trained'][split]['mse']:.8f}")
    print(f"checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
