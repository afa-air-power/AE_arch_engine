#!/usr/bin/env python3
"""Deterministic, leakage-free synthetic experiment for the native WaveTrainer.

This is explicitly a synthetic regression experiment: it does not train the
AEEnginePipeline or claim to represent production data.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


SPLIT_NAMES = ("train", "val", "test")


def _dataset(seed: int, count: int = 60) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    """Create samples, then split IDs; no split-dependent preprocessing is used."""
    rng = random.Random(seed)
    indices = list(range(count))
    rng.shuffle(indices)
    n_train = int(count * 0.6)
    n_val = int(count * 0.2)
    split_ids = {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }

    # The targets are generated from fixed coefficients, solely to make the
    # synthetic task exactly representable by WaveTrainer's polynomial model.
    samples = []
    for sample_id in range(count):
        x0 = -0.9 + 1.8 * (sample_id % 15) / 14.0
        x1 = 0.8 * (((sample_id * 7) % 17) / 16.0) - 0.4
        samples.append(
            {
                "id": sample_id,
                "inputs": [[x0, x1]],
                "target": [0.15 + 0.65 * math.tanh(x0),
                           -0.25 + 0.40 * math.tanh(x1)],
            }
        )
    return samples, split_ids


def _metric(model: Any, samples: list[dict[str, Any]], ids: list[int]) -> dict[str, float]:
    if not ids:
        raise ValueError("a split must contain at least one sample")
    squared = []
    losses = []
    for sample_id in ids:
        sample = samples[sample_id]
        loss = float(model.loss(sample["inputs"], sample["target"]))
        squared.append(2.0 * loss / len(sample["target"]))
        # The binding exposes loss, but not forward states; use the loss for
        # MSE and report RMSE, avoiding assumptions about unbound C++ members.
        losses.append(loss)
    mse = sum(squared) / len(squared)
    return {"mse": mse, "rmse": mse ** 0.5, "mean_loss": sum(losses) / len(losses)}


def _parameters(model: Any) -> dict[str, Any]:
    # These are the properties and methods actually exported by pybind_module.cpp.
    return {
        "edges": [
            {"source": int(edge.source), "destination": int(edge.destination), "weight": float(edge.weight)}
            for edge in model.edges
        ],
        "coefficients": [[float(value) for value in row] for row in model.coefficients],
        "activation_kinds": [str(kind).split('.')[-1] for kind in model.activation_kinds],
        "temperature_gain": float(model.temperature_gain),
        "temperature_limit": float(model.temperature_limit),
        "damping": float(model.damping),
    }


def run_experiment(*, seed: int = 2025, epochs: int = 180, checkpoint: str | Path = "wave_native_checkpoint.json") -> dict[str, Any]:
    import ae_mind_pybind as ae

    if epochs < 1:
        raise ValueError("epochs must be positive")
    samples, split_ids = _dataset(seed)
    model = ae.WaveTrainer(2)
    # Deliberately use only bound attributes. The topology is fixed and has no
    # edges, so this isolates the native polynomial coefficients.
    before = {name: _metric(model, samples, split_ids[name]) for name in SPLIT_NAMES}

    for _ in range(epochs):
        for sample_id in split_ids["train"]:
            sample = samples[sample_id]
            model.train_step(sample["inputs"], sample["target"], 0.04, 0.5)

    after = {name: _metric(model, samples, split_ids[name]) for name in SPLIT_NAMES}
    result = {
        "experiment": "synthetic_native_wave_regression",
        "synthetic": True,
        "description": "Synthetic targets generated from fixed tanh-polynomial coefficients; not production data.",
        "input_config": {
            "seed": seed,
            "sample_count": len(samples),
            "nodes": 2,
            "sequence_length": 1,
            "split_fractions": {"train": 0.6, "val": 0.2, "test": 0.2},
            "split_method": "seeded_shuffle_then_slice",
            "learning_rate": 0.04,
            "max_gradient_norm": 0.5,
            "epochs": epochs,
            "target_rule": "node0=0.15+0.65*tanh(x0); node1=-0.25+0.40*tanh(x1)",
            "leakage_controls": [
                "split IDs are created before training",
                "only train IDs are passed to train_step",
                "validation and test are evaluated after training without updates",
                "no normalization or fitted statistic is computed across splits",
            ],
        },
        "split_ids": split_ids,
        "metrics": {"baseline": before, "after": after},
        "checkpoint": {"weights": _parameters(model), "format": "native_pybind_WaveTrainer_parameters"},
    }
    checkpoint_path = Path(checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--checkpoint", type=Path, default=Path("wave_native_checkpoint.json"))
    args = parser.parse_args()
    result = run_experiment(seed=args.seed, epochs=args.epochs, checkpoint=args.checkpoint)
    for split in SPLIT_NAMES:
        print(f"{split}: baseline_mse={result['metrics']['baseline'][split]['mse']:.8f} "
              f"after_mse={result['metrics']['after'][split]['mse']:.8f}")
    print(f"checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
