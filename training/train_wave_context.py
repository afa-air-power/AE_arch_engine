#!/usr/bin/env python3
"""Deterministic synthetic vector WaveTrainer experiment with delayed context.

A teacher produces final states from multi-tick inputs; only the training split
is used for SGD. The ablation evaluates the same trained weights with the
context channel disabled; a separate model is also trained without context.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SPLITS = ("train", "val", "test")
NODES = 3
DIMENSION = 2
TICKS = 4
TOPOLOGY = ((0, 1), (1, 0), (1, 2))


def _model(ae, *, teacher=False):
    model = ae.WaveTrainer(NODES, DIMENSION)
    model.roles = [ae.WaveNodeRole.CONTEXT_CONTROLLER, ae.WaveNodeRole.STANDARD,
                   ae.WaveNodeRole.CONTEXT_READER]
    model.activation_kinds = [ae.WaveActivationKind.TANH_POLYNOMIAL,
                              ae.WaveActivationKind.IDENTITY,
                              ae.WaveActivationKind.TANH_POLYNOMIAL]
    weights = (0.2, -0.15, 0.0) if teacher else (0.1, -0.05, 0.0)
    model.edges = [ae.WaveTrainingEdge(a, b, w) for (a, b), w in zip(TOPOLOGY, weights)]
    model.context_gain = 1.0
    model.context_gains = [1.0, 1.0, 1.2 if teacher else 0.5]
    if teacher:
        model.coefficients = [[0.03, 0.8, 0.08, 0, 0, 0],
                              [-0.02, 0.9, 0.03, 0, 0, 0],
                              [0.01, 1.0, 0.05, 0, 0, 0]]
    return model


def _parameters(model):
    return {"nodes": NODES, "vector_dimension": model.vector_dimension,
            "edges": [{"source": e.source, "destination": e.destination,
                       "weight": e.weight, "feedback": e.feedback} for e in model.edges],
            "coefficients": [list(row) for row in model.coefficients],
            "activation_types": [str(v).split('.')[-1] for v in model.activation_kinds],
            "roles": [str(v).split('.')[-1] for v in model.roles],
            "context_gains": list(model.context_gains), "context_gain": model.context_gain,
            "temperature_gain": model.temperature_gain, "temperature_limit": model.temperature_limit,
            "damping": model.damping}


def _dataset(ae, seed, count=90):
    rng = random.Random(seed)
    teacher = _model(ae, teacher=True)
    samples = []
    for _ in range(count):
        inputs = [[rng.uniform(-0.55, 0.55) for _ in range(NODES * DIMENSION)]
                  for _ in range(TICKS)]
        samples.append({"inputs": inputs, "target": list(teacher.predict(inputs))})
    ids = list(range(count))
    rng.shuffle(ids)
    a, b = count * 6 // 10, count * 8 // 10
    return samples, {"train": ids[:a], "val": ids[a:b], "test": ids[b:]}


def _metric(model, samples, ids):
    mse = sum(2 * model.loss(samples[i]["inputs"], samples[i]["target"])
              / (NODES * DIMENSION) for i in ids) / len(ids)
    return {"mse": mse, "rmse": mse ** 0.5}


def _metrics(model, samples, split_ids):
    return {name: _metric(model, samples, split_ids[name]) for name in SPLITS}


def _without_context(ae, model):
    """Copy parameters before disabling context; never alter the evaluated model."""
    copy = ae.WaveTrainer(NODES, DIMENSION)
    copy.edges = [ae.WaveTrainingEdge(e.source, e.destination, e.weight, e.feedback) for e in model.edges]
    copy.coefficients = model.coefficients
    copy.activation_kinds = model.activation_kinds
    copy.roles = model.roles
    copy.context_gains = model.context_gains
    copy.context_gain = 0.0
    copy.temperature_gain = model.temperature_gain
    copy.temperature_limit = model.temperature_limit
    copy.damping = model.damping
    copy.first_derivative_limit = model.first_derivative_limit
    copy.second_derivative_limit = model.second_derivative_limit
    return copy


def run_experiment(*, seed=2025, epochs=120, checkpoint="wave_context_checkpoint.json"):
    import ae_mind_pybind as ae

    if epochs < 1:
        raise ValueError("epochs must be positive")
    samples, split_ids = _dataset(ae, seed)
    teacher = _model(ae, teacher=True)
    model = _model(ae)
    no_context = _model(ae)
    no_context.context_gain = 0.0
    baseline = _metrics(model, samples, split_ids)
    teacher_ablation = _metrics(_without_context(ae, teacher), samples, split_ids)
    for _ in range(epochs):
        for i in split_ids["train"]:
            sample = samples[i]
            model.train_step(sample["inputs"], sample["target"], 0.04, 0.5)
            no_context.train_step(sample["inputs"], sample["target"], 0.04, 0.5)
            no_context.context_gain = 0.0
    trained = _metrics(model, samples, split_ids)
    ablation = _metrics(_without_context(ae, model), samples, split_ids)
    result = {"experiment": "synthetic_wave_context", "synthetic": True,
              "config": {"seed": seed, "epochs": epochs, "sample_count": len(samples),
                         "sequence_length": TICKS, "learning_rate": 0.04, "max_gradient_norm": 0.5,
                         "split_method": "seeded_shuffle_then_slice", "teacher": _parameters(teacher)},
              "split_ids": split_ids,
              "metrics": {"baseline": baseline, "trained": trained, "ablation_no_context": ablation,
                          "teacher_ablation_no_context": teacher_ablation,
                          "independently_trained_no_context": _metrics(no_context, samples, split_ids)},
              "checkpoint": _parameters(model),
              "independently_trained_no_context_checkpoint": _parameters(no_context)}
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--checkpoint", type=Path, default=Path("wave_context_checkpoint.json"))
    args = parser.parse_args()
    result = run_experiment(seed=args.seed, epochs=args.epochs, checkpoint=args.checkpoint)
    for split in SPLITS:
        metrics = result["metrics"]
        print(f"{split}: baseline={metrics['baseline'][split]['mse']:.8f} "
              f"trained={metrics['trained'][split]['mse']:.8f} "
              f"ablated={metrics['ablation_no_context'][split]['mse']:.8f} "
              f"trained_no_context={metrics['independently_trained_no_context'][split]['mse']:.8f}")
    print(f"checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()
