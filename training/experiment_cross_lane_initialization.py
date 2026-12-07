#!/usr/bin/env python3
"""Reproducible synthetic comparison of parallel wave topologies.

This is intentionally a bounded experiment: it uses the native WaveTrainer on a
teacher-generated AR(1) sequence task because the repository has no labeled
benchmark isolating cross-lane connectivity. It never writes the training
ledger; the default result is a separate JSON artifact.
"""
import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import ae_mind_pybind as ae

NODES = 8
TICKS = 128
TRAIN_COUNT = 48
VAL_COUNT = 48
TEACHER_D1 = 0.35
TEACHER_D2 = -0.18  # raw parameter; effective d2 is tanh(raw) / 8
EDGE_WEIGHT = 0.72
CROSS_WEIGHT = 0.05
FLOAT_MIN = 1.1754943508222875e-38
CONDITIONS = {"absent": None, "zero": 0.0, "float_min": FLOAT_MIN, "0.05": 0.05}
CROSS_EDGES = {(1, 4), (2, 3), (3, 6), (4, 5)}


def topology(cross_lane: bool):
    # Two parallel lanes from node 0, then a shared output. The only changed
    # edges are the explicitly marked cross-lane bridges.
    edges = [(0, 1), (0, 2), (1, 3), (3, 5), (5, 7),
             (2, 4), (4, 6), (6, 7)]
    if cross_lane:
        edges += [(1, 4), (2, 3), (3, 6), (4, 5)]
    return edges


def make_model(cross_weight, d_mode: str, d1=0.0, d2=0.0):
    model = ae.WaveTrainer(NODES, 1)
    model.activation_kinds = [ae.WaveActivationKind.IDENTITY] * NODES
    model.coefficients = [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0] for _ in range(NODES)]
    model.edges = [ae.WaveTrainingEdge(a, b, cross_weight if (a, b) in CROSS_EDGES else EDGE_WEIGHT)
                   for a, b in topology(cross_weight is not None)]
    model.derivative_coefficients = [d1] * NODES
    model.second_derivative_coefficients = [d2] * NODES
    model.first_derivative_limit = 1.25
    model.second_derivative_limit = 1.5
    return model


def samples(seed, count, teacher):
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        x = 0.0
        sequence = []
        for _ in range(TICKS):
            x = 0.55 * x + rng.uniform(-0.45, 0.45)
            vector = [0.0] * NODES
            vector[0] = x
            sequence.append(vector)
        result.append((sequence, teacher.predict(sequence)))
    return result


def evaluate(model, data):
    losses = []
    maxima = 0.0
    nonfinite = 0
    for sequence, target in data:
        try:
            prediction = model.predict(sequence)
            loss = model.loss(sequence, target)
            if not math.isfinite(loss) or any(not math.isfinite(v) for v in prediction):
                nonfinite += 1
            else:
                losses.append(loss)
                maxima = max(maxima, max(abs(v) for v in prediction))
        except (ValueError, OverflowError, RuntimeError):
            nonfinite += 1
    return {"loss": statistics.fmean(losses) if losses else None,
            "max_abs_state": maxima, "nonfinite_samples": nonfinite}


def freeze_ablation(model, d_mode):
    if d_mode in ("none", "d2"):
        model.derivative_coefficients = [0.0] * NODES
    if d_mode in ("none", "d1"):
        model.second_derivative_coefficients = [0.0] * NODES


def train_one(condition, cross_weight, d_mode, seed, epochs, rate, train_data, val_data):
    model = make_model(cross_weight, d_mode)
    def weights():
        return [{"source": e.source, "destination": e.destination, "weight": e.weight}
                for e in model.edges if (e.source, e.destination) in CROSS_EDGES]
    initial_weights = weights()
    initial = evaluate(model, val_data)
    history = []
    unstable = False
    start = time.perf_counter()
    for epoch in range(epochs):
        order = list(range(len(train_data)))
        random.Random(seed + 100003 * epoch).shuffle(order)
        for index in order:
            sequence, target = train_data[index]
            try:
                model.train_step(sequence, target, rate, 5.0)
                freeze_ablation(model, d_mode)
            except (ValueError, OverflowError, RuntimeError):
                unstable = True
                break
        train_metrics = evaluate(model, train_data)
        val_metrics = evaluate(model, val_data)
        if train_metrics["nonfinite_samples"] or val_metrics["nonfinite_samples"]:
            unstable = True
        history.append({"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics})
        if unstable:
            break
    elapsed = time.perf_counter() - start
    final = history[-1] if history else {"train": evaluate(model, train_data),
                                         "validation": evaluate(model, val_data)}
    val_losses = [h["validation"]["loss"] for h in history if h["validation"]["loss"] is not None]
    spikes = sum(1 for a, b in zip(val_losses, val_losses[1:]) if b > max(1e-12, 2.0 * a))
    return {"seed": seed, "condition": condition, "cross_lane_weight": cross_weight,
            "d_mode": d_mode, "epochs_completed": len(history), "seconds": elapsed,
            "initial_cross_lane_weights": initial_weights, "final_cross_lane_weights": weights(),
            "initial_validation": initial, "final": final, "unstable": unstable,
            "validation_loss_spikes_gt_2x": spikes, "history": history}


def run(args):
    all_results = []
    for seed in args.seeds:
        teacher = make_model(CROSS_WEIGHT, "both", TEACHER_D1, TEACHER_D2)
        train = samples(seed, args.train_count, teacher)
        validation = samples(seed + 1_000_000, args.val_count, teacher)
        for condition, cross_weight in CONDITIONS.items():
            for d_mode in ("none", "d1", "d2", "both"):
                all_results.append(train_one(condition, cross_weight, d_mode, seed, args.epochs,
                                             args.rate, train, validation))
    grouped = {}
    for result in all_results:
        key = (result["condition"], result["d_mode"])
        grouped.setdefault(key, []).append(result)
    summary = []
    for (cross, mode), values in sorted(grouped.items()):
        losses = [v["final"]["validation"]["loss"] for v in values
                  if v["final"]["validation"]["loss"] is not None]
        train_losses = [v["final"]["train"]["loss"] for v in values
                        if v["final"]["train"]["loss"] is not None]
        summary.append({
            "condition": cross,
            "cross_lane_weight": CONDITIONS[cross],
            "d_mode": mode,
            "train_loss_mean": statistics.fmean(train_losses) if train_losses else None,
            "train_loss_std": statistics.stdev(train_losses) if len(train_losses) > 1 else None,
            "validation_loss_mean": statistics.fmean(losses) if losses else None,
            "validation_loss_std": statistics.stdev(losses) if len(losses) > 1 else None,
            "unstable_runs": sum(v["unstable"] for v in values),
            "nonfinite_samples_total": sum(v["final"]["validation"]["nonfinite_samples"] for v in values),
            "validation_loss_spikes_total": sum(v["validation_loss_spikes_gt_2x"] for v in values),
        })
    return {"experiment": "cross_lane_initialization", "version": 1,
            "epochs": args.epochs, "learning_rate": args.rate,
            "gradient_logging": "not exposed by Python binding; weights recorded before and after training",
            "synthetic": True, "seeds": args.seeds, "ticks": TICKS,
            "train_count": args.train_count, "validation_count": args.val_count,
            "teacher": {"cross_lane_weight": CROSS_WEIGHT, "raw_d1": TEACHER_D1,
                        "raw_d2": TEACHER_D2, "effective_d1": math.tanh(TEACHER_D1),
                        "effective_d2": math.tanh(TEACHER_D2) / 8.0},
            "parameterization": {"d1_effective": "tanh(raw_d1)",
                                 "d2_effective": "tanh(raw_d2)/8"},
            "summary": summary, "results": all_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--rate", type=float, default=0.002)
    parser.add_argument("--train-count", type=int, default=TRAIN_COUNT)
    parser.add_argument("--val-count", type=int, default=VAL_COUNT)
    parser.add_argument("--output", type=Path, default=Path("docs/cross_lane_initialization_results.json"))
    args = parser.parse_args()
    if args.epochs < 1 or args.rate <= 0 or args.train_count < 1 or args.val_count < 1:
        parser.error("epochs, rate and sample counts must be positive")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = [{"cross": r["cross_lane_weight"], "d": r["d_mode"], "seed": r["seed"],
                "val_loss": r["final"]["validation"]["loss"], "seconds": r["seconds"],
                "unstable": r["unstable"]} for r in result["results"]]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
