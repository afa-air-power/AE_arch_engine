#!/usr/bin/env python3
"""Reproducible teacher/student derivative-coefficient experiment (native WaveTrainer)."""
import argparse
import json
import math
import random

import ae_mind_pybind as ae

TICKS = 8
FIRST_LIMIT = 0.65
SECOND_LIMIT = 0.8


def model(first=0.0, second=0.0):
    m = ae.WaveTrainer(1, 1)
    m.activation_kinds = [ae.WaveActivationKind.IDENTITY]
    m.derivative_coefficients = [first]
    m.second_derivative_coefficients = [second]
    m.first_derivative_limit = FIRST_LIMIT
    m.second_derivative_limit = SECOND_LIMIT
    return m


def dataset(seed, count):
    rng = random.Random(seed)
    teacher = model(0.35, -0.18)
    samples = []
    for _ in range(count):
        x = 0.0
        sequence = []
        for _ in range(TICKS):
            x = 0.45 * x + rng.uniform(-0.65, 0.65)
            sequence.append([x])
        samples.append((sequence, teacher.predict(sequence)))
    return samples


def metrics(m, samples):
    loss = sum(m.loss(x, y) for x, y in samples) / len(samples)
    first_hits = second_hits = total = 0
    # Reconstruct the two ordered clamps for this one-node identity model.
    for seq, _ in samples:
        raw_history = [0.0, 0.0, 0.0]
        previous = previous_delta = 0.0
        for index, (x,) in enumerate(seq):
            c = m.coefficients[0]
            raw = sum(v * x ** k for k, v in enumerate(c))
            p, q, r = raw_history
            value = m.damping * (raw - math.tanh(m.derivative_coefficients[0]) * (p - q)
                                 - (math.tanh(m.second_derivative_coefficients[0]) / 8.0) * (p - 2*q + r))
            delta = value - previous
            second_hits += abs(delta - previous_delta) >= SECOND_LIMIT
            delta = max(previous_delta - SECOND_LIMIT, min(previous_delta + SECOND_LIMIT, delta))
            first_hits += abs(delta) >= FIRST_LIMIT
            delta = max(-FIRST_LIMIT, min(FIRST_LIMIT, delta))
            previous += delta
            previous_delta = delta
            raw_history = [raw, p, q]
            # Check our instrumentation against the actual native forward path.
            assert abs(previous - m.predict(seq[:index + 1])[0]) < 1e-10
            total += 1
    return {"loss": loss, "mse": 2 * loss, "first_limit_rate": first_hits / total,
            "second_limit_rate": second_hits / total, "evaluated_ticks": total}


def run(seed, epochs, rate):
    train, val = dataset(seed, 160), dataset(seed + 1, 80)
    baseline, learned = model(), model()
    history = []
    for epoch in range(epochs + 1):
        if epoch % 10 == 0 or epoch == epochs:
            history.append({"epoch": epoch, "baseline": {"train": metrics(baseline, train),
                            "val": metrics(baseline, val)},
                            "learned": {"train": metrics(learned, train), "val": metrics(learned, val),
                                        "first_coefficient": learned.derivative_coefficients[0],
                                        "second_coefficient": learned.second_derivative_coefficients[0]}})
        if epoch == epochs:
            break
        order = list(range(len(train)))
        random.Random(seed + 10000 + epoch).shuffle(order)
        for i in order:
            x, y = train[i]
            for m in (baseline, learned):
                m.train_step(x, y, rate, 1e6)
            # Project the two parameters to zero after each update. At max_norm=1e6
            # clipping is inactive here, so other updates equal frozen-parameter SGD.
            baseline.derivative_coefficients = [0.0]
            baseline.second_derivative_coefficients = [0.0]
    return {"seed": seed, "epochs": epochs, "learning_rate": rate, "train_seed": seed,
            "val_seed": seed + 1, "train_samples": len(train), "val_samples": len(val),
            "ticks": TICKS, "first_limit": FIRST_LIMIT, "second_limit": SECOND_LIMIT,
            "teacher_coefficients": [0.35, -0.18], "history": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--rate', type=float, default=0.02)
    parser.add_argument('--output', default='reports/derivative_learning_results.json')
    args = parser.parse_args()
    if args.epochs < 1 or args.rate <= 0:
        parser.error('epochs and rate must be positive')
    result = run(args.seed, args.epochs, args.rate)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(result['history'][-1], indent=2))


if __name__ == '__main__':
    main()
