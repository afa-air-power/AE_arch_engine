"""Standalone NumPy trainer for a fixed wave graph.

The topology is deliberately not learned: each time step propagates the previous
state through a supplied adjacency matrix, while input gains, recurrent gains,
and the readout are learned with an explicit BPTT pass.  This is a small CPU
reference for experimenting with wave coefficients without depending on the C++
engine or a deep-learning framework.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np


@dataclass
class WaveDataset:
    inputs: np.ndarray  # [samples, steps, input_dim]
    targets: np.ndarray  # [samples, steps, output_dim]

    def __post_init__(self) -> None:
        self.inputs = np.asarray(self.inputs, dtype=np.float64)
        self.targets = np.asarray(self.targets, dtype=np.float64)
        if self.inputs.ndim != 3 or self.targets.ndim != 3:
            raise ValueError("inputs and targets must have shape [samples, steps, features]")
        if self.inputs.shape[:2] != self.targets.shape[:2]:
            raise ValueError("inputs and targets must have the same sample/time dimensions")
        if 0 in self.inputs.shape or 0 in self.targets.shape:
            raise ValueError("dataset dimensions must be nonzero")
        if not np.all(np.isfinite(self.inputs)) or not np.all(np.isfinite(self.targets)):
            raise ValueError("dataset values must be finite")


def make_toy_dataset(samples: int = 24, steps: int = 12, seed: int = 7) -> WaveDataset:
    """Create a tiny sequence task: predict a bounded leaky accumulation of input."""
    rng = np.random.default_rng(seed)
    inputs = rng.uniform(-0.8, 0.8, size=(samples, steps, 1))
    targets = np.zeros((samples, steps, 1), dtype=np.float64)
    for t in range(steps):
        previous = targets[:, t - 1, 0] if t else 0.0
        targets[:, t, 0] = np.tanh(0.65 * previous + 0.8 * inputs[:, t, 0])
    return WaveDataset(inputs, targets)


class FixedWaveGraph:
    """A recurrent wave graph with fixed topology and trainable coefficients."""

    def __init__(self, adjacency: np.ndarray, input_dim: int, output_dim: int, seed: int = 0):
        adjacency = np.asarray(adjacency, dtype=np.float64)
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("adjacency must be a square matrix")
        if not np.all(np.isfinite(adjacency)):
            raise ValueError("adjacency must be finite")
        self.adjacency = adjacency
        self.nodes = adjacency.shape[0]
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(max(input_dim, 1))
        self.input_weight = rng.normal(0.0, scale, (self.nodes, input_dim))
        self.recurrent_gain = rng.normal(0.0, 0.05, self.nodes)
        self.bias = np.zeros(self.nodes)
        self.readout = rng.normal(0.0, 0.1, (self.nodes, output_dim))
        self.output_bias = np.zeros(output_dim)

    @property
    def parameters(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in
                ("input_weight", "recurrent_gain", "bias", "readout", "output_bias")}

    def forward(self, inputs: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        inputs = np.asarray(inputs, dtype=np.float64)
        if inputs.ndim != 3 or inputs.shape[2] != self.input_weight.shape[1]:
            raise ValueError("inputs must have shape [samples, steps, input_dim]")
        batch, steps, _ = inputs.shape
        states = np.zeros((batch, steps, self.nodes))
        previous = np.zeros((batch, self.nodes))
        for t in range(steps):
            propagated = previous @ self.adjacency.T
            pre = inputs[:, t] @ self.input_weight.T + propagated * self.recurrent_gain + self.bias
            states[:, t] = np.tanh(pre)
            previous = states[:, t]
        outputs = states @ self.readout + self.output_bias
        return outputs, {"states": states, "inputs": inputs}

    def loss_and_grad(self, inputs: np.ndarray, targets: np.ndarray):
        outputs, cache = self.forward(inputs)
        states = cache["states"]
        error = outputs - targets
        loss = float(np.mean(error * error))
        count = error.size
        grads = {name: np.zeros_like(value) for name, value in self.parameters.items()}
        dstate_next = np.zeros((inputs.shape[0], self.nodes))
        for t in range(inputs.shape[1] - 1, -1, -1):
            grads["readout"] += states[:, t].T @ (2.0 * error[:, t] / count)
            grads["output_bias"] += np.sum(2.0 * error[:, t] / count, axis=0)
            dstate = (2.0 * error[:, t] / count) @ self.readout.T + dstate_next
            dpre = dstate * (1.0 - states[:, t] ** 2)
            grads["input_weight"] += dpre.T @ inputs[:, t]
            previous = states[:, t - 1] if t else np.zeros_like(states[:, t])
            propagated = previous @ self.adjacency.T
            grads["recurrent_gain"] += np.sum(dpre * propagated, axis=0)
            grads["bias"] += np.sum(dpre, axis=0)
            dstate_next = (dpre * self.recurrent_gain) @ self.adjacency
        return loss, grads, outputs

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        return self.forward(inputs)[0]


def ring_adjacency(nodes: int = 4) -> np.ndarray:
    """Return a fixed, row-normalized bidirectional ring topology."""
    if nodes < 2:
        raise ValueError("a ring needs at least two nodes")
    matrix = np.zeros((nodes, nodes), dtype=np.float64)
    for i in range(nodes):
        matrix[i, (i - 1) % nodes] = 0.5
        matrix[i, (i + 1) % nodes] = 0.5
    return matrix


def train(dataset: WaveDataset, *, adjacency: np.ndarray | None = None, nodes: int = 4,
          epochs: int = 200, learning_rate: float = 0.03, seed: int = 0,
          validation_fraction: float = 0.25) -> tuple[FixedWaveGraph, list[dict[str, float]]]:
    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive")
    split = max(1, int(len(dataset.inputs) * (1.0 - validation_fraction)))
    split = min(split, len(dataset.inputs))
    model = FixedWaveGraph(adjacency if adjacency is not None else ring_adjacency(nodes),
                           dataset.inputs.shape[2], dataset.targets.shape[2], seed)
    moments = {name: np.zeros_like(value) for name, value in model.parameters.items()}
    velocities = {name: np.zeros_like(value) for name, value in model.parameters.items()}
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        loss, grads, _ = model.loss_and_grad(dataset.inputs[:split], dataset.targets[:split])
        for name, parameter in model.parameters.items():
            moments[name] = 0.9 * moments[name] + 0.1 * grads[name]
            velocities[name] = 0.999 * velocities[name] + 0.001 * grads[name] ** 2
            m_hat = moments[name] / (1.0 - 0.9 ** epoch)
            v_hat = velocities[name] / (1.0 - 0.999 ** epoch)
            parameter -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_inputs, val_targets = dataset.inputs[split:], dataset.targets[split:]
        val_loss = model.loss_and_grad(val_inputs, val_targets)[0] if len(val_inputs) else loss
        history.append({"epoch": float(epoch), "loss": loss, "val_loss": val_loss})
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    dataset = make_toy_dataset(seed=args.seed)
    model, history = train(dataset, epochs=args.epochs, seed=args.seed)
    print(f"loss: {history[0]['loss']:.6f} -> {history[-1]['loss']:.6f}")
    print(f"val_loss: {history[0]['val_loss']:.6f} -> {history[-1]['val_loss']:.6f}")
    print("learned recurrent_gain:", np.round(model.recurrent_gain, 4).tolist())


if __name__ == "__main__":
    main()
