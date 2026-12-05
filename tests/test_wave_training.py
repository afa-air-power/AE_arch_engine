"""Tests for the standalone fixed-wave BPTT reference trainer."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.wave_train import make_toy_dataset, ring_adjacency, train


def test_wave_training_reduces_loss_and_keeps_topology_fixed() -> None:
    dataset = make_toy_dataset(samples=20, steps=10, seed=3)
    adjacency = ring_adjacency(4)
    model, history = train(dataset, adjacency=adjacency, epochs=80, learning_rate=0.03, seed=3)

    assert history[-1]["loss"] < history[0]["loss"]
    assert history[-1]["val_loss"] < history[0]["val_loss"]
    np.testing.assert_array_equal(model.adjacency, adjacency)
    assert not np.allclose(model.input_weight, 0.0)
    assert np.isfinite(history[-1]["loss"])


def test_wave_shapes_and_determinism() -> None:
    dataset = make_toy_dataset(samples=8, steps=5, seed=11)
    first, first_history = train(dataset, epochs=3, seed=9)
    second, second_history = train(dataset, epochs=3, seed=9)
    np.testing.assert_allclose(first.predict(dataset.inputs), second.predict(dataset.inputs))
    assert first_history == second_history


if __name__ == "__main__":
    test_wave_training_reduces_loss_and_keeps_topology_fixed()
    test_wave_shapes_and_determinism()
    print("[PASS] Wave training tests succeeded!")
