"""Tests for the independent, synthetic native WaveTrainer experiment."""

import json

import pytest

ae = pytest.importorskip("ae_mind_pybind")

from training.train_native_wave import run_experiment


def test_train_val_test_are_deterministic_and_leakage_free(tmp_path):
    first = run_experiment(seed=17, epochs=80, checkpoint=tmp_path / "first.json")
    second = run_experiment(seed=17, epochs=80, checkpoint=tmp_path / "second.json")

    assert first["split_ids"] == second["split_ids"]
    assert first["metrics"] == second["metrics"]
    assert first["metrics"]["after"]["train"]["mse"] < first["metrics"]["baseline"]["train"]["mse"]
    assert first["metrics"]["after"]["val"]["mse"] < first["metrics"]["baseline"]["val"]["mse"]
    assert first["metrics"]["after"]["test"]["mse"] < first["metrics"]["baseline"]["test"]["mse"]
    assert set(first["split_ids"]) == {"train", "val", "test"}
    assert not (set(first["split_ids"]["train"]) & set(first["split_ids"]["val"]))
    assert not (set(first["split_ids"]["train"]) & set(first["split_ids"]["test"]))
    assert not (set(first["split_ids"]["val"]) & set(first["split_ids"]["test"]))


def test_checkpoint_contains_explicit_parameters_and_input_config(tmp_path):
    path = tmp_path / "checkpoint.json"
    result = run_experiment(seed=3, epochs=2, checkpoint=path)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved == result
    assert saved["synthetic"] is True
    assert saved["input_config"]["seed"] == 3
    assert saved["input_config"]["split_method"] == "seeded_shuffle_then_slice"
    weights = saved["checkpoint"]["weights"]
    assert len(weights["coefficients"]) == 2
    assert all(len(row) == 6 for row in weights["coefficients"])
    assert {"temperature_gain", "temperature_limit", "damping", "edges", "coefficients"} <= set(weights)
