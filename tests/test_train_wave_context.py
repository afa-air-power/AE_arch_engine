"""Tests for the deterministic vector context-channel experiment."""
import json

import pytest

ae = pytest.importorskip("ae_mind_pybind")
from training.train_wave_context import (DIMENSION, NODES, TICKS, TOPOLOGY,
                                         _dataset, _metric, _model, _parameters,
                                         _without_context, run_experiment)


def test_context_training_is_deterministic_and_context_matters(tmp_path):
    first = run_experiment(seed=17, epochs=35, checkpoint=tmp_path / "one.json")
    second = run_experiment(seed=17, epochs=35, checkpoint=tmp_path / "two.json")
    assert first["split_ids"] == second["split_ids"]
    assert first["metrics"] == second["metrics"]
    assert first["independently_trained_no_context_checkpoint"] == second["independently_trained_no_context_checkpoint"]
    for split in ("train", "val", "test"):
        assert first["metrics"]["trained"][split]["mse"] < first["metrics"]["baseline"][split]["mse"]
        assert first["metrics"]["trained"][split]["mse"] < first["metrics"]["ablation_no_context"][split]["mse"]
    assert first["metrics"]["teacher_ablation_no_context"]["test"]["mse"] > 1e-8
    sets = [set(first["split_ids"][s]) for s in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_checkpoint_records_vector_context_metadata_and_no_mutation(tmp_path):
    path = tmp_path / "checkpoint.json"
    result = run_experiment(seed=3, epochs=2, checkpoint=path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == result
    checkpoint = saved["checkpoint"]
    assert checkpoint["vector_dimension"] == DIMENSION
    assert [(e["source"], e["destination"]) for e in checkpoint["edges"]] == list(TOPOLOGY)
    assert len(checkpoint["roles"]) == NODES
    assert "CONTEXT_CONTROLLER" in checkpoint["roles"]
    assert "CONTEXT_READER" in checkpoint["roles"]
    assert len(checkpoint["context_gains"]) == NODES
    assert saved["config"]["sequence_length"] == TICKS
    assert saved["config"]["split_method"] == "seeded_shuffle_then_slice"
    assert saved["checkpoint"]["context_gain"] == 1.0


def test_independent_no_context_matches_training_from_initialization(tmp_path):
    seed, epochs = 19, 3
    result = run_experiment(seed=seed, epochs=epochs, checkpoint=tmp_path / "model.json")
    samples, ids = _dataset(ae, seed)
    model = _model(ae)
    model.context_gain = 0.0
    initial = _parameters(model)
    for _ in range(epochs):
        for i in ids["train"]:
            sample = samples[i]
            model.train_step(sample["inputs"], sample["target"], 0.04, 0.5)
            model.context_gain = 0.0
    assert result["split_ids"] == ids
    assert result["independently_trained_no_context_checkpoint"] == _parameters(model)
    assert _parameters(model) != initial
    assert model.context_gain == 0.0
    for split in ("train", "val", "test"):
        assert result["metrics"]["independently_trained_no_context"][split] == _metric(model, samples, ids[split])
    assert result["independently_trained_no_context_checkpoint"] != _parameters(
        _without_context(ae, _model(ae, teacher=True)))


def test_context_ablation_does_not_mutate_model_or_data():
    samples, ids = _dataset(ae, 29)
    model = _model(ae, teacher=True)
    inputs_before = json.dumps(samples, sort_keys=True)
    params_before = _parameters(model)
    predictions_before = [list(model.predict(s["inputs"])) for s in samples]
    ablated = _without_context(ae, model)
    assert _metric(ablated, samples, ids["test"])["mse"] > 1e-8
    assert _parameters(model) == params_before
    assert [list(model.predict(s["inputs"])) for s in samples] == predictions_before
    assert json.dumps(samples, sort_keys=True) == inputs_before
