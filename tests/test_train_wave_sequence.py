"""Tests for the deterministic, leakage-free sequence experiment."""
import json
import pytest

ae = pytest.importorskip("ae_mind_pybind")
from training.train_wave_sequence import NODES, TICKS, TOPOLOGY, run_experiment


def test_sequence_training_is_deterministic_and_improves_all_splits(tmp_path):
    first = run_experiment(seed=17, epochs=35, checkpoint=tmp_path / "one.json")
    second = run_experiment(seed=17, epochs=35, checkpoint=tmp_path / "two.json")
    assert first["split_ids"] == second["split_ids"]
    assert first["metrics"] == second["metrics"]
    for split in ("train", "val", "test"):
        assert first["metrics"]["trained"][split]["mse"] < first["metrics"]["baseline"][split]["mse"]
    sets = [set(first["split_ids"][s]) for s in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_checkpoint_records_sequence_topology_and_model_metadata(tmp_path):
    path = tmp_path / "checkpoint.json"
    result = run_experiment(seed=3, epochs=2, checkpoint=path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == result
    checkpoint = saved["checkpoint"]
    assert [(e["source"], e["destination"]) for e in checkpoint["edges"]] == list(TOPOLOGY)
    assert len(checkpoint["edges"]) == 4
    assert len(checkpoint["coefficients"]) == NODES
    assert len(checkpoint["activation_types"]) == NODES
    assert saved["config"]["sequence_length"] == TICKS
    assert saved["config"]["split_method"] == "seeded_shuffle_then_slice"
