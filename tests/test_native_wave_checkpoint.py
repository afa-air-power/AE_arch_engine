import copy
import json

import pytest

import ae_mind_pybind as ae
from training.native_wave_checkpoint import load_checkpoint, save_checkpoint


def test_roundtrip(tmp_path):
    model = ae.WaveTrainer(2, 3)
    model.activation_kinds = [ae.WaveActivationKind.RELU, ae.WaveActivationKind.SOFT_SIGN]
    model.coefficients = [[0.1, 0.2, -0.3, 0.4, 0.5, 0.6],
                          [-0.2, 0.7, 0.1, 0.0, -0.1, 0.3]]
    model.roles = [ae.WaveNodeRole.CONTEXT_CONTROLLER, ae.WaveNodeRole.CONTEXT_READER]
    model.context_gains = [1.0, 0.4]
    model.derivative_coefficients = [0.2, -0.3]
    model.second_derivative_coefficients = [-0.4, 0.5]
    model.context_gain = 0.7
    model.edges = [ae.WaveTrainingEdge(1, 0, -0.42, True), ae.WaveTrainingEdge(0, 1, 0.75)]
    model.temperature_gain, model.temperature_limit, model.damping = 0.8, 2.3, 0.9
    model.first_derivative_limit, model.second_derivative_limit = 0.3, 0.1
    inputs = [[0.2, -0.1, 0.3, 0.4, 0.5, -0.2], [0.1, 0.2, 0.3, -0.4, 0.2, 0.1]]
    path = tmp_path / "checkpoint.json"
    save_checkpoint(model, path)
    restored = load_checkpoint(path)
    other = tmp_path / "other.json"
    save_checkpoint(restored, other)
    assert json.loads(path.read_text()) == json.loads(other.read_text())
    assert restored.predict(inputs) == model.predict(inputs)
    assert restored.vector_dimension == 3


def test_checkpoint_preserves_raw_derivatives(tmp_path):
    model = ae.WaveTrainer(1)
    model.activation_kinds = [ae.WaveActivationKind.IDENTITY]
    model.derivative_coefficients = [3.0]
    model.second_derivative_coefficients = [-2.0]
    path = tmp_path / "v3.json"
    save_checkpoint(model, path)
    restored = load_checkpoint(path)
    assert restored.derivative_coefficients == [3.0]
    assert restored.second_derivative_coefficients == [-2.0]
    import math
    assert restored.predict([[0.5], [0.2]])[0] == pytest.approx(
        0.2 - 0.5 * (math.tanh(3.0) + math.tanh(-2.0) / 8.0))


def test_load_legacy_checkpoint(tmp_path):
    path = tmp_path / "legacy.json"
    save_checkpoint(ae.WaveTrainer(1), path)
    data = json.loads(path.read_text())
    data["version"] = 1
    del data["derivative_coefficients"]
    del data["second_derivative_coefficients"]
    del data["globals"]["first_derivative_limit"]
    del data["globals"]["second_derivative_limit"]
    path.write_text(json.dumps(data))
    model = load_checkpoint(path)
    assert model.first_derivative_limit == model.second_derivative_limit == 0
    assert model.derivative_coefficients == model.second_derivative_coefficients == [0.0]


def test_invalid_checkpoints_do_not_modify_model(tmp_path):
    model = ae.WaveTrainer(2)
    path = tmp_path / "checkpoint.json"
    save_checkpoint(model, path)
    original = json.loads(path.read_text())
    bad = []
    for key, value in [("version", 4), ("nodes", 0), ("vector_dimension", True),
                       ("activation_kinds", ["RELU", "UNKNOWN"]),
                       ("coefficients", [[1] * 6, [1] * 5]),
                       ("edges", [{"source": 0, "destination": 2, "weight": 1}]),
                       ("globals", {"temperature_gain": 1, "temperature_limit": -1, "damping": 1})]:
        data = copy.deepcopy(original)
        data[key] = value
        bad.append(data)
    data = copy.deepcopy(original)
    data["coefficients"][0][0] = float("nan")
    bad.append(data)
    for data in bad:
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            load_checkpoint(path)
        assert model.predict([[0.1, 0.2]]) == ae.WaveTrainer(2).predict([[0.1, 0.2]])
    path.write_text('{"version": 1, "version": 1}')
    with pytest.raises(ValueError, match="duplicate"):
        load_checkpoint(path)


def test_invalid_save_keeps_previous_file(tmp_path):
    path = tmp_path / "checkpoint.json"
    model = ae.WaveTrainer(1)
    save_checkpoint(model, path)
    before = path.read_bytes()
    model.damping = float("inf")
    with pytest.raises(ValueError):
        save_checkpoint(model, path)
    assert path.read_bytes() == before
