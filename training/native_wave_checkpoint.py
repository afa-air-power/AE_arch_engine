"""Versioned JSON checkpoints for the Python-bound native WaveTrainer.

Loading constructs a new trainer; it never mutates an existing model.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path


_FORMAT = "ae.native_wave_trainer"
_VERSION = 3
_KINDS = ("TANH_POLYNOMIAL", "IDENTITY", "RELU", "SIGMOID", "BOUNDED", "SOFT_SIGN")
_LEGACY_GLOBALS = ("temperature_gain", "temperature_limit", "damping", "context_gain")
_GLOBALS = _LEGACY_GLOBALS + ("first_derivative_limit", "second_derivative_limit")
_ROLES = ("STANDARD", "CONTEXT_CONTROLLER", "CONTEXT_READER")


def _object(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"invalid {label} fields")
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {label}")
    return value


def _number(value, label):
    if type(value) not in (int, float):
        raise ValueError(f"invalid {label}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"invalid {label}") from exc
    if not math.isfinite(result):
        raise ValueError(f"invalid {label}")
    return result


def _validate(data):
    keys = ("format", "version", "nodes", "vector_dimension", "activation_kinds",
            "roles", "context_gains", "coefficients", "edges", "globals")
    if isinstance(data, dict) and data.get("version") == 3:
        keys += ("derivative_coefficients", "second_derivative_coefficients")
    _object(data, keys, "checkpoint")
    if data["format"] != _FORMAT or type(data["version"]) is not int or data["version"] not in (1, 2, _VERSION):
        raise ValueError("unsupported checkpoint format or version")
    nodes = _integer(data["nodes"], "nodes", 1)
    dimension = _integer(data["vector_dimension"], "vector_dimension", 1)
    kinds = data["activation_kinds"]
    if not isinstance(kinds, list) or len(kinds) != nodes or any(type(k) is not str or k not in _KINDS for k in kinds):
        raise ValueError("invalid activation_kinds")
    roles = data["roles"]
    gains = data["context_gains"]
    if not isinstance(roles, list) or len(roles) != nodes or any(type(r) is not str or r not in _ROLES for r in roles):
        raise ValueError("invalid roles")
    if not isinstance(gains, list) or len(gains) != nodes:
        raise ValueError("invalid context gains")
    for gain in gains:
        _number(gain, "context gain")
    derivative = data.get("derivative_coefficients", [0.0] * nodes)
    if not isinstance(derivative, list) or len(derivative) != nodes:
        raise ValueError("invalid derivative coefficients")
    for value in derivative:
        _number(value, "derivative coefficient")
    second = data.get("second_derivative_coefficients", [0.0] * nodes)
    if not isinstance(second, list) or len(second) != nodes:
        raise ValueError("invalid second derivative coefficients")
    for value in second:
        _number(value, "second derivative coefficient")
    coefficients = data["coefficients"]
    if not isinstance(coefficients, list) or len(coefficients) != nodes:
        raise ValueError("invalid coefficients")
    for row in coefficients:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("invalid coefficient row")
        for value in row:
            _number(value, "coefficient")
    edges = data["edges"]
    if not isinstance(edges, list):
        raise ValueError("invalid edges")
    for edge in edges:
        _object(edge, ("source", "destination", "weight", "feedback"), "edge")
        if type(edge["feedback"]) is not bool:
            raise ValueError("invalid feedback flag")
        if _integer(edge["source"], "source") >= nodes or _integer(edge["destination"], "destination") >= nodes:
            raise ValueError("edge endpoint out of range")
        _number(edge["weight"], "weight")
    names = _LEGACY_GLOBALS if data["version"] == 1 else _GLOBALS
    globals_ = _object(data["globals"], names, "globals")
    for name in names:
        _number(globals_[name], name)
    for name in ("temperature_limit", "first_derivative_limit", "second_derivative_limit"):
        if globals_.get(name, 0) < 0:
            raise ValueError(f"negative {name}")
    return nodes, dimension


def _snapshot(model):
    data = {
        "format": _FORMAT,
        "version": _VERSION,
        "nodes": len(model.coefficients),
        "vector_dimension": model.vector_dimension,
        "activation_kinds": [str(kind).split(".")[-1] for kind in model.activation_kinds],
        "roles": [str(role).split(".")[-1] for role in model.roles],
        "context_gains": list(model.context_gains),
        "derivative_coefficients": list(model.derivative_coefficients),
        "second_derivative_coefficients": list(model.second_derivative_coefficients),
        "coefficients": [list(row) for row in model.coefficients],
        "edges": [{"source": edge.source, "destination": edge.destination, "weight": edge.weight,
                   "feedback": edge.feedback} for edge in model.edges],
        "globals": {name: getattr(model, name) for name in _GLOBALS},
    }
    _validate(data)
    return data


def save_checkpoint(model, path):
    """Validate and atomically save a bound trainer to a JSON file."""
    text = json.dumps(_snapshot(model), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as file:
            temporary = file.name
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_checkpoint(path):
    """Validate a JSON checkpoint and return a newly constructed WaveTrainer."""
    import ae_mind_pybind as ae

    with open(path, encoding="utf-8") as file:
        data = json.load(file, object_pairs_hook=_unique_object)
    nodes, dimension = _validate(data)
    model = ae.WaveTrainer(nodes, dimension)
    model.coefficients = data["coefficients"]
    model.activation_kinds = [getattr(ae.WaveActivationKind, kind) for kind in data["activation_kinds"]]
    model.roles = [getattr(ae.WaveNodeRole, role) for role in data["roles"]]
    model.context_gains = data["context_gains"]
    model.derivative_coefficients = data.get("derivative_coefficients", [0.0] * nodes)
    model.second_derivative_coefficients = data.get("second_derivative_coefficients", [0.0] * nodes)
    model.edges = [ae.WaveTrainingEdge(edge["source"], edge["destination"], edge["weight"], edge["feedback"])
                   for edge in data["edges"]]
    for name in _GLOBALS:
        setattr(model, name, data["globals"].get(name, 0.0))
    return model
