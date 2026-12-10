from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from training.triz_dataset import (
    build_triz_dataset,
    load_triz_cases,
    principle_targets,
    split_cases,
    vectorize_cases,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "triz" / "triz_cases.jsonl"


def test_curated_dataset_shape_and_splits():
    cases = load_triz_cases(DATA)
    assert len(cases) >= 60
    assert {case["language"] for case in cases} == {"ru", "en"}
    splits = split_cases(cases)
    assert {name for name, values in splits.items() if values} == {"train", "validation", "test"}
    assert sum(map(len, splits.values())) == len(cases)
    assert len(splits["train"]) >= 40
    assert len(splits["validation"]) >= 8
    assert len(splits["test"]) >= 8
    assert all(case["contradiction"]["improves"] != case["contradiction"]["worsens"] for case in cases)


def test_vectorization_is_deterministic_and_has_no_label_leakage():
    cases = load_triz_cases(DATA)
    first = vectorize_cases(cases[:4], dimension=24)
    altered = [dict(case, expected_principle_ids=[40]) for case in cases[:4]]
    second = vectorize_cases(altered, dimension=24)
    assert first.shape == (4, 24)
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)
    assert np.array_equal(first, vectorize_cases(cases[:4], dimension=24))


def test_targets_are_multihot_and_dataset_adapter():
    cases = load_triz_cases(DATA)
    targets = principle_targets(cases[:2])
    assert targets.shape == (2, 40)
    assert targets.dtype == np.float32
    assert np.all((targets == 0) | (targets == 1))
    assert np.all(targets.sum(axis=1) >= 1)
    dataset = build_triz_dataset(DATA, dimension=16)
    assert set(dataset) == {"train", "validation", "test"}
    assert dataset["train"]["features"].shape[1] == 16
    assert dataset["test"]["targets"].shape[1] == 40


def test_validation_rejects_generated_or_malformed_case(tmp_path):
    case = load_triz_cases(DATA)[0]
    case["generated"] = True
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(case, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="generated"):
        load_triz_cases(path)
