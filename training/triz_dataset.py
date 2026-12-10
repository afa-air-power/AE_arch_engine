"""Deterministic loader and feature adapter for the curated TRIZ cases.

The input is JSON Lines.  Features are derived only from the problem statement,
contradiction, conditions, and constraints; expected principles are never used
as inputs (avoiding target leakage).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

SPLITS = ("train", "validation", "test")
REQUIRED = {"id", "language", "split", "problem", "contradiction", "conditions", "constraints", "expected_principle_ids"}
_TOKEN = re.compile(r"[\w]+", re.UNICODE)


def load_triz_cases(path: str | pathlib.Path) -> list[dict[str, Any]]:
    """Load and validate JSONL cases, preserving file order."""
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_no, line in enumerate(pathlib.Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid JSON") from exc
        _validate_case(item, line_no)
        if item["id"] in seen:
            raise ValueError(f"line {line_no}: duplicate id {item['id']}")
        seen.add(item["id"])
        cases.append(item)
    if not cases:
        raise ValueError("TRIZ dataset is empty")
    return cases


def _validate_case(case: Mapping[str, Any], line_no: int = 0) -> None:
    prefix = f"line {line_no}: " if line_no else ""
    missing = REQUIRED - set(case)
    if missing:
        raise ValueError(f"{prefix}missing fields: {sorted(missing)}")
    if not isinstance(case["id"], str) or not case["id"].strip():
        raise ValueError(f"{prefix}id must be a non-empty string")
    if case["language"] not in {"ru", "en"}:
        raise ValueError(f"{prefix}language must be ru or en")
    if case["split"] not in SPLITS:
        raise ValueError(f"{prefix}split must be one of {SPLITS}")
    if not isinstance(case["problem"], str) or not case["problem"].strip():
        raise ValueError(f"{prefix}problem must be non-empty")
    contradiction = case["contradiction"]
    if not isinstance(contradiction, Mapping) or not isinstance(contradiction.get("improves"), str) or not isinstance(contradiction.get("worsens"), str):
        raise ValueError(f"{prefix}contradiction needs improves and worsens strings")
    for field in ("conditions", "constraints", "expected_principle_ids"):
        if not isinstance(case[field], list) or not case[field]:
            raise ValueError(f"{prefix}{field} must be a non-empty list")
    if field == "expected_principle_ids":
        if any(not isinstance(value, int) or value < 1 or value > 40 for value in case[field]):
            raise ValueError(f"{prefix}principle IDs must be integers in 1..40")
    if case.get("generated", False) is not False:
        raise ValueError(f"{prefix}generated cases are not accepted in this curated dataset")


def split_cases(cases: Iterable[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Return deterministic, copied split lists; no random reshuffling is done."""
    result = {name: [] for name in SPLITS}
    for case in cases:
        _validate_case(case)
        result[case["split"]].append(dict(case))
    return result


def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN.findall(text)]


def _hash_bucket(token: str, dimension: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dimension


def vectorize_cases(cases: Iterable[Mapping[str, Any]], dimension: int = 32) -> np.ndarray:
    """Convert cases to stable numeric inputs.

    The first ``dimension`` columns are signed hashed lexical features.  The
    final four columns encode language and normalized field lengths.  The
    output is finite float32 and independent of ordering, split, and labels.
    """
    if dimension < 8:
        raise ValueError("dimension must be at least 8")
    rows = []
    hashed_dim = dimension - 4
    for case in cases:
        _validate_case(case)
        text = " ".join([case["problem"], case["contradiction"]["improves"], case["contradiction"]["worsens"], *case["conditions"], *case["constraints"]])
        row = np.zeros(dimension, dtype=np.float32)
        for token in _tokens(text):
            bucket = _hash_bucket(token, hashed_dim)
            row[bucket] += 1.0
        norm = max(1.0, float(sum(row[:hashed_dim])))
        row[:hashed_dim] /= norm
        row[-4:] = (1.0 if case["language"] == "en" else 0.0, min(len(_tokens(case["problem"])) / 32.0, 1.0), min(len(case["conditions"]) / 8.0, 1.0), min(len(case["constraints"]) / 8.0, 1.0))
        rows.append(row)
    return np.asarray(rows, dtype=np.float32).reshape((-1, dimension))


def principle_targets(cases: Iterable[Mapping[str, Any]], classes: int = 40) -> np.ndarray:
    """Return multi-hot principle targets as deterministic numeric vectors."""
    if classes < 40:
        raise ValueError("classes must include the 40 classical principles")
    rows = []
    for case in cases:
        _validate_case(case)
        row = np.zeros(classes, dtype=np.float32)
        row[np.asarray(case["expected_principle_ids"], dtype=np.int64) - 1] = 1.0
        rows.append(row)
    return np.asarray(rows, dtype=np.float32).reshape((-1, classes))


def build_triz_dataset(path: str | pathlib.Path, dimension: int = 32) -> dict[str, Any]:
    """Load, split, and vectorize in one call."""
    cases = load_triz_cases(path)
    splits = split_cases(cases)
    return {name: {"cases": part, "features": vectorize_cases(part, dimension), "targets": principle_targets(part)} for name, part in splits.items()}
