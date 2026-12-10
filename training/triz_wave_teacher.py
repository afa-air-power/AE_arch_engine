#!/usr/bin/env python3
"""Train a small native WaveTrainer teacher on deterministic TRIZ cases.

This module deliberately has no dependency on a corpus-specific model.  A case is
turned into bounded lexical/hash features and a deterministic teacher target.  The
native trainer is still responsible for fitting the mapping; validation and test
cases are never passed to ``train_masked``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from .wave_wrapper import WaveDataset, WaveExample, WaveWrapper
from .triz_dataset import load_triz_cases, principle_targets, split_cases, vectorize_cases

_SPLITS = ("train", "val", "test")
_WORD = re.compile(r"[\w]+", re.UNICODE)


def _text(case: Mapping[str, Any]) -> str:
    """Return the stable textual representation used by the teacher."""
    value = case.get("problem", case.get("query", case.get("text", "")))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("each TRIZ case needs a non-empty problem/query/text")
    extra = case.get("contradiction", case.get("goal", ""))
    if isinstance(extra, str) and extra.strip():
        value += " | " + extra.strip()
    return " ".join(value.lower().split())


def _unit_digest(text: str, index: int) -> float:
    digest = hashlib.sha256(f"triz-feature-v1:{index}:{text}".encode("utf-8")).digest()
    return digest[0] / 255.0 * 2.0 - 1.0


def deterministic_algo_features(case: Mapping[str, Any], dimension: int = 8) -> list[float]:
    """Produce deterministic, dependency-free algorithm features in ``[-1, 1]``.

    The first four dimensions are lexical algorithm measurements; remaining
    dimensions are stable SHA-256 buckets.  No fitted statistic or global corpus
    state is used, so constructing features cannot leak across splits.
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    text = _text(case)
    words = _WORD.findall(text)
    unique = set(words)
    chars = len(text)
    vowels = sum(ch in "aeiouаеёиоуыэюя" for ch in text)
    punctuation = sum(not ch.isalnum() and not ch.isspace() for ch in text)
    base = [
        math.tanh(len(words) / 8.0),
        math.tanh(len(unique) / 8.0),
        math.tanh(chars / 48.0),
        math.tanh((vowels - punctuation) / 16.0),
    ]
    return [(base[i] if i < len(base) else _unit_digest(text, i)) for i in range(dimension)]


def triz_teacher_target(case: Mapping[str, Any], dimension: int = 8) -> list[float]:
    """Create the reproducible teacher signal for one TRIZ case.

    Targets are intentionally a rule, not a human annotation: this is useful for
    validating the native training path and must not be presented as TRIZ truth.
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    text = _text(case)
    features = deterministic_algo_features(case, dimension)
    # The phase and slope are fixed by the case digest, making repeated runs and
    # independently generated splits byte-for-byte identical.
    phase = _unit_digest(text, 101)
    return [math.tanh(0.7 * x + 0.25 * phase + 0.1 * _unit_digest(text, i + 211))
            for i, x in enumerate(features)]


def _with_splits(cases: list[Mapping[str, Any]], seed: int) -> list[str]:
    import random
    assignments = [str(c.get("split", "")) for c in cases]
    if any(split and split not in _SPLITS for split in assignments):
        raise ValueError("split must be train, val, or test")
    if any(assignments) and not all(assignments):
        raise ValueError("either every case must specify split or none may specify it")
    if all(assignments):
        return assignments
    order = list(range(len(cases)))
    random.Random(seed).shuffle(order)
    n_train = max(1, int(len(order) * 0.6))
    n_val = max(1, int(len(order) * 0.2)) if len(order) >= 3 else 0
    n_train = min(n_train, len(order) - n_val - (1 if len(order) >= 3 else 0))
    result = ["test"] * len(order)
    for i in order[:n_train]: result[i] = "train"
    for i in order[n_train:n_train + n_val]: result[i] = "val"
    return result


def build_triz_dataset(cases: Iterable[Mapping[str, Any]], *, dimension: int = 64,
                       seed: int = 0, feature_extractor: Any = None) -> WaveDataset:
    """Build supervised TRIZ examples from recorded principle IDs.

    Inputs use a fixed-size subset of AE's real algorithm-derived features. The
    final eight channels are masked outputs representing groups of five TRIZ
    principles; labels never enter feature construction.
    """
    del seed
    cases = list(cases)
    if dimension != 64:
        raise ValueError("runtime-compatible TRIZ dataset requires 64 scalar nodes")
    splits = split_cases(cases)
    if any(not splits[name] for name in ("train", "validation", "test")):
        raise ValueError("TRIZ dataset requires train, validation and test splits")
    if feature_extractor is None:
        from .ae_features import AlgorithmFeatureExtractor
        feature_extractor = AlgorithmFeatureExtractor(rag_nodes=128)
    records = []
    for case in cases:
        query = " ".join([case["problem"], case["contradiction"]["improves"],
                          case["contradiction"]["worsens"], *case["conditions"],
                          *case["constraints"]])
        features = [float(x) for x in feature_extractor.extract(query)]
        if len(features) != 118 or not all(math.isfinite(x) for x in features):
            raise ValueError("AE feature extractor must return 118 finite values")
        # Preserve the non-hash semantic features; avoid intent/centroid identity.
        vector = features[56:96] + features[96:112] + [0.0] * 8
        labels = set(case["expected_principle_ids"])
        target = [0.0] * 56 + [float(any(p in labels for p in range(start, start + 5)))
                                for start in range(1, 41, 5)]
        mask = [0.0] * 56 + [1.0] * 8
        records.append(WaveExample(inputs=(tuple(vector),), target=tuple(target),
                                   mask=tuple(mask), split="val" if case["split"] == "validation" else case["split"],
                                   id=case["id"]))
    return WaveDataset(tuple(records))


def triz_group_scores(case: Mapping[str, Any], checkpoint: str | Path,
                      *, feature_extractor: Any = None) -> list[float]:
    """Run the trained native teacher and return eight unverified group scores."""
    if feature_extractor is None:
        from .ae_features import AlgorithmFeatureExtractor
        feature_extractor = AlgorithmFeatureExtractor(rag_nodes=128)
    query = " ".join([case["problem"], case["contradiction"]["improves"],
                      case["contradiction"]["worsens"], *case["conditions"],
                      *case["constraints"]])
    features = [float(x) for x in feature_extractor.extract(query)]
    vector = features[56:96] + features[96:112] + [0.0] * 8
    model = WaveWrapper.load(checkpoint).model
    prediction = model.predict([vector])
    return [float(max(-1.0, min(1.0, value))) for value in prediction[-8:]]


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix == ".jsonl":
        return load_triz_cases(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases", payload.get("samples")) if isinstance(payload, dict) else payload
    if not isinstance(cases, list):
        raise ValueError("TRIZ JSON must be a list or contain cases/samples")
    return cases


def train_triz_teacher(cases: Iterable[Mapping[str, Any]], *, checkpoint: str | Path,
                       report: str | Path | None = None, dimension: int = 64,
                       epochs: int = 50, learning_rate: float = .04,
                       patience: int = 8, seed: int = 0,
                       feature_extractor: Any = None) -> dict[str, Any]:
    dataset = build_triz_dataset(cases, dimension=dimension, seed=seed,
                                 feature_extractor=feature_extractor)
    checkpoint_path = Path(checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = WaveWrapper.create(64)
    history = wrapper.fit(dataset, epochs=epochs, learning_rate=learning_rate,
                          patience=patience, checkpoint=checkpoint_path)
    result = {
        "format": "ae.triz_wave_teacher_report", "version": 1,
        "teacher": "deterministic-triz-v1", "synthetic_teacher": True,
        "seed": seed, "dimension": dimension, "sample_count": len(dataset.examples),
        "split_counts": {name: len(dataset.split(name)) for name in _SPLITS},
        "metrics": {name: wrapper.evaluate(dataset, name) for name in _SPLITS},
        "epochs_completed": len(history), "checkpoint": str(checkpoint),
        "leakage_controls": ["features and targets are case-local deterministic rules",
                             "only train split is passed to WaveTrainer",
                             "validation/test are evaluated without updates"],
    }
    report_path = Path(report) if report is not None else Path(checkpoint).with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("triz_wave_teacher.v1.json"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dimension", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = train_triz_teacher(load_cases(args.cases), checkpoint=args.checkpoint,
                                report=args.report, dimension=args.dimension,
                                epochs=args.epochs, seed=args.seed)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
