#!/usr/bin/env python3
"""Prepare a standalone science proxy, not an AE runtime training dataset.

One 64-wide input tick and hashed weak topic targets are not runtime inputs
or targets. AE runtime injects node 0 on the first tick and uses three ticks.
Held-out targets are masked and require independently supplied evaluation
labels before training/evaluation with WaveWrapper. Text extraction requires
an explicit rights assertion and accepted record licenses.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WIDTH = 64
SPLITS = ("train", "val", "test")
MAX_LINE_BYTES = 2_000_000
MAX_DOCUMENTS = 100_000
LICENSES = frozenset({'cc0-1.0', 'cc-by-4.0', 'cc-by-3.0', 'cc-by-sa-4.0', 'cc-by-sa-3.0', 'public-domain'})


def normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def split_for(group: str, seed: str = "wave-science-v1") -> str:
    digest = hashlib.sha256(json.dumps([seed, group], separators=(",", ":")).encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10000
    return "train" if bucket < 8000 else "val" if bucket < 9000 else "test"


def _hash_bin(value: str, width: int = WIDTH) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "big") % width


def _finite(values: list[float]) -> list[float]:
    return [float(x) if math.isfinite(float(x)) else 0.0 for x in values]


def fallback_features(text: str) -> list[float]:
    """Return fixed parser-like lexical and structural features without fitting."""
    text = normalized_text(text)
    tokens = re.findall(r"[^\W_]+", text, flags=re.UNICODE)
    out = [0.0] * WIDTH
    for token in tokens:
        out[_hash_bin("token:" + token)] += 1.0
    for token in set(tokens):
        out[_hash_bin("shape:" + ("n" if token.isdigit() else "w"))] += 0.25
    sentences = [part for part in re.split(r"[.!?]+", text) if part.strip()]
    values = (len(tokens), len(set(tokens)), len(sentences), len(text),
              sum(ch.isdigit() for ch in text), sum(ch in "-+/=" for ch in text))
    for index, value in enumerate(values):
        out[index] += math.log1p(value)
    norm = max(1.0, math.sqrt(sum(value * value for value in out)))
    return _finite([math.tanh(value / norm) for value in out])


class _FeatureProvider:
    def __init__(self) -> None:
        self.mode = "fallback"
        self.extractor = None
        try:
            from training.ae_features import AlgorithmFeatureExtractor
            self.extractor = AlgorithmFeatureExtractor()
            self.mode = "ae_pybind"
        except Exception:  # optional native dependency; fallback is intentional
            self.extractor = None

    def __call__(self, text: str) -> list[float]:
        if self.extractor is None:
            return fallback_features(text)
        try:
            raw = _finite([float(x) for x in self.extractor.extract(text)])
            if not raw:
                return fallback_features(text)
            # Deterministic mean pooling maps the native vector to Wave's width.
            result = []
            for index in range(WIDTH):
                start = index * len(raw) // WIDTH
                end = max(start + 1, (index + 1) * len(raw) // WIDTH)
                result.append(sum(raw[start:end]) / (end - start))
            return _finite([math.tanh(x) for x in result])
        except Exception:
            return fallback_features(text)


def _validate(document: Any, line: int) -> dict[str, Any]:
    if not isinstance(document, dict):
        raise ValueError(f"line {line}: document must be an object")
    for key in ("id", "license"):
        if not isinstance(document.get(key), str) or not document[key].strip():
            raise ValueError(f"line {line}: {key} must be a nonempty string")
    for key in ("title", "abstract"):
        if not isinstance(document.get(key), str):
            raise ValueError(f"line {line}: {key} must be a string")
    topics = document.get("topics")
    if not isinstance(topics, list) or any(not isinstance(x, str) or not x.strip() for x in topics):
        raise ValueError(f"line {line}: topics must be a list of nonempty strings")
    if not isinstance(document.get("provenance"), (dict, list, str, type(None))):
        raise ValueError(f"line {line}: provenance must be JSON metadata")
    result = dict(document)
    result["id"] = document["id"].strip()
    result["license"] = document["license"].strip().lower()
    result["topics"] = sorted({normalized_text(x) for x in topics if normalized_text(x)})
    return result


def _group(document: dict[str, Any]) -> str:
    provenance = document.get("provenance")
    if isinstance(provenance, dict):
        for key in ("document_group", "group", "work_id", "family"):
            value = provenance.get(key)
            if isinstance(value, str) and value.strip():
                return "explicit:" + value.strip()
    # An id is the conservative fallback: related records must opt into a group.
    return "document:" + document["id"]


def _topic_target(topics: list[str]) -> list[float]:
    target = [0.0] * WIDTH
    for topic in topics:
        target[_hash_bin("topic:" + topic)] = 1.0
    return target


def prepare(input_path: str | Path, output_dir: str | Path, *, seed: str = "wave-science-v1",
            text_rights_verified: bool = False, allow_unverified_license: bool = False) -> dict[str, Any]:
    if not text_rights_verified:
        raise ValueError("text extraction requires --text-rights-verified")
    input_path, output_dir = Path(input_path), Path(output_dir)
    if any((output_dir / name).resolve() == input_path.resolve() for name in ("samples.jsonl", "metadata.json")):
        raise ValueError("input must not be an output file")
    documents: dict[str, dict[str, Any]] = {}
    input_hash = hashlib.sha256()
    duplicate_ids = 0
    with input_path.open("rb") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            input_hash.update(raw_line)
            if len(raw_line) > MAX_LINE_BYTES:
                raise ValueError(f"line {line_number}: input line too large")
            try:
                document = _validate(json.loads(raw_line), line_number)
            except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as exc:
                raise ValueError(str(exc)) from exc
            ident = document["id"]
            if ident in documents:
                if documents[ident] != document:
                    raise ValueError(f"line {line_number}: conflicting duplicate id {ident!r}")
                duplicate_ids += 1
            else:
                documents[ident] = document
            if len(documents) > MAX_DOCUMENTS:
                raise ValueError("document limit exceeded")

    rejected = Counter(doc["license"] for doc in documents.values() if doc["license"] not in LICENSES)
    accepted = [doc for doc in documents.values() if doc["license"] in LICENSES]
    if allow_unverified_license:
        accepted.extend(doc for doc in documents.values() if doc["license"] not in LICENSES)
    if not accepted:
        raise ValueError("no documents have an accepted license")
    provider = _FeatureProvider()
    samples = []
    groups: dict[str, str] = {}
    for document in sorted(accepted, key=lambda value: value["id"]):
        group = _group(document)
        split = groups.setdefault(group, split_for(group, seed))
        text = document["title"] + "\n" + document["abstract"]
        target = _topic_target(document["topics"]) if split == "train" else [0.0] * WIDTH
        mask = [1.0] * WIDTH if split == "train" else [0.0] * WIDTH
        samples.append({
            "id": document["id"], "split": split, "inputs": [provider(text)],
            "target": target, "mask": mask, "label_status": "weak_metadata_topics" if split == "train" else "held_out_masked",
            "label_kind": "weak/heuristic", "weak_topics": document["topics"] if split == "train" else [],
            "provenance": {"source": document.get("source"), "license": document["license"],
                           "record_provenance": document.get("provenance"), "document_group": group},
        })

    if not samples:
        raise ValueError("input contains no documents")
    metadata = {
        "format": "science-standalone-proxy-v1", "schema_version": 1, "input_sha256": input_hash.hexdigest(),
        "dataset_role": "standalone_proxy_not_ae_runtime", "runtime_compatibility": {
            "compatible_with_wave_wrapper_shape_only": True, "runtime_ready": False,
            "reason": "hashed 64-wide proxy is not AE runtime input; runtime injects node0 on first tick and uses 3 ticks"
        }, "seed": seed, "width": WIDTH, "feature_mode": provider.mode,
        "features": {"source": provider.mode, "fit": "none", "finite": True, "input_ticks": 1},
        "label_policy": {"kind": "weak/heuristic_metadata", "source": "input topics", "human_verified": False,
                         "teacher_targets": False, "held_out": "targets zeroed and masks zeroed for val/test"},
        "training_policy": {"ready_for_train_or_eval": False, "reason": "held-out masks are all zero; independent labels required",
                             "requires_independent_labels": True},
        "split_policy": {"method": "sha256 group 80/10/10", "group_key": "provenance document_group/group/work_id/family, else id",
                         "no_group_cross_split": True},
        "provenance_policy": "source, license and original provenance copied to every sample",
        "input_documents": len(documents), "accepted_documents": len(accepted),
        "unverified_license_override": allow_unverified_license,
        "unverified_license_counts": dict(sorted(rejected.items())),
        "rejected_license_counts": {} if allow_unverified_license else dict(sorted(rejected.items())),
        "duplicate_ids": duplicate_ids, "split_counts": {split: sum(row["split"] == split for row in samples) for split in SPLITS},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("samples.jsonl", "metadata.json"):
        if (output_dir / name).exists():
            raise FileExistsError(f"refusing to overwrite {output_dir / name}")
    with (output_dir / "samples.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    with (output_dir / "metadata.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return metadata


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", default="wave-science-v1")
    parser.add_argument("--text-rights-verified", action="store_true", help="assert rights to process title and abstract")
    parser.add_argument("--allow-unverified-license", action="store_true", help="research-only override; preserves license uncertainty")
    args = parser.parse_args(argv)
    try:
        result = prepare(args.input, args.output_dir, seed=args.seed,
                         text_rights_verified=args.text_rights_verified,
                         allow_unverified_license=args.allow_unverified_license)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["split_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
