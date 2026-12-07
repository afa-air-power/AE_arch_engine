#!/usr/bin/env python3
"""Build runtime-shaped, weakly supervised Wave samples from science abstracts.

This is an experimental proxy: AE supplies the real 16D intent signal and the
runtime's three-tick/64-node input shape, while article topics supply weak
multi-label targets. It is not human-verified factual labeling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

WIDTH = 64
TICKS = 3


def split_for(group: str, seed: str) -> str:
    key = json.dumps([seed, group], separators=(",", ":")).encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 10000
    return "train" if bucket < 8000 else "val" if bucket < 9000 else "test"


def topic_target(topics: list[str]) -> list[float]:
    result = [0.0] * WIDTH
    for topic in topics:
        digest = hashlib.blake2b(("topic:" + topic.casefold()).encode(), digest_size=8).digest()
        result[int.from_bytes(digest, "big") % WIDTH] = 1.0
    return result


def prepare(input_path: str | Path, output_path: str | Path, *, seed: str = "wave-runtime-science-v1") -> dict[str, Any]:
    import ae_mind_pybind as ae

    pipeline = ae.AEEnginePipeline(128, 6)
    records = []
    seen: set[str] = set()
    raw = Path(input_path).read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(raw, 1):
        if not line.strip():
            continue
        document = json.loads(line)
        ident = document.get("id")
        if not isinstance(ident, str) or not ident or ident in seen:
            continue
        seen.add(ident)
        query = " ".join(f"{document.get('title', '')} {document.get('abstract', '')}".split())
        if not query:
            continue
        result = pipeline.infer_with_control(query, ae.ControlContext(), False)
        provenance = document.get("provenance")
        group = provenance.get("document_group") if isinstance(provenance, dict) else None
        group = str(group or ident)
        intent = [float(x) for x in result.intent_vector]
        first = [0.0] * WIDTH
        first[0] = intent[0] if intent else 0.0
        inputs = [first, [0.0] * WIDTH, [0.0] * WIDTH]
        topics = [str(x) for x in document.get("topics", []) if str(x).strip()]
        records.append({
            "id": ident,
            "split": split_for(group, seed),
            "inputs": inputs,
            "target": topic_target(topics),
            "mask": [1.0] * WIDTH,
            "label_status": "weak_metadata_topics",
            "label_kind": "weak/heuristic",
            "topics": topics,
            "source_query": query,
            "provenance": {
                "source": document.get("source"),
                "license": document.get("license"),
                "record_provenance": provenance,
                "document_group": group,
                "ae_runtime": {"rag_nodes": 128, "ticks": TICKS, "width": WIDTH},
            },
        })
    if not records:
        raise ValueError("no usable documents")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    payload = {"samples": records}
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"format": "wave-runtime-science-proxy-v1", "samples": len(records),
            "splits": {name: sum(x["split"] == name for x in records) for name in ("train", "val", "test")},
            "label_kind": "weak/heuristic_metadata", "human_verified": False,
            "runtime_shape": {"nodes": WIDTH, "ticks": TICKS, "dimension": 1},
            "input": str(input_path), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default="wave-runtime-science-v1")
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.output, seed=args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
