#!/usr/bin/env python3
"""Collect observable AE runtime signals for a science JSONL corpus.

This records actual pipeline outputs and weak metadata topics separately. New
builds expose the request-local wave trace (per-tick node values, reader
context, edge activity and the context command). Older builds only expose the
intent vector and aggregate wave temperature, so the trace is optional and the
manifest records whether it was observed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "__dict__"):
        return {name: _jsonable(item) for name, item in vars(value).items()}
    return str(value)


def _trace_payload(trace: Any) -> dict[str, Any] | None:
    """Convert an enabled pybind WaveTrace into plain JSON; keep older builds working."""
    if trace is None or not bool(getattr(trace, "enabled", False)):
        return None
    ticks = []
    for tick in trace.ticks:
        ticks.append({
            "temperature": float(tick.temperature),
            "active_nodes": int(tick.active_nodes),
            "mean_abs_state": float(tick.mean_abs_state),
            "node_values": [float(value) for value in tick.node_values],
            "context": [float(value) for value in tick.context],
            "edges": [
                {
                    "source": int(edge.source),
                    "destination": int(edge.destination),
                    "weight": float(edge.weight),
                    "activity": float(edge.activity),
                    "feedback": bool(edge.feedback),
                }
                for edge in tick.edges
            ],
        })
    command = trace.context_command
    return {
        "enabled": True,
        "node_count": int(trace.node_count),
        "vector_dimension": int(trace.vector_dimension),
        "ticks": ticks,
        "final_node_values": [float(value) for value in trace.final_node_values],
        "final_context": [float(value) for value in trace.final_context],
        "context_command": {
            "requested_root": int(command.requested_root),
            "spawn_parent": int(command.spawn_parent),
            "spawn_strength": float(command.spawn_strength),
            "graph_shift": float(command.graph_shift),
            "confidence": float(command.confidence),
        },
    }


def _split_for(group: str, seed: str = "science-runtime-v1") -> str:
    key = json.dumps([seed, group], separators=(",", ":")).encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 10000
    return "train" if bucket < 8000 else "val" if bucket < 9000 else "test"


def collect(input_path: str | Path, output_path: str | Path, *, rag_nodes: int = 128,
            rag_avg_degree: int = 6, allow_unverified_license: bool = False) -> dict[str, Any]:
    import ae_mind_pybind as ae

    records = []
    seen: set[str] = set()
    source = Path(input_path)
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        document = json.loads(line)
        ident = document.get("id")
        if not isinstance(ident, str) or not ident or ident in seen:
            continue
        seen.add(ident)
        license_name = str(document.get("license", "unknown")).casefold()
        if not allow_unverified_license and license_name not in {"cc0-1.0", "cc-by-4.0", "cc-by-3.0", "cc-by-sa-4.0", "cc-by-sa-3.0", "public-domain"}:
            continue
        query = " ".join(f"{document.get('title', '')} {document.get('abstract', '')}".split())
        if not query:
            continue
        pipeline = ae.AEEnginePipeline(rag_nodes, rag_avg_degree)
        result = pipeline.infer_with_control(query, ae.ControlContext(), False)
        intent = [float(value) for value in result.intent_vector]
        wave_trace = _trace_payload(getattr(result, "wave_trace", None))
        provenance = document.get("provenance")
        group = provenance.get("document_group") if isinstance(provenance, dict) else None
        group = str(group or ident)
        records.append({
            "id": ident,
            "query": query,
            "weak_topics": [str(topic) for topic in document.get("topics", [])],
            "label_kind": "weak_metadata_topics",
            "split_group": group,
            "split": _split_for(group),
            "runtime_input": {"node": 0, "value": intent[0] if intent else 0.0, "ticks": 3, "width": 64},
            "runtime_observed": {
                "intent_vector": intent,
                "wave_temperature": float(result.wave_temperature),
                "matched_morphemes": int(result.matched_morphemes),
                "centroid_id": int(result.centroid_id),
                "centroid_hops": int(result.centroid_hops),
                "max_flow": int(result.max_flow),
                "path_bottleneck": int(result.path_bottleneck),
                "optimal_path": [int(node) for node in result.optimal_path],
                "latency_us": float(result.latency_us),
                "nl_consistent": bool(result.natural_language.consistent),
                "wave_trace": wave_trace,
            },
            "unobserved_wave_state": (["pending"] if wave_trace is not None else
                                       ["per_tick_node_state", "context", "pending",
                                        "edge_activity", "context_command"]),
            "provenance": {
                "source": document.get("source"), "license": document.get("license"),
                "retrieved_at": document.get("retrieved_at"), "record": provenance,
                "license_override": allow_unverified_license,
            },
        })
    if not records:
        raise ValueError("no usable records after license/text filtering")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    trace_observed = any(record["runtime_observed"]["wave_trace"] is not None
                         for record in records)
    manifest = {"format": "ae-science-runtime-observations-v1", "input_sha256": digest,
                "records": len(records), "rag_nodes": rag_nodes, "rag_avg_degree": rag_avg_degree,
                "labels": "weak_metadata_topics", "human_verified": False,
                "wave_trace": {"final_temperature": True, "per_tick_state": trace_observed,
                               "context": trace_observed, "edge_activity": trace_observed,
                               "context_command": trace_observed}, "samples": records}
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"format": manifest["format"], "records": len(records), "output": str(output),
            "license_override": allow_unverified_license}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rag-nodes", type=int, default=128)
    parser.add_argument("--rag-avg-degree", type=int, default=6)
    parser.add_argument("--allow-unverified-license", action="store_true")
    args = parser.parse_args()
    print(json.dumps(collect(args.input, args.output, rag_nodes=args.rag_nodes,
                             rag_avg_degree=args.rag_avg_degree,
                             allow_unverified_license=args.allow_unverified_license), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
