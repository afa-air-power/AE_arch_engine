"""Run the small RU/EN offline corpus against the real AE engine.

The expected values are executable invariants of the AE output contract, not
answers to factual questions.  No network client is created by this module.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bindings.ae_composition import AEAgent
from bindings.ae_engine import AEArchEngine
from training.evaluate_agents import EvaluationReport, evaluate_cases, load_jsonl

CORPUS = Path(__file__).with_name("ae_offline_corpus.jsonl")


def _invariant_compare(actual: Any, expected: Any) -> bool:
    """Check only stable, observable engine invariants, never factual QA."""
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return False
    expected_engine = expected.get("engine", expected)
    if not isinstance(expected_engine, dict):
        return False
    path = actual.get("optimal_path", [])
    path_ok = bool(path) and path[0] == expected_engine["path_starts_at"]
    path_ok = path_ok and path[-1] == expected_engine["path_ends_at"]
    flow_ok = actual.get("path_bottleneck", 0) <= actual.get("max_flow", -1)
    return (
        actual.get("matched_morphemes", 0) >= expected_engine["min_matched_morphemes"]
        and bool(int(actual.get("morpheme_mask_hex", "0"), 16)) == expected_engine["mask_nonzero"]
        and path_ok
        and (flow_ok if expected_engine["bottleneck_leq_flow"] else True)
        and actual.get("nl_consistent") is expected_engine["nl_consistent"]
    )


def validate_manual_qa(cases: list[Any]) -> list[str]:
    """Validate annotation presence; these fields are not engine accuracy labels."""
    errors = []
    for case in cases:
        qa = case.expected.get("qa") if isinstance(case.expected, dict) else None
        if not isinstance(qa, dict) or qa.get("language") not in {"ru", "en"}:
            errors.append(f"{case.id}: missing qa.language")
        if not isinstance(qa, dict) or not qa.get("topics") or not isinstance(qa.get("expected_answer"), str):
            errors.append(f"{case.id}: incomplete manual QA annotation")
    return errors


def run(*, rag_nodes: int = 128, corpus: Path = CORPUS) -> EvaluationReport:
    cases = load_jsonl(corpus)
    annotation_errors = validate_manual_qa(cases)
    if annotation_errors:
        raise ValueError("Invalid manual QA annotations: " + "; ".join(annotation_errors))
    # AEAgent marks this result as verified only within the explicit engine
    # output/trace scope; it does not claim factual correctness.
    with AEArchEngine(rag_nodes=rag_nodes) as engine:
        return evaluate_cases(
            AEAgent(engine), cases, comparator=_invariant_compare
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rag-nodes", type=int, default=128)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = run(rag_nodes=args.rag_nodes, corpus=args.corpus)
    if args.output:
        report.write_json(args.output)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.aggregate["errors"] == 0 and report.aggregate["passed"] == report.aggregate["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
