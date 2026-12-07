#!/usr/bin/env python3
"""Reproducible text -> text example for the pybind pipeline API.

The only pipeline entry point used here is ``infer_with_control``.  The
extension is deliberately imported at runtime so this script also documents
how to run against an out-of-tree CMake build.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _load_binding(build_dir: str | None) -> Any:
    """Load the native module from PYTHONPATH or a CMake build directory."""
    candidates = []
    if build_dir:
        candidates.append(Path(build_dir))
    candidates.extend(
        Path(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p
    )
    candidates.extend((Path("build"), Path("build-cmake")))
    for candidate in candidates:
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        try:
            import ae_mind_pybind as ae  # type: ignore

            return ae
        except ImportError:
            continue
    raise SystemExit(
        "ae_mind_pybind is not available; build with "
        "-DAE_BUILD_PYBIND11=ON and pass --build-dir (or set PYTHONPATH)."
    )


def run(
    query: str,
    *,
    build_dir: str | None = None,
    rag_nodes: int = 128,
    rag_avg_degree: int = 6,
    rag_target_hint: int = -1,
    dinitz_budget: int = -1,
    dinitz_threshold: int = -1,
    thought_root: int = -1,
    time_ray_window: int = -1,
    async_time_ray: bool = False,
) -> dict[str, Any]:
    """Run one request with a default-safe, request-local ControlContext."""
    ae = _load_binding(build_dir)
    context = ae.ControlContext()
    context.rag_target_hint = rag_target_hint
    context.dinitz_budget = dinitz_budget
    context.dinitz_threshold = dinitz_threshold
    context.thought_root = thought_root
    context.time_ray_window = time_ray_window

    pipeline = ae.AEEnginePipeline(rag_nodes, rag_avg_degree)
    result = pipeline.infer_with_control(query, context, async_time_ray)
    decision = result.wave_control_decision
    feedback = result.wave_control_feedback
    return {
        "query": query,
        "context": {
            "version": context.version,
            "rag_target_hint": context.rag_target_hint,
            "dinitz_budget": context.dinitz_budget,
            "dinitz_threshold": context.dinitz_threshold,
            "thought_root": context.thought_root,
            "time_ray_window": context.time_ray_window,
        },
        "pipeline": {
            "matched_morphemes": result.matched_morphemes,
            "max_flow": result.max_flow,
            "wave_enabled": result.wave_trace.enabled,
            "wave_ticks": len(result.wave_trace.ticks),
        },
        "wave_control": {
            "accepted": decision.accepted,
            "reason": decision.reason,
            "feedback_accepted": feedback.accepted,
            "feedback_rejected": feedback.rejected,
            "feedback_activity": feedback.activity,
            "feedback_stage": feedback.stage,
            "tokens": [
                {
                    "action": str(token.action),
                    "applied": token.applied,
                    "requested": token.requested,
                    "observed": token.observed,
                    "metric": token.metric,
                    "reason": token.reason,
                }
                for token in feedback.tokens
            ],
        },
        "ast": result.ast.ast_text,
        "natural_language": {
            "text": result.natural_language.text,
            "consistent": result.natural_language.consistent,
            "feedback": result.natural_language.feedback,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="граф знаний")
    parser.add_argument("--build-dir", help="CMake directory containing ae_mind_pybind")
    parser.add_argument("--rag-nodes", type=int, default=128)
    parser.add_argument("--rag-avg-degree", type=int, default=6)
    parser.add_argument("--rag-target-hint", type=int, default=-1)
    parser.add_argument("--dinitz-budget", type=int, default=-1)
    parser.add_argument("--dinitz-threshold", type=int, default=-1)
    parser.add_argument("--thought-root", type=int, default=-1)
    parser.add_argument("--time-ray-window", type=int, default=-1)
    parser.add_argument("--async-time-ray", action="store_true")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    output = run(
        args.query,
        build_dir=args.build_dir,
        rag_nodes=args.rag_nodes,
        rag_avg_degree=args.rag_avg_degree,
        rag_target_hint=args.rag_target_hint,
        dinitz_budget=args.dinitz_budget,
        dinitz_threshold=args.dinitz_threshold,
        thought_root=args.thought_root,
        time_ray_window=args.time_ray_window,
        async_time_ray=args.async_time_ray,
    )
    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print(f"query: {output['query']}")
        print(f"ControlContext: {output['context']}")
        print(f"pipeline: {output['pipeline']}")
        print(f"wave control feedback: {output['wave_control']}")
        print(f"AST: {output['ast']}")
        print(f"NL: {output['natural_language']['text']}")


if __name__ == "__main__":
    main()
