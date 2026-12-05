"""Offline evaluation harness for AE, LLM and :class:`AgentGraph` agents.

The harness deliberately has no network side effects.  Pass a real LLM client
explicitly when that is desired; the command line interface uses
``FakeLLMClient`` by default.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping, Protocol

try:
    from ae_composition import Agent, AgentGraph, AgentResult, AEAgent, LLMAgent
except ImportError:  # package/source-tree compatible import
    from bindings.ae_composition import Agent, AgentGraph, AgentResult, AEAgent, LLMAgent


class CompletionClient(Protocol):
    def complete(self, messages: list[dict[str, str]], **options: Any) -> str: ...


class FakeLLMClient:
    """Deterministic injectable client for tests and offline evaluation.

    ``responses`` may map complete user prompts to strings, or be a callable.
    Missing prompts return ``default`` (the user prompt when it is ``None``).
    """

    def __init__(self, responses: Mapping[str, str] | Callable[[str], str] | None = None,
                 default: str | None = None):
        self.responses = responses or {}
        self.default = default
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], **options: Any) -> str:
        self.calls.append(messages)
        prompt = messages[-1]["content"]
        if callable(self.responses):
            return str(self.responses(prompt))
        if prompt in self.responses:
            return str(self.responses[prompt])
        return prompt if self.default is None else self.default


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    query: Any
    expected: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class CaseResult:
    id: str
    status: str
    latency_ms: float
    actual: Any = None
    expected: Any = None
    success: bool = False
    verified: bool = False
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationReport:
    cases: list[CaseResult]
    aggregate: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"cases": [asdict(case) for case in self.cases], "aggregate": self.aggregate}

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n")


def load_jsonl(path: str | Path) -> list[EvaluationCase]:
    """Load query records: ``id``, ``query`` (or ``input``/``text``), ``expected``."""
    cases: list[EvaluationCase] = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        if "query" in record:
            query = record["query"]
        elif "input" in record:
            query = record["input"]
        elif "text" in record:
            query = record["text"]
        else:
            raise ValueError(f"{path}:{number}: missing query/input/text")
        cases.append(EvaluationCase(str(record.get("id", number)), query,
                                    record.get("expected"), record.get("metadata", {})))
    return cases


def _same(actual: Any, expected: Any) -> bool:
    if isinstance(actual, str) and isinstance(expected, str):
        return " ".join(actual.split()).casefold() == " ".join(expected.split()).casefold()
    return actual == expected


def _as_agent_result(value: Any) -> AgentResult:
    """Normalize AgentResult across source-tree and installed-module imports."""
    if isinstance(value, AgentResult):
        return value
    # ``ae_composition`` can be imported both as a top-level module and as
    # ``bindings.ae_composition``; avoid nesting an equivalent result merely
    # because Python assigned it a different class identity.
    if all(hasattr(value, attr) for attr in ("ok", "value", "error", "metadata")):
        return AgentResult(bool(value.ok), value.value, value.error, value.metadata)
    return AgentResult.success(value)


def _result_from_output(output: Any, output_node: str | None) -> AgentResult:
    if isinstance(output, dict) and output_node is not None:
        return _as_agent_result(output.get(output_node))
    return _as_agent_result(output)


def evaluate_cases(agent: Any, cases: Iterable[EvaluationCase], *, output_node: str | None = None,
                   comparator: Callable[[Any, Any], bool] = _same) -> EvaluationReport:
    """Evaluate an Agent, AgentGraph, or callable and return machine-readable metrics."""
    results: list[CaseResult] = []
    for case in cases:
        started = time.perf_counter()
        try:
            inputs = case.query if isinstance(case.query, Mapping) else {"query": case.query, "input": case.query}
            output = agent.run(inputs) if hasattr(agent, "run") else agent(inputs)
            result = _result_from_output(output, output_node)
            actual = result.value if result.ok else None
            verified = bool(result.metadata.get("verified", False))
            success = bool(result.ok and comparator(actual, case.expected))
            status = "passed" if success else ("error" if not result.ok else "failed")
            error = result.error
            metadata = dict(result.metadata)
        except Exception as exc:  # one broken case must not hide the rest
            actual, verified, success = None, False, False
            status, error, metadata = "error", f"{type(exc).__name__}: {exc}", {}
        results.append(CaseResult(case.id, status, (time.perf_counter() - started) * 1000,
                                  actual, case.expected, success, verified, error, metadata))
    total = len(results)
    passed = sum(r.success for r in results)
    executed = sum(r.status != "error" for r in results)
    verified = sum(r.verified for r in results)
    aggregate = {
        "total": total,
        "passed": passed,
        "errors": total - executed,
        "accuracy": passed / total if total else 0.0,
        "coverage": executed / total if total else 0.0,
        "verification_rate": verified / total if total else 0.0,
        "verified_cases": verified,
        "latency_ms": {
            "mean": sum(r.latency_ms for r in results) / total if total else 0.0,
            "max": max((r.latency_ms for r in results), default=0.0),
        },
    }
    return EvaluationReport(results, aggregate)


def make_agent(kind: str, *, client: CompletionClient | None = None) -> Agent:
    """Construct a standard agent without enabling network access by accident."""
    if kind == "llm":
        return LLMAgent(client or FakeLLMClient())
    if kind == "ae":
        return AEAgent()
    raise ValueError(f"unknown agent kind: {kind}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path, help="JSONL query/expected file")
    parser.add_argument("--agent", choices=("llm", "ae"), default="llm")
    parser.add_argument("--output", type=Path, help="JSON report destination")
    args = parser.parse_args(argv)
    report = evaluate_cases(make_agent(args.agent), load_jsonl(args.queries))
    if args.output:
        report.write_json(args.output)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.aggregate["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
