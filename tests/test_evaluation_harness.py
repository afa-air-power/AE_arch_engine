import json
from pathlib import Path

from training.evaluate_agents import (
    EvaluationCase,
    FakeLLMClient,
    evaluate_cases,
    load_jsonl,
)
from bindings.ae_composition import AgentGraph, FunctionAgent, LLMAgent


def test_offline_fake_llm_report_metrics():
    client = FakeLLMClient({"one": "один", "two": "wrong"})
    report = evaluate_cases(
        LLMAgent(client),
        [EvaluationCase("a", "one", "один"), EvaluationCase("b", "two", "два")],
    )
    assert [case.status for case in report.cases] == ["passed", "failed"]
    assert report.aggregate["accuracy"] == 0.5
    assert report.aggregate["coverage"] == 1.0
    assert report.aggregate["errors"] == 0
    assert len(client.calls) == 2


def test_graph_output_node_and_error_are_reported():
    graph = AgentGraph()
    graph.add_node("answer", FunctionAgent(lambda inputs: inputs["query"].upper()))
    graph.add_node("broken", FunctionAgent(lambda _: 1 / 0))
    report = evaluate_cases(
        graph,
        [EvaluationCase("ok", "hello", "HELLO"), EvaluationCase("bad", "x", "X")],
        output_node="answer",
    )
    assert report.cases[0].success
    assert report.cases[1].success  # unrelated graph node failure does not hide answer
    assert report.aggregate["coverage"] == 1.0


def test_jsonl_loader_accepts_aliases_and_report_is_json(tmp_path: Path):
    source = tmp_path / "queries.jsonl"
    source.write_text('{"id":"q1","input":"hello","expected":"hello"}\n')
    cases = load_jsonl(source)
    report = evaluate_cases(lambda inputs: inputs["query"], cases)
    destination = tmp_path / "report.json"
    report.write_json(destination)
    data = json.loads(destination.read_text())
    assert data["cases"][0]["id"] == "q1"
    assert data["aggregate"]["passed"] == 1
