import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "bindings"))

from ae_composition import (  # noqa: E402
    AEAgent,
    AgentGraph,
    AgentResult,
    FunctionAgent,
    LLMAgent,
    OpenAICompatibleClient,
    ReasoningAgent,
)
from reasoning_design import Condition, Contradiction, DesignProblem


def test_dag_multiple_inputs_and_errors():
    graph = AgentGraph()
    graph.add_node("left", FunctionAgent(lambda i: i["value"] + 1))
    graph.add_node("right", FunctionAgent(lambda i: i["value"] * 2))
    graph.add_node("join", FunctionAgent(lambda i: i["left"] + i["right"]))
    graph.connect("left", "join").connect("right", "join")
    result = graph.run({"value": 3})
    assert result["join"].ok and result["join"].value == 10

    failing = AgentGraph().add_node("bad", FunctionAgent(lambda _: 1 / 0))
    failing.add_node("after", FunctionAgent(lambda i: i["bad"]))
    failing.connect("bad", "after")
    result = failing.run()
    assert not result["bad"].ok
    assert result["after"].ok and "error" in result["after"].value


def test_cycle_rejected_and_llm_unverified():
    graph = AgentGraph().add_node("a", FunctionAgent(lambda _: 1)).add_node("b", FunctionAgent(lambda _: 2))
    graph.connect("a", "b")
    try:
        graph.connect("b", "a")
        assert False, "cycle must be rejected"
    except ValueError:
        pass

    class FakeClient:
        def complete(self, messages, **options):
            assert messages[-1]["role"] == "user"
            return "answer"

    result = LLMAgent(FakeClient()).run({"input": "question"})
    assert result.ok and result.value == "answer"
    assert result.metadata["verified"] is False


def test_ae_inference_is_not_factually_verified():
    class FakeEngine:
        def infer(self, query, target_hint):
            return {"nl_text": "unverified"}

    result = AEAgent(engine=FakeEngine()).run({"query": "test"})
    assert result.ok
    assert result.metadata["verified"] is False
    assert result.to_response().status == "unverified"


def test_reasoning_agent_is_opt_in_and_unverified():
    problem = DesignProblem("Improve speed", Contradiction("speed", "memory"),
                            conditions=(Condition.DEMAND_VARIES,))
    disabled = ReasoningAgent().run({"design_problem": problem})
    assert disabled.ok and disabled.value["analysis"]["hypotheses"] == ()
    graph = AgentGraph().add_node("reasoning", ReasoningAgent(enabled=True))
    result = graph.run({"design_problem": problem})["reasoning"]
    assert result.ok and len(result.value["analysis"]["hypotheses"]) == 1
    assert result.metadata["verified"] is False
    assert result.to_response().status == "unverified"
    assert '"hypothesis"' in result.to_response().to_json()
    assert not ReasoningAgent(enabled=True).run({}).ok


def test_openai_compatible_payload_without_network(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(request.data)
        captured["auth"] = request.headers.get("Authorization")
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleClient("http://test/v1", "test-model", "secret", timeout=2)
    assert client.complete([{"role": "user", "content": "hi"}], temperature=0) == "ok"
    assert captured["url"].endswith("/chat/completions")
    assert captured["body"]["model"] == "test-model"
    assert captured["auth"] == "Bearer secret"
    assert captured["timeout"] == 2
