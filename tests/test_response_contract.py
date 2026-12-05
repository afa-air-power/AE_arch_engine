import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "bindings"))

from ae_composition import AgentResult  # noqa: E402
from response_contract import (  # noqa: E402
    AgentResponse,
    Metrics,
    Provenance,
    Response,
    adapt_agent_result,
    response_from_ae_output,
    response_from_graph,
    validate_response,
)


def test_agent_result_adapter_and_json_round_trip():
    result = AgentResult.success({"trace": [1]}, agent="ae", verified=True,
                                 verification_scope="AE engine output/trace only")
    response = result.to_response(latency_ms=1.25)
    assert response.status == "verified"
    assert response.provenance.source == "ae"
    assert response.metrics.latency_ms == 1.25
    assert Response.from_json(response.to_json()).to_dict() == response.to_dict()


def test_llm_can_never_be_verified_by_adapter():
    result = AgentResult.success("generated", agent="llm", verified=True,
                                 verification_scope="claimed by caller")
    adapted = adapt_agent_result(result)
    assert adapted.status == "unverified"


def test_error_fallback_graph_and_validation():
    error = adapt_agent_result(AgentResult.failure("boom", agent="worker"))
    assert error.status == "error"
    fallback = adapt_agent_result(AgentResult.success("backup", agent="cache",
                                                      verification_status="fallback"))
    assert fallback.status == "fallback"
    graph = response_from_graph({"worker": AgentResult.failure("boom", agent="worker"),
                                 "cache": AgentResult.success("backup", agent="cache",
                                                               verification_status="fallback")}, "cache")
    assert graph.status == "fallback" and graph.agent_results["worker"].status == "error"
    bad = Response("verified", provenance=Provenance("llm", "not proof"), metrics=Metrics())
    try:
        validate_response(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("LLM provenance must not validate as verified")


def test_raw_ae_output_is_not_implicitly_verified():
    response = response_from_ae_output({"value": 1})
    assert response.status == "unverified"
    assert json.loads(response.to_json())["provenance"]["source"] == "ae"
