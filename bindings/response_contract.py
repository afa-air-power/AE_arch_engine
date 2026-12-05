"""Versioned, JSON-compatible responses for AE, LLM and agent graphs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import json
import math
from typing import Any, Mapping

STATUSES = frozenset({"verified", "unverified", "fallback", "error"})


@dataclass
class Provenance:
    source: str
    verification_scope: str | None = None


@dataclass
class Metrics:
    latency_ms: float | None = None


@dataclass
class AgentResponse:
    status: str
    value: Any = None
    error: str | None = None
    provenance: Provenance = field(default_factory=lambda: Provenance("unknown"))
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    status: str
    value: Any = None
    error: str | None = None
    provenance: Provenance = field(default_factory=lambda: Provenance("unknown"))
    agent_results: dict[str, AgentResponse] = field(default_factory=dict)
    metrics: Metrics = field(default_factory=Metrics)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        validate_response(self)
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "Response":
        data = json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {value}")))
        if not isinstance(data, dict):
            raise ValueError("response must be an object")
        try:
            data["provenance"] = Provenance(**data["provenance"])
            data["metrics"] = Metrics(**data["metrics"])
            data["agent_results"] = {
                name: AgentResponse(**{**item, "provenance": Provenance(**item["provenance"])})
                for name, item in data["agent_results"].items()
            }
            response = cls(**data)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid response structure: {exc}") from exc
        validate_response(response)
        return response


def _validate_item(item: Response | AgentResponse) -> None:
    if not isinstance(item.status, str) or item.status not in STATUSES:
        raise ValueError("invalid status")
    if not isinstance(item.provenance, Provenance) or not isinstance(item.provenance.source, str) or not item.provenance.source:
        raise ValueError("provenance source must be a non-empty string")
    if item.provenance.verification_scope is not None and not isinstance(item.provenance.verification_scope, str):
        raise ValueError("verification_scope must be a string or null")
    if item.status == "verified" and (item.provenance.source.casefold() != "ae" or not item.provenance.verification_scope):
        raise ValueError("verified requires AE provenance and a verification scope")
    if item.status == "error":
        if not isinstance(item.error, str) or not item.error:
            raise ValueError("error status requires an error message")
    elif item.error is not None:
        raise ValueError("only error status may contain an error message")


def validate_response(response: Response) -> None:
    if not isinstance(response, Response) or type(response.version) is not int or response.version != 1:
        raise ValueError("unsupported response version")
    _validate_item(response)
    if not isinstance(response.metrics, Metrics):
        raise ValueError("invalid metrics")
    latency = response.metrics.latency_ms
    if latency is not None and (isinstance(latency, bool) or not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0):
        raise ValueError("latency_ms must be finite and non-negative")
    if not isinstance(response.agent_results, dict):
        raise ValueError("agent_results must be an object")
    for name, item in response.agent_results.items():
        if not isinstance(name, str) or not name or not isinstance(item, AgentResponse) or not isinstance(item.metadata, dict):
            raise ValueError("invalid agent result")
        _validate_item(item)
    try:
        json.dumps(asdict(response), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"response is not JSON serializable: {exc}") from exc


def _json_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return value


def adapt_agent_result(result: Any, *, source: str | None = None) -> AgentResponse:
    """Adapt either import identity of AgentResult without changing its API."""
    if not all(hasattr(result, attr) for attr in ("ok", "value", "error", "metadata")):
        raise ValueError("expected AgentResult")
    if type(result.ok) is not bool or not isinstance(result.metadata, Mapping):
        raise ValueError("invalid AgentResult")
    metadata = dict(result.metadata)
    source = source or metadata.get("agent") or "unknown"
    scope = metadata.get("verification_scope")
    if not result.ok:
        status = "error"
    elif metadata.get("verification_status") == "fallback":
        status = "fallback"
    elif source == "ae" and metadata.get("verified") is True and scope:
        status = "verified"
    else:
        status = "unverified"
    item = AgentResponse(status, _json_value(result.value), result.error, Provenance(source, scope), metadata)
    _validate_item(item)
    return item


def response_from_agent_result(result: Any, *, source: str | None = None, latency_ms: float | None = None) -> Response:
    item = adapt_agent_result(result, source=source)
    response = Response(item.status, item.value, item.error, item.provenance, metrics=Metrics(latency_ms))
    validate_response(response)
    return response


def response_from_ae_output(output: Any, *, latency_ms: float | None = None) -> Response:
    """Raw AE output has no verification assertion and remains unverified."""
    response = Response("unverified", _json_value(output), provenance=Provenance("ae"), metrics=Metrics(latency_ms))
    validate_response(response)
    return response


def response_from_graph(results: Mapping[str, Any], output_node: str, *, latency_ms: float | None = None) -> Response:
    if output_node not in results:
        raise ValueError(f"missing output node: {output_node}")
    agents = {name: adapt_agent_result(result) for name, result in results.items()}
    selected = agents[output_node]
    response = Response(selected.status, selected.value, selected.error, selected.provenance, agents, Metrics(latency_ms))
    validate_response(response)
    return response
