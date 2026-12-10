"""Композиция AE и LLM-агентов в направленный ациклический граф.

Модуль использует только стандартную библиотеку Python. LLM-ответы намеренно
помечаются как непроверенные: сетевой клиент не объявляет текст верифицированным.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from typing import Any, Callable, Mapping, Optional
import urllib.error
import urllib.request


@dataclass(frozen=True)
class AgentResult:
    """Явный результат агента (успех или ошибка)."""
    ok: bool
    value: Any = None
    error: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def success(cls, value: Any, **metadata: Any) -> "AgentResult":
        return cls(True, value=value, metadata=metadata)

    @classmethod
    def failure(cls, error: str, **metadata: Any) -> "AgentResult":
        return cls(False, error=str(error), metadata=metadata)

    def to_response(self, *, source: Optional[str] = None, latency_ms: float | None = None) -> Any:
        """Return the opt-in structured response contract representation."""
        try:
            from .response_contract import response_from_agent_result
        except ImportError:
            from response_contract import response_from_agent_result
        return response_from_agent_result(self, source=source, latency_ms=latency_ms)


class Agent:
    """Минимальный протокол агента без зависимости от фреймворков."""
    def run(self, inputs: Mapping[str, Any]) -> AgentResult:
        raise NotImplementedError


class FunctionAgent(Agent):
    """Адаптер обычной функции, удобный для автономных локальных AE-узлов."""
    def __init__(self, function: Callable[[Mapping[str, Any]], Any]):
        self.function = function

    def run(self, inputs: Mapping[str, Any]) -> AgentResult:
        try:
            value = self.function(inputs)
            return value if isinstance(value, AgentResult) else AgentResult.success(value)
        except Exception as exc:  # агент не должен уронить весь граф
            return AgentResult.failure(f"{type(exc).__name__}: {exc}")


class AEAgent(Agent):
    """Адаптер реального ``bindings.ae_engine.AEArchEngine``.

    Передайте существующий engine для контроля жизненного цикла. Если он не
    передан, движок создаётся штатным C ABI-конструктором AEArchEngine.
    """
    def __init__(self, engine: Any = None, target_hint: int = -1):
        if engine is None:
            try:
                from ae_engine import AEArchEngine
            except ImportError:
                from .ae_engine import AEArchEngine
            engine = AEArchEngine()
        self.engine = engine
        self.target_hint = target_hint

    def run(self, inputs: Mapping[str, Any]) -> AgentResult:
        query = inputs.get("query", inputs.get("input", inputs.get("text")))
        if query is None:
            return AgentResult.failure("AE agent requires input key 'query', 'input' or 'text'")
        try:
            out = self.engine.infer(str(query), target_hint=int(inputs.get("target_hint", self.target_hint)))
            value = out.__dict__ if hasattr(out, "__dict__") else out
            return AgentResult.success(value, agent="ae", verified=False,
                                       verification_status="unverified",
                                       verification_note="Successful inference does not verify semantic or factual correctness")
        except Exception as exc:
            return AgentResult.failure(f"AE inference failed: {type(exc).__name__}: {exc}", agent="ae")


class ReasoningAgent(Agent):
    """Opt-in design exploration; caller supplies a structured DesignProblem."""

    def __init__(self, *, enabled: bool = False):
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a bool")
        self.enabled = enabled

    def run(self, inputs: Mapping[str, Any]) -> AgentResult:
        try:
            try:
                from .reasoning_design import analyze
            except ImportError:
                from reasoning_design import analyze
            problem = inputs.get("design_problem")
            analysis = analyze(problem, enabled=self.enabled)
            return AgentResult.success(
                {"problem": asdict(problem), "analysis": asdict(analysis)},
                agent="reasoning", verified=False, verification_status="unverified",
                verification_note="User-provided evidence and generated hypotheses are not verified",
            )
        except (TypeError, ValueError) as exc:
            return AgentResult.failure(f"Reasoning analysis failed: {exc}", agent="reasoning", verified=False)


class OpenAICompatibleClient:
    """Минимальный клиент ``POST /chat/completions`` на urllib."""
    def __init__(self, url: Optional[str] = None, model: Optional[str] = None,
                 api_key: Optional[str] = None, api_key_env: str = "OPENAI_API_KEY",
                 timeout: float = 30.0):
        self.url = url or os.getenv("AE_LLM_URL") or os.getenv("OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1"
        if self.url.rstrip("/").endswith("/chat/completions"):
            self.endpoint = self.url.rstrip("/")
        else:
            self.endpoint = self.url.rstrip("/") + "/chat/completions"
        self.model = model or os.getenv("AE_LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.api_key = api_key if api_key is not None else os.getenv(api_key_env)
        self.timeout = float(timeout)

    def complete(self, messages: list[dict[str, str]], **options: Any) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        payload.update(options)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.endpoint, json.dumps(payload).encode(), headers, "POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc


class LLMAgent(Agent):
    """Автономный LLM-узел. Его результат всегда имеет статус ``unverified``."""
    def __init__(self, client: Optional[OpenAICompatibleClient] = None,
                 system_prompt: str = "Ты помощник. Отвечай кратко и явно отделяй предположения от фактов."):
        self.client = client or OpenAICompatibleClient()
        self.system_prompt = system_prompt

    def run(self, inputs: Mapping[str, Any]) -> AgentResult:
        prompt = inputs.get("prompt", inputs.get("input", inputs.get("text", inputs)))
        try:
            text = self.client.complete([
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": str(prompt)},
            ])
            return AgentResult.success(text, agent="llm", verified=False,
                                       verification_status="unverified",
                                       verification_note="Ответ LLM не является доказательством и не прошёл верификацию")
        except Exception as exc:
            return AgentResult.failure(f"LLM completion failed: {type(exc).__name__}: {exc}", agent="llm")


@dataclass
class _Node:
    agent: Agent
    predecessors: list[str] = field(default_factory=list)


class AgentGraph:
    """DAG-композиция с несколькими входами и явными результатами/ошибками."""
    def __init__(self):
        self._nodes: dict[str, _Node] = {}

    def add_node(self, name: str, agent: Agent) -> "AgentGraph":
        if name in self._nodes:
            raise ValueError(f"Duplicate node: {name}")
        self._nodes[name] = _Node(agent)
        return self

    def connect(self, source: str, target: str) -> "AgentGraph":
        if source not in self._nodes or target not in self._nodes:
            raise KeyError("Both source and target nodes must exist")
        if source == target or self._would_cycle(source, target):
            raise ValueError("Connection must keep graph acyclic")
        if source not in self._nodes[target].predecessors:
            self._nodes[target].predecessors.append(source)
        return self

    def _would_cycle(self, source: str, target: str) -> bool:
        todo = [source]
        seen: set[str] = set()
        while todo:
            node = todo.pop()
            if node == target:
                return True
            if node not in seen:
                seen.add(node)
                todo.extend(self._nodes[node].predecessors)
        return False

    def run(self, inputs: Optional[Mapping[str, Any]] = None) -> dict[str, AgentResult]:
        external = dict(inputs or {})
        pending = set(self._nodes)
        results: dict[str, AgentResult] = {}
        while pending:
            ready = [n for n in pending if all(p in results for p in self._nodes[n].predecessors)]
            if not ready:
                raise RuntimeError("Graph is cyclic or has unresolved dependencies")
            for name in ready:
                node = self._nodes[name]
                node_inputs: dict[str, Any] = dict(external)
                for predecessor in node.predecessors:
                    result = results[predecessor]
                    node_inputs[predecessor] = result.value if result.ok else {"error": result.error}
                results[name] = node.agent.run(node_inputs)
                pending.remove(name)
        return results

    def execute(self, inputs: Optional[Mapping[str, Any]] = None) -> dict[str, AgentResult]:
        """Псевдоним run для читаемого API."""
        return self.run(inputs)
