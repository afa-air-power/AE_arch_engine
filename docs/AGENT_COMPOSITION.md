# Композиция AE и LLM-агентов

`bindings/ae_composition.py` предоставляет композицию агентов без внешних
зависимостей. Граф является направленным ациклическим графом (DAG), поэтому
узел может получать результаты нескольких предшественников.

## Узлы

- `AEAgent` — адаптер реального `AEArchEngine` из `bindings/ae_engine.py`.
  Он вызывает C ABI ядра через существующую ctypes-обвязку.
- `LLMAgent` — автономный узел для OpenAI-compatible Chat Completions.
- `FunctionAgent` — адаптер локальной Python-функции для автономных AE/прочих
  обработчиков.
- `ReasoningAgent` — opt-in слой TRIZ/критической проверки для явно заданного
  структурированного противоречия; выдаёт только гипотезы и `unverified`.

Каждый запуск возвращает `AgentResult`: `ok`, `value`, `error` и `metadata`.
Ошибка одного узла не скрывается и передаётся следующему узлу как
`{"error": ...}`, что позволяет явно обработать частичный сбой.

```python
from ae_composition import AgentGraph, FunctionAgent

graph = AgentGraph()
graph.add_node("a", FunctionAgent(lambda x: x["query"]))
graph.add_node("b", FunctionAgent(lambda x: x["query"].upper()))
graph.add_node("join", FunctionAgent(lambda x: x["a"] + " / " + x["b"]))
graph.connect("a", "join").connect("b", "join")
results = graph.run({"query": "пример"})
```

Циклы и ссылки на несуществующие узлы отклоняются при `connect`.

## OpenAI-compatible клиент

`OpenAICompatibleClient` использует только `urllib.request` и отправляет
`POST <url>/chat/completions`. Параметры конструктора:

- `url` (или `AE_LLM_URL`, затем `OPENAI_BASE_URL`);
- `model` (или `AE_LLM_MODEL`, затем `OPENAI_MODEL`);
- `api_key` (по умолчанию переменная `OPENAI_API_KEY`);
- `timeout` в секундах.

URL может уже оканчиваться `/chat/completions`. API-ключ передаётся как
`Authorization: Bearer ...`, если он задан.

## Граница доверия LLM

Результат `LLMAgent` всегда содержит `metadata["verified"] == False` и статус
`unverified`. Ответ LLM не объявляется доказательством, проверенным AST или
AE. Приложение может самостоятельно выполнить проверку, но этот модуль не
подделывает и не утверждает её результат. `AEAgent` также возвращает
`verified=False`: успешный inference сам по себе не проверяет смысл или факты.

## Единый response contract

Для интеграций доступен опциональный модуль `bindings/response_contract.py`.
Он не меняет совместимый API `AgentResult`, но позволяет привести AE, LLM и
граф к одной JSON-схеме:

- `status`: только `verified`, `unverified`, `fallback` или `error`;
- `provenance`: источник и область проверки;
- `agent_results`: результаты узлов графа;
- `metrics.latency_ms`: измеренная задержка;
- `error`: обязательен только для статуса `error`.

`verified` принимается только для источника `ae` с явной
`verification_scope`. Поэтому даже ошибочно выставленный `verified=True` у LLM
адаптируется в `unverified`. Примеры:

```python
from response_contract import response_from_graph

response = response_from_graph(graph.run({"query": "пример"}), "join", latency_ms=2.4)
print(response.to_json())
```

Также доступны `AgentResult.to_response()`, `adapt_agent_result()` и
`response_from_ae_output()`. Валидация выполняется перед сериализацией и при
`Response.from_json()`; значения должны быть JSON-сериализуемыми.

## Проверка

```bash
python -m pytest -q tests/test_agent_composition.py
python -m build --wheel --no-isolation
```

Тесты подменяют HTTP-вызов и не требуют сети.
