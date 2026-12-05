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
подделывает и не утверждает её результат. У `AEAgent` поле `verified=True`
относится только к выходу/трассировке самого AE, а не к последующему тексту
LLM.

## Проверка

```bash
python -m pytest -q tests/test_agent_composition.py
python -m build --wheel --no-isolation
```

Тесты подменяют HTTP-вызов и не требуют сети.
