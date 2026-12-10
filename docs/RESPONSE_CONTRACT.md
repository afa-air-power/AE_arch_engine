# Единый response contract

`bindings/response_contract.py` — опциональный слой совместимости для AE,
LLM и `AgentGraph`. Он не заменяет существующий `AgentResult` и не меняет
формат `AgentGraph.run()`.

## Схема

`Response` сериализуется в JSON и содержит:

- `version`: версия схемы (`1`);
- `status`: ровно один из `verified`, `unverified`, `fallback`, `error`;
- `value`: результат, если он есть;
- `error`: непустая строка только при `status="error"`;
- `provenance.source` и необязательный `verification_scope`;
- `agent_results`: нормализованные результаты узлов графа;
- `metrics.latency_ms`: необязательная конечная неотрицательная задержка.

Проверка `verified` намеренно строгая: источник должен быть `ae` и должна
быть указана непустая область проверки. Ответ LLM не может стать
`verified` только из-за `metadata["verified"] = True`; адаптер всегда
оставляет LLM-ответ `unverified`. Сырой AE output также считается
`unverified`, пока не будет явно оформлен через `AgentResult` с областью
проверки.

## Использование

```python
from bindings.response_contract import (
    response_from_agent_result,
    response_from_graph,
)

# Совместимо с существующим AgentResult
response = result.to_response(latency_ms=3.1)
json_text = response.to_json()
restored = response.from_json(json_text)

# Для AgentGraph.run(): все узлы сохраняются в agent_results
response = response_from_graph(graph.run(inputs), "final", latency_ms=5.0)
```

Успешный вызов `AEAgent` по умолчанию также остаётся `unverified`: выполнение
ядра и собственный round-trip не подтверждают смысл или фактическую истинность.
Для исходного AE-объекта без локальной проверки используйте
`response_from_ae_output(output)`. Для импортов из source tree, где
`ae_composition` может быть top-level модулем, допустим и
`from response_contract import ...`.

`validate_response()` вызывается автоматически перед сериализацией и после
десериализации. Значения должны быть JSON-сериализуемыми; dataclass-значения
адаптер преобразует в словари.

## Harness

Существующий `training.evaluate_agents.evaluate_cases()` остаётся обратно
совместимым и продолжает возвращать `EvaluationReport`. При необходимости
контракт можно применить к выбранному результату после запуска:

```python
from bindings.response_contract import response_from_agent_result

report_result = agent.run({"query": "..."})
contract = response_from_agent_result(report_result)
```

Это намеренно opt-in: изменение harness-формата могло бы сломать уже
существующие JSON reports.

## Проверка

```bash
python -m pytest -q tests/test_response_contract.py tests/test_agent_composition.py
```

Тесты покрывают JSON round-trip, AE verification boundary, запрет
верификации LLM, fallback/error, графовые результаты, latency и validation.
