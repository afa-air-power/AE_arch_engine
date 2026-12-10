# TRIZ, абстрагирование и критическая проверка

`bindings/reasoning_design.py` — отдельный opt-in слой проектного рассуждения.
Он не утверждает, что система обладает общим интеллектом, не проверяет факты и
не предсказывает результат инженерного решения.

## Модель

Пользователь явно задаёт `DesignProblem`:

- цель;
- противоречие: что нужно улучшить и что может ухудшиться;
- предоставленные свидетельства;
- ограничения;
- явно подтверждённые условия применимости.

`analyze(..., enabled=True)` применяет небольшой фиксированный набор эвристик,
связанных только с условиями:

- разделение компонентов;
- изменение поведения при изменяющемся спросе;
- выполнение части действия заранее.

Результат содержит `hypothesis` и `unverified`; критика отдельно отмечает,
что свидетельства, причинность и выполнимость не проверены. Отсутствие условия
не доказывает невозможность других решений.

## Пример

```python
from bindings.reasoning_design import Condition, Contradiction, DesignProblem
from bindings.ae_composition import ReasoningAgent

problem = DesignProblem(
    objective="Снизить задержку без роста памяти",
    contradiction=Contradiction("latency", "memory"),
    constraints=(),
    conditions=(Condition.COMPONENTS_CAN_BE_SEPARATED,),
)
result = ReasoningAgent(enabled=True).run({"design_problem": problem})
assert result.metadata["verified"] is False
```

Это предложение проверить разделение компонентов, а не утверждение, что оно
сработает. После гипотезы нужен отдельный эксперимент: критерий успеха,
контрольная версия, измерение побочных эффектов и проверка ограничений.
Нельзя помещать reasoning-результат внутрь `verified`-ответа и наследовать
доверие от AE или документов без отдельной проверки конкретного утверждения.

## Проверка

```bash
python -m pytest -q tests/test_reasoning_design.py tests/test_agent_composition.py
```

Слой не вызывается существующим `AEAgent` автоматически и не меняет старые
сигнатуры, C ABI или формат `Response`.
