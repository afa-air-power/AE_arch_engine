# NL round-trip: независимый диагностический baseline

Скрипт `training/experiment_nl_roundtrip_baseline.py` запускает небольшой
фиксированный набор из 8 русских и английских запросов. Для каждого запроса
сохраняются уже существующие метрики `NaturalLanguageReport`:

- `cluster_recall` и `cluster_precision`;
- `consistent`;
- число `refinement_passes`.

Затем сгенерированный текст передаётся в **независимый** экземпляр
`AEEnginePipeline`, загруженный через существующий versioned baseline
checkpoint. Для этого второго прохода считаются cluster recall/precision и
consistent относительно кластеров исходного запроса.

```bash
PYTHONPATH=build:. python3 training/experiment_nl_roundtrip_baseline.py \
  --output reports/nl_roundtrip_baseline.json \
  --checkpoint checkpoints/wave/nl-roundtrip-baseline.json
```

## Важное ограничение интерпретации

Это не метрики `wave→text`. Текущий verbalizer
`render_natural_language()` получает `intent` и `morpheme_mask`; он не
декодирует `WaveTrace`. Wave runtime при этом получает только `intent[0]`.
Следовательно, эксперимент проверяет сохранение семантических кластеров при
`text → independent pipeline`, а не причинное влияние wave на текст. Wave
trace и температура записываются в отчёт только как диагностические поля.

Checkpoint создаётся и загружается существующими
`create_training_checkpoint()` / `load_into_pipeline()`; публичные C++/Python
API для этого этапа не меняются.

## Проверка

```bash
PYTHONPATH=build:. python3 -m pytest -q tests/test_nl_roundtrip_baseline.py
ctest --test-dir build -R AE_NLRoundtripBaselineTests --output-on-failure
```

Записанный JSON содержит aggregate и строки по каждому запросу, поэтому
результат можно сравнивать между изменениями verbalizer/parser без подмены
причинности искусственной связью с wave.
