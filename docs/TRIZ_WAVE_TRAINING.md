# Обучение TRIZ teacher для WaveTrainer

`training/triz_wave_teacher.py` — воспроизводимый контур обучения native
`WaveTrainer` на 60 размеченных TRIZ-кейсах. Он использует реальные
algorithm-derived признаки AE (`AEEnginePipeline::extract_features`) и явно
сохраняет независимые `train/validation/test` split. Сам teacher не меняет
CMake или C++ и не утверждает, что синтетический teacher является истиной TRIZ.

## Контракт

Входной JSON — список объектов либо объект с ключом `cases` (также поддержан
`samples`). Каждый case должен содержать непустое строковое поле `problem`,
`query` или `text`. Дополнительно можно указать `id` и `split` (`train`, `val`,
`test`). Если split не задан для всех записей, он назначается одним seeded
shuffle с долями 60/20/20.

Пример:

```json
[
  {"id": "bearing-1", "problem": "A bearing overheats", "split": "train"},
  {"id": "bearing-2", "problem": "A bearing is too slow", "split": "val"},
  {"id": "bearing-3", "problem": "A bearing must be light and strong", "split": "test"}
]
```

Для runtime-совместимого режима каждая запись превращается в 64-мерный вектор:
56 устойчивых признаков из `AlgorithmFeatureVector` (кластеры, поддержка,
локальная структура предложения) и 8 выходных позиций. Последние 8 позиций
маскируются как coarse-группы по пять классических принципов TRIZ; labels не
попадают во вход. Для unit-тестов остаётся dependency-free deterministic
feature/target helper, но production-команда использует C++-признаки.

## Запуск

После сборки pybind-модуля:

```bash
PYTHONPATH=build:. python -m training.triz_wave_teacher data/triz/triz_cases.jsonl \
  --checkpoint checkpoints/triz_teacher.v1.json \
  --report reports/triz_teacher.v1.json \
  --dimension 64 --epochs 50 --seed 2025
```

Обучение делегируется существующему `WaveWrapper` и, через него, native
`ae_mind_pybind.WaveTrainer`. В `train_masked` передаются только записи train;
validation и test используются только для остановки по `val` и итоговой
оценки. Checkpoint сохраняется существующим versioned atomic форматом
`ae.native_wave_trainer` (сейчас version 3). JSON report имеет независимый
формат `ae.triz_wave_teacher_report`, содержит размеры split, метрики, число
эпох и явные leakage controls.

Checkpoint уже сохранён в репозитории как
`checkpoints/triz/triz-wave-teacher.v1.json`, а отчёт — в
`reports/triz/triz-wave-teacher.v1.report.json`. Получить кандидаты можно так:

```bash
PYTHONPATH=build:. python tools/triz_infer.py \
  "Уменьшить задержку без роста памяти" \
  --improves latency --worsens memory --json
```

Ответ всегда имеет статус `unverified`: группы являются кандидатами для
дальнейшего TRIZ-анализа, не рекомендацией и не доказательством применимости.
Это небольшой baseline для проверки training plumbing. Для production TRIZ
teacher необходимо заменить deterministic target на проверенные экспертные
annotations и результаты экспериментов, сохранив раздельные split и тот же
контроль утечки.
