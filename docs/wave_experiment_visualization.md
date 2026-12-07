# Визуализация результатов обучения Wave

`tools/visualize_wave_experiment.py` строит самостоятельные SVG из JSON-результатов эксперимента. Скрипт использует только Python standard library: matplotlib и другие внешние пакеты не нужны.

## Быстрый запуск

Из корня репозитория:

```bash
python3 tools/visualize_wave_experiment.py
```

По умолчанию читается `docs/wave_topology_experiment_results.json`, а файлы записываются в `wave_experiment_plots/`. Для другого результата:

```bash
python3 tools/visualize_wave_experiment.py results.json --output reports/wave-plots
```

Для каждого результата с `history` создаётся `run_NNN.svg` с train/validation loss по эпохам. `validation_comparison.svg` сравнивает финальный validation loss всех запусков. Если в `summary` присутствуют `cross_lane_weight` и `validation_loss_mean`, создаются отдельные графики validation loss от cross weight по каждому `d_mode` (или `variant`).

Формат не привязан к фиксированному набору вариантов: неизвестные поля используются в подписи, отсутствующие поля и неполные записи пропускаются. Поддерживаются как вложенные метрики (`{"train": {"loss": ...}}`), так и плоские `train_loss`/`validation_loss` в истории. SVG можно открыть в браузере или вставить в отчёт.

Проверка:

```bash
python3 -m pytest tests/test_visualize_wave_experiment.py
```
