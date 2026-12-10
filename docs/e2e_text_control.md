# Воспроизводимый text → text E2E

`tools/e2e_text_control.py` демонстрирует полный управляемый pipeline через
pybind11. Для интеграции из C, Rust, Go или ctypes предусмотрен отдельный
версионированный C ABI E2E (`ae_engine_infer_v1` и `examples/c_api_e2e.c`).

```text
query → ControlContext → AEEnginePipeline → wave trace/control feedback → AST/NL text
```

Контекст создаётся заново для каждого вызова. Пустые значения безопасны:
`ControlContext()` использует версию 1 и значения `-1`, то есть настройки
pipeline по умолчанию. Пример не включает экспериментальный `WaveControlBus`
глобально и не изменяет состояние между запросами.

## Сборка и запуск

Pybind-модуль является опциональным и должен быть собран CMake:

```bash
cmake -S . -B build-cmake -DAE_BUILD_PYBIND11=ON
cmake --build build-cmake -j"$(nproc)"
python tools/e2e_text_control.py --build-dir build-cmake "граф знаний"
```

Если модуль уже находится в `PYTHONPATH`, `--build-dir` не нужен. Для
машинного чтения результата:

```bash
PYTHONPATH=build-cmake python tools/e2e_text_control.py --json
```

Опциональные request-local параметры соответствуют полям pybind
`ControlContext`:

```bash
python tools/e2e_text_control.py \
  --rag-target-hint 42 --dinitz-budget 100 --dinitz-threshold 2 \
  --thought-root 8 --time-ray-window 4 --async-time-ray
```

`--async-time-ray` только передаёт третий аргумент `infer_with_control`; для
детерминированного примера по умолчанию используется `False`. Результат
содержит исходный контекст, агрегаты pipeline, `wave_control_feedback.tokens`,
`ast.ast_text` и `natural_language.text`/`consistent`.

## C ABI E2E

После обычной CMake-сборки доступен standalone пример, не требующий pybind11:

```bash
cmake -S . -B build -DAE_BUILD_EXAMPLES=ON
cmake --build build -j"$(nproc)"
./build/ae_c_api_e2e --query "граф знаний" --target-hint 42 \\
  --dinitz-budget 100 --thought-root 8 --time-ray-window 4 --sync-time-ray
```

`ae_engine_infer_v1` принимает versioned request с target hint, budget/threshold
Диница, корнем графа, окном Time-Ray и sync/async-флагом. Все параметры имеют
safe-default `-1`; async-флаг по умолчанию включён. Настройки запроса не требуют
изменения существующей функции `ae_engine_infer`. Результаты копируются в caller-owned buffers через
`ae_engine_copy_last_output` (сначала запрос размера); API публикует функции
для получения версии ABI и размера структур. Обработка исключений не выпускает
C++-исключения через ABI. Один handle нужно синхронизировать извне при
параллельном использовании; независимые handles можно вызывать отдельно.

## Контракт

`tests/test_e2e_text_control.py` проверяет контракт при наличии расширения:
версия и safe defaults контекста, три wave ticks, наличие feedback stage,
непустые AST и NL, а также успешный NL round-trip. Без pybind-тарифа тест
пропускается, поэтому обычные CMake-сборки без `AE_BUILD_PYBIND11=ON` остаются
валидными.
