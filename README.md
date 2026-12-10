# AE Arch Engine

Модульное вычислительное ядро на C++23 с единым pipeline, C ABI, Python-обвязкой и экспериментальным обучаемым волновым графом.

Проект сочетает алгоритмические модули (морфемный анализ, графы, RAG, декодирование и AST) с фиксированной нейронной топологией для экспериментов с временной динамикой сигналов.

> Текущий wave-контур — исследовательский прототип. Он не заменяет алгоритмы ядра и не является готовой production-моделью.

## С чего начать

| Если нужно | Смотреть |
|---|---|
| Быстро собрать проект | раздел [Быстрый старт](#быстрый-старт) |
| Понять структуру | [Структура репозитория](#структура-репозитория) |
| Использовать обычный runtime | `include/engine_pipeline.hpp`, `src/engine_pipeline.cpp` |
| Использовать C ABI | `include/ae_c_api.h`, `src/ae_c_api.cpp` |
| Использовать Python SDK | `bindings/ae_engine.py` |
| Обучать wave-граф | `include/wave_trainer.hpp`, `training/wave_wrapper.py` |
| Понять динамику производных | `docs/WAVE_RUNTIME.md`, `docs/adr/0019-native-wave-training.md` |
| Запустить эксперимент обучаемости | `training/experiment_derivative_learning.py` |
| Проверить NL round-trip и независимый text re-inference baseline | `training/experiment_nl_roundtrip_baseline.py`, `docs/nl_roundtrip_baseline.md` |
| Посмотреть результаты эксперимента | `docs/derivative_learning_experiment.md` |
| Проверить интеграцию | `tests/` и [Тесты](#тесты) |
| Запустить text → text E2E через ControlContext | `tools/e2e_text_control.py`, `docs/e2e_text_control.md` |
| Настроить benchmark и безопасный перебор | `include/config.h`, `docs/CONFIG_BENCHMARK.md` |
| Обучить TRIZ teacher на признаках AE | `data/triz/triz_cases.jsonl`, `training/triz_wave_teacher.py`, `docs/TRIZ_WAVE_TRAINING.md` |
| Получить TRIZ-кандидаты через checkpoint | `tools/triz_infer.py`, `checkpoints/triz/triz-wave-teacher.v1.json` |
| Найти архитектурные решения | `docs/adr/README.md` |

## Быстрый старт

### CMake

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DAE_BUILD_PYBIND11=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

`AE_BUILD_PYBIND11=ON` нужен для Python-модуля `ae_mind_pybind`. Если нужен только C++ core и C ABI, этот флаг можно убрать.

### Make

```bash
make all
make test
make bench
```

`make test` — сокращённый fallback-набор (core, ctypes/bindings, graph training и
диаграмма), а не полный CTest-граф. Для wave-, checkpoint-, E2E-, benchmark- и
HIP-проверок используйте CMake с нужными опциями и `ctest`.

### Python-тесты

После сборки с pybind11:

```bash
PYTHONPATH=build pytest -q
```

Точный путь к расширению может отличаться в зависимости от конфигурации CMake.

## Что находится в проекте

```text
AE_Arch_Engine/
├── include/                 # публичные C++ заголовки
├── src/                     # реализации ядра и pipeline
├── bindings/                # ctypes/pybind11/SLM-интеграция
├── training/                # подготовка данных и обучение
├── tests/                   # C++ и Python тесты
├── docs/                    # руководства и архитектурные решения
├── data/                    # датасеты и наблюдения
├── checkpoints/             # сохранённые экспериментальные модели
├── reports/                # результаты экспериментов
├── CMakeLists.txt           # основная сборка
└── Makefile                 # короткие цели сборки
```

### Основные C++ модули

- `include/engine_pipeline.hpp` — высокоуровневый `AEEnginePipeline`; единственный pipeline-вход — `infer_with_control(query, ControlContext, async)`.
- `include/ae_c_api.h` — стабильный C ABI для `ctypes`, Rust, Go и других FFI; `ae_engine_infer` — wrapper с default `ControlContext`.
- `include/taylor_intent_kernel.hpp` — Taylor-Intent Kernel.
- `include/morphemic_trie.hpp` — Morphemic Patricia Trie и семантические маски.
- `include/mega_rag_centroid.hpp` — RAG-индекс и центроидная декомпозиция.
- `include/thought_graph.hpp` — граф мыслей, MST/LCA и reroot.
- `include/dinitz_decoder.hpp` — декодирование через max-flow Диница.
- `include/time_ray_ast.hpp` — Time-Ray и верифицированный AST.
- `include/natural_language_output.hpp` — генерация и обратный разбор естественного языка.
- `include/lang/` — интерфейсы русскоязычного, англоязычного и программного парсеров.

## Волновой обучаемый контур

Главные точки входа:

- `include/wave_neural_core.hpp` — runtime-нейроны, состояния, распространение по рёбрам и ограничения производных.
- `include/wave_trainer.hpp` — фиксированная топология, forward, BPTT и SGD; все рёбра, включая cross-lane, входят в `edges` и обучаются.
- `bindings/pybind_module.cpp` — Python API `ae_mind_pybind.WaveTrainer`.
- `training/wave_wrapper.py` — Python-обёртка обучения.
- `training/native_wave_checkpoint.py` — versioned JSON checkpoint.
- `training/wave_runtime.py` — создание и загрузка checkpoint в pipeline.
- `docs/WAVE_RUNTIME.md` — практическое руководство и FAQ.
- `docs/adr/0019-native-wave-training.md` — математическое и архитектурное описание.

### Формула временной динамики

Для сырого выхода нейрона `a_t = f(g(sum_t))` используется:

```text
x_t = a_t
      - d1 * (a_(t-1) - a_(t-2))
      - d2 * (a_(t-1) - 2*a_(t-2) + a_(t-3))
```

`d1` и `d2` — обучаемые raw-параметры каждого нейрона: эффективные коэффициенты равны `tanh(raw_d1)` и `tanh(raw_d2)/8`. Они участвуют в BPTT и обновляются SGD. Начальная история равна нулю, `reset()` очищает её.

Параметры `first_derivative_limit` и `second_derivative_limit` ограничивают конечные разности уже полученного сигнала. Это фиксированные гиперпараметры: SGD их не обновляет.

Эта модель описывает дискретную временную динамику графа. Это не полное физическое волновое уравнение: пространственный лапласиан отсутствует, а пространственное распространение задаётся рёбрами графа.

### Минимальный Python-пример

```python
import ae_mind_pybind as ae

model = ae.WaveTrainer(nodes=2, vector_dimension=1)
model.derivative_coefficients = [0.0, 0.0]
model.second_derivative_coefficients = [0.0, 0.0]
model.first_derivative_limit = 0.0
model.second_derivative_limit = 0.0
sequence = [[0.2, 0.0], [0.4, 0.0], [0.1, 0.0]]
target = [0.25, 0.0]

for _ in range(100):
    model.train_step(sequence, target, learning_rate=1e-3, max_norm=1.0)
```

`sequence` — список входных векторов по тактам, `target` — целевое конечное состояние. Для переноса обученной модели в runtime используется `load_into_pipeline()` из `training.wave_runtime`.

## Эксперимент обучаемости

В репозитории есть отдельный synthetic teacher/student эксперимент:

```bash
python3 -m py_compile training/experiment_derivative_learning.py
PYTHONPATH=build python3 training/experiment_derivative_learning.py \
  --epochs 80 \
  --output reports/derivative_learning_results.json
```

Он сравнивает baseline с нулевыми `d1/d2` и модель, обучающую оба коэффициента, на раздельных train/validation последовательностях. Методика, результаты и ограничения находятся в `docs/derivative_learning_experiment.md`.

## Тесты

Основная проверка C++:

```bash
ctest --test-dir build --output-on-failure
```

В `tests/` есть отдельные проверки:

- `test_wave_trainer.cpp` — forward, BPTT, конечные разности и временная динамика;
- `test_wave_parameter_transfer.cpp` — перенос trainer → runtime;
- `test_wave_runtime_integration.py` — интеграция с pipeline;
- `test_native_wave_checkpoint.py` — checkpoint и совместимость версий;
- `test_wave_*.cpp` — активации, архитектура, trainer/BPTT, перенос параметров, plasticity, oscillation, shortcuts, correction, semantic tokenizer и control bus;
- `test_ae_core.cpp` и Python-тесты — базовое ядро и bindings.

Перед сравнением качества wave-моделей проверяйте независимую validation/test выборку. Сам факт снижения train loss или успешной загрузки checkpoint не доказывает полезность модели.

## Документация

- `docs/README.md` — расширенное описание C++ API, структуры и benchmark.
- `docs/WAVE_RUNTIME.md` — точки входа, запуск wave runtime и частые вопросы.
- `docs/TRAINING.md` — признаки, датасеты, обучение и предметные метрики.
- `docs/TRAINING_LEDGER.md` — локальный post-commit журнал существующих результатов обучения.
- `docs/derivative_learning_experiment.md` — эксперимент обучаемости временных производных.
- `docs/nl_roundtrip_baseline.md` — независимый диагностический baseline text re-inference для NL round-trip.
- `docs/LABELING.md` — ручная разметка корпусов.
- `docs/LABELING_SCIENCE.md` — научный корпус и аудит разметки.
- `docs/ACCURACY.md` — измерения точности и рекомендации.
- `docs/SEMANTIC_QUALITY.md` — диагностический SemanticFrame и независимый протокол оценки.
- `docs/REASONING_DESIGN.md` — opt-in TRIZ-эвристики, абстрагирование и критическая проверка гипотез.
- `docs/adr/README.md` — индекс Architecture Decision Records.
- `docs/NEURON_DIAGRAM.md` — генерируемая Mermaid-схема типичной wave-структуры нейронов и безопасное обновление через подключаемый hook.

## HIP / Vega 7

Для проверки HIP-контура на Vega 7 (`gfx90c`, XNACK enabled):

```bash
HSA_OVERRIDE_GFX_VERSION=9.0.0 \
python3 -m training.ae_graph_hip --target gfx900
```

## Ограничения и статус

- WaveTrainer обучает фиксированную топологию; динамическая перестройка графа не является частью одного forward/backward прохода.
- Online-коррекция и feedback при активном обучаемом checkpoint отключены.
- Производные дискретны и используют единичный шаг времени.
- Большие `d1/d2` и слишком жёсткие лимиты могут вызвать нестабильные колебания или обнуление градиента на clamp-границе.
- Архитектурные и экспериментальные утверждения нужно подтверждать независимыми измерениями.
