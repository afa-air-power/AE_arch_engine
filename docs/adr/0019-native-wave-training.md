# ADR-0019. Экспериментальное обучение волнового графа на C++

- **Статус:** Proposed
- **Дата:** 2026-12-05
- **Модули:** `include/wave_trainer.hpp`, `bindings/pybind_module.cpp`, `tests/test_wave_trainer.cpp`

## Контекст

Отдельная NumPy-модель `training/wave_train.py` не повторяет динамику C++
ядра и не может обучать его параметры. Нужен проверяемый C++-прототип с
градиентами и тонкой необязательной Python-оболочкой. Совпадение математических
правил и численная проверка градиентов важнее ранней оптимизации.

## Решение

Обучаемый поднабор — граф с фиксированной топологией и скалярными или
векторными нейронами с синхронными тактами. Топология не меняется во время обучения. Функции —
полиномы до пятой степени от базовой функции (`tanh`, identity, ReLU,
sigmoid, bounded, soft sign); обучаются веса рёбер и коэффициенты полиномов. Контекстные роли поддерживаются: сумма выходов контроллеров
передаётся читателям на следующем такте, градиент проходит через этот канал.
Индивидуальные коэффициенты читателей обучаемы, глобальный gain фиксирован.
Онлайн-микрокоррекция и структурная пластичность во время прямого и обратного
проходов отключены. Структурные изменения разрешены между последовательностями
через `WaveTrainingPlasticity`; обновление тренера и runtime выполняется
совместно, а состояние runtime сбрасывается. Обратный проход развёрнут по времени; при
ограничении температуры производная clamp вне внутреннего диапазона равна
нулю. В точках недифференцируемости градиент требует отдельной оговорки.

Параметры `first_derivative_limit` и `second_derivative_limit` задают
неотрицательные пределы покомпонентных конечных разностей по тактам: сначала
ограничивается изменение скорости относительно прошлого такта, затем скорость.
Ноль отключает соответствующий предел; по умолчанию оба отключены. Начальные
состояние и скорость нулевые, `reset()` очищает историю. Ограничение применяется
после активации и damping, в том числе при нулевом входе; правило подавления
распространения при нулевом входе сохраняется. При изменении пределов на лету
первый предел имеет приоритет, если ограничения несовместимы. Градиент через
временное состояние поддерживается; на границе clamp выбрана нулевая производная
по ограничиваемому аргументу. Сами пределы — фиксированные гиперпараметры, SGD
их не обновляет. При переносе тренера они должны совпадать с параметрами runtime.
Python checkpoint версии 2 сохраняет пределы; версия 1 загружается с нулями.

Тесты должны сравнивать прямой проход с `WaveNeuralCore` на поддерживаемом
подмножестве, проверять градиенты конечными разностями и снижение loss. Python
через необязательный pybind11 предоставляет доступ к C++-реализации, а не
реализует другую динамику. Старый NumPy baseline сохраняется как отдельный
эксперимент, не как обучатель production-ядра.

## Ограничения

Это начало обучения, а не тренер для всей иерархии на 25 000 нейронов.
Поддержка онлайн-коррекции, батчевого параллелизма,
полного checkpoint состояния и потоковых датасетов требует дальнейшей
реализации и проверки. В C++ `apply_to` транзакционно переносит обученные
коэффициенты и веса в совместимый runtime-граф; JSON экспериментальных
checkpoint пока не загружается в runtime автоматически. Входы и температура могут приводить к
разрыву производной; градиенты проверяются вдали от границ таких случаев.

### Discrete temporal activation terms

For each neuron and vector component, let `a_t = f(g(sum_t))` be the raw
activation before damping or derivative limiting. The corrected activation is
`x_t = a_t - d1*(a_{t-1} - a_{t-2}) - d2*(a_{t-1} - 2*a_{t-2} + a_{t-3})`.
The two finite differences use a unit tick; raw history before the sequence is
zero and reset clears it. The stored per-neuron parameters
`derivative_coefficients` and `second_derivative_coefficients` are raw, shared
across components, and default to zero. The effective coefficients are
`d1 = tanh(raw_d1)` and `d2 = tanh(raw_d2) / 8`, in [-1, 1] and [-1/8, 1/8]; BPTT includes the
corresponding `1 - tanh(raw_d1)^2` and `(1 - tanh(raw_d2)^2) / 8` factors. Existing stored values are interpreted
as raw without conversion, so nonzero effective values change. Damping is applied to `x_t`, then the existing
output derivative limits are applied. History records raw activations even on
inactive ticks and is independent of those limits. Existing propagation gating
is unchanged. BPTT follows both history paths and SGD includes both in clipping.
Native checkpoint version 3 stores both coefficients; versions 1 and 2 load with
zero coefficients. This is discrete dynamics with temporal derivatives, not a
physical wave equation: there is no spatial Laplacian in this expression.
