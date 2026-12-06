# Схема структуры нейронов

Актуальная схема находится в [`neuron_structure.mmd`](neuron_structure.mmd). Это Mermaid-файл: его можно открыть в GitHub/редакторе с поддержкой Mermaid.

## Источник и границы достоверности

Схема генерируется `tools/generate_neuron_diagram.py` по публичным конструкторам проекта:

- `include/wave_architecture.hpp` — группы до 16 узлов, ветви по 8 групп, локальные связи и feedback;
- `include/hierarchical_wave_graph.hpp` — иерархия group/cluster и роли;
- `include/wave_neural_core.hpp` — синхронный tick, sparse edges, pending buffer, активации;
- `include/wave_trainer.hpp` — временные коэффициенты `d1/d2`, BPTT и фиксированная топология.

Файл — **репрезентативная схема конфигурации по умолчанию**, а не выгрузка конкретного checkpoint: `WaveNeuralCore` допускает произвольное число узлов и разреженные связи, а `WaveTrainer` обучает уже заданную топологию. Поэтому числа и рёбра диаграммы нельзя трактовать как измерение реально обученной модели. Весовые коэффициенты и подписи ролей взяты из конструктора `WaveArchitecture`; вычислительный поток — из реализации `WaveNeuralCore`/`WaveTrainer`.

Обновить вручную:

```bash
python3 tools/generate_neuron_diagram.py
```

Параметры по умолчанию: 32 узла, размер leaf-группы 16, vector dimension 1. Для другой типичной конфигурации:

```bash
python3 tools/generate_neuron_diagram.py --nodes 64 --group-size 16 \
  --output docs/neuron_structure_64.mmd
```

## Обновление при каждом коммите

Репозиторий **не изменяет существующий пользовательский hook**. После клонирования можно выбрать подключаемый hook path:

```bash
git config core.hooksPath tools/git-hooks
```

Перед каждым коммитом hook проверяет актуальность схемы, запускает её Python-тесты и выполняет CMake-сборку с CTest в отдельном каталоге. Нужны Python с pytest, CMake и компилятор C++23. Ошибка любой проверки останавливает коммит. Это проверка рабочего дерева, а не отдельная сборка Git-индекса: при частичном `git add` непроиндексированные изменения тоже влияют на результат. Hook не выполняет `git add` и не изменяет отслеживаемые файлы. Каталог сборки по умолчанию — `/tmp/ae-arch-precommit-build`; его можно переопределить переменной `AE_PRECOMMIT_BUILD_DIR`. Pybind-тесты в этой проверке не включены; запускайте их отдельно при сборке с `AE_BUILD_PYBIND11=ON`. Установка `core.hooksPath` переключает все хуки репозитория на указанный каталог, поэтому при наличии собственных хуков объедините их вручную.

Чтобы вернуть прежнюю настройку hooks:

```bash
git config --unset core.hooksPath
```

Перед коммитом обновление выполняется явно:

```bash
python3 tools/generate_neuron_diagram.py
git add docs/neuron_structure.mmd
```

Это намеренно безопаснее автоматического добавления: пользователь сам решает, какие изменения попадут в индекс.
