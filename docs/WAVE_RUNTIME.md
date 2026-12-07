# Подключение WaveTrainer к AE runtime

Экспериментальная интеграция доступна через `ae_mind_pybind.AEEnginePipeline`.
В стандартном C ABI/`AEArchEngine` загрузка checkpoint пока не реализована.

```python
import ae_mind_pybind as ae
from training.wave_runtime import create_training_checkpoint, load_into_pipeline
from training.wave_wrapper import WaveWrapper

engine = ae.AEEnginePipeline(128, 6)
create_training_checkpoint(engine, "baseline.json")
model = WaveWrapper.load("baseline.json")
# model.fit(dataset, checkpoint="trained.json")  # dataset должен соответствовать этой топологии
load_into_pipeline(engine, "trained.json")
context = ae.ControlContext()  # request-local defaults
result = engine.infer_with_control("граф знаний", context, False)
print(result.wave_temperature)
engine.clear_wave_trainer()
```

`make_wave_trainer()` создаёт обучаемую модель для текущей топологии pipeline:
64 узла, скалярное состояние и точный порядок рёбер. Checkpoint другой топологии,
размерности или ролей отклоняется до замены активной модели. Для каждого запроса
создаётся новая wave-состояние; сохраняются только параметры. При активном
checkpoint online-коррекция коэффициентов и feedback отключена. Встроенный
wave context control по-прежнему может менять граф мыслей, поэтому изменение
топологии после загрузки может сделать checkpoint несовместимым со следующим
запросом; в этом случае inference завершится ошибкой совместимости.

Экземпляр `AEEnginePipeline` изменяет граф и decoder при inference. Он не является
потокобезопасным: синхронизируйте все вызовы извне или используйте отдельный
pipeline на поток. Mutex параметров wave не меняет это ограничение.
Обучение WaveTrainer и сохранение checkpoint сами по себе не доказывают улучшения
качества ответов. Сравнивайте модели на независимом validation/test наборе.

## Точки входа

| Задача | Точка входа |
|---|---|
| Обучаемая модель фиксированного графа | `include/wave_trainer.hpp`, `ae::mind::WaveTrainer` |
| Runtime-исполнение | `include/wave_neural_core.hpp`, `ae::mind::WaveNeuralCore` |
| Перенос trainer → runtime | `WaveTrainer::apply_to()` или `AEEnginePipeline.apply_wave_trainer()` |
| Python API | `bindings/pybind_module.cpp`, объект `WaveTrainer` |
| Checkpoint | `training/native_wave_checkpoint.py` |
| Обёртка обучения | `training/wave_wrapper.py` |
| Интеграционные тесты | `tests/test_wave_runtime_integration.py` |
| Градиенты и динамика | `tests/test_wave_trainer.cpp` |

Минимальный Python-вход для обучения:

```python
import ae_mind_pybind as ae

model = ae.WaveTrainer(nodes=2, vector_dimension=1)
model.derivative_coefficients = [0.0, 0.0]
model.second_derivative_coefficients = [0.0, 0.0]
sequence = [[0.2, 0.0], [0.4, 0.0], [0.1, 0.0]]
target = [0.25, 0.0]
for _ in range(100):
    model.train_step(sequence, target, learning_rate=1e-3, max_norm=1.0)
```

`sequence` — список векторов по тактам, `target` — конечное состояние графа.
Для продолжения обучения используйте checkpoint из
`training.native_wave_checkpoint`; затем загружайте его через
`load_into_pipeline()`.

## Частые вопросы

### Это полноценное волновое уравнение?
Нет. В модели есть временные первые и вторые конечные разности сырого выхода,
но нет пространственного лапласиана. Поэтому это дискретная временная волновая
динамика графа; пространственное распространение задаётся рёбрами.

### Что именно обучается?
`d1` (`derivative_coefficients`) и `d2`
(`second_derivative_coefficients`) — хранимые raw-параметры каждого нейрона.
В формуле используются эффективные коэффициенты `d1 = tanh(raw_d1)` и
`d2 = tanh(raw_d2) / 8`, ограниченные `[-1, 1]` и `[-1/8, 1/8]` соответственно. BPTT учитывает производную
`(1 - tanh(raw_d2)^2) / 8` для d2, SGD обновляет raw вместе с весами рёбер и активациями.
Старые сохранённые значения также трактуются как raw, поэтому ненулевые
коэффициенты после обновления меняют эффективное значение; checkpoint semantics не меняются. Ограничения
`first_derivative_limit` и `second_derivative_limit` — фиксированные
гиперпараметры, SGD их не меняет.

### Какова формула сигнала?
Для сырого выхода `a_t = f(g(sum_t))`:
`x_t = a_t - d1*(a_{t-1}-a_{t-2}) - d2*(a_{t-1}-2*a_{t-2}+a_{t-3})`.
История до начала последовательности нулевая и очищается при `reset()`.

### Почему коэффициенты могут не обучаться?
Первый такт не содержит полной истории. Нужны последовательности минимум из
нескольких тактов и меняющиеся сигналы. При почти постоянном выходе градиенты
для `d1` и `d2` близки к нулю.

### С чего начать настройку?
Начинайте с `d1 = d2 = 0`, отключённых лимитов и небольшого learning rate.
Затем включайте лимиты постепенно и сравнивайте loss на независимой validation
выборке. Следите за траекториями `d1` и `d2`.

### Что произойдёт при переносе checkpoint?
Размерность, роли, топология, runtime-параметры и лимиты должны совпадать.
Старые checkpoint версий 1 и 2 загружаются с `d1 = d2 = 0`; версия 3 сохраняет
оба коэффициента. Несовместимый checkpoint отклоняется до изменения runtime.

### Почему результат может быть нестабильным?
Большие по модулю `d1`/`d2`, жёсткие лимиты и насыщение активаций могут создавать
колебания или обнулять полезный градиент на clamp-границе. Используйте clipping,
validation и проверяйте, не упирается ли сигнал постоянно в лимиты.
