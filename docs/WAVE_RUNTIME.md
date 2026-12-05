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
result = engine.infer("граф знаний")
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
