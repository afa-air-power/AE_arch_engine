# Научный корпус и граф

Добавлен offline-first конвейер метаданных. Он не скачивает PDF и не считает
лицензию записи разрешением на использование abstract.

## Загрузка метаданных

Сначала создайте каталог назначения и запустите с небольшой выборкой и явным разрешением сети:

```bash
mkdir -p data/science
```

```bash
python3 tools/fetch_science_metadata.py \
  --source arxiv --query 'cat:cs.AI OR cat:cs.LG' --limit 20 \
  --allow-network --cache data/science-cache \
  --output data/science/arxiv.jsonl
```

OpenAlex:

```bash
python3 tools/fetch_science_metadata.py \
  --source openalex --query 'knowledge graph neural network' --limit 20 \
  --allow-network --cache data/science-cache \
  --output data/science/openalex.jsonl
```

Сеть выключена по умолчанию. Для тестов и воспроизводимых запусков используйте
`--fixture`; кэш хранит исходный ответ по URL. Ограничение одного запуска —
1000 записей. arXiv API следует выдерживать с задержкой между страницами.

## Построение графа

После объединения нормализованных JSONL-файлов:

```bash
cat data/science/arxiv.jsonl data/science/openalex.jsonl > data/science/all.jsonl
python3 tools/build_science_graph.py data/science/all.jsonl data/science/graph \
  --include-abstract --seed science-v1
```

Результат:

```text
nodes.jsonl    # document, abstract section, topic
edges.jsonl    # has_section, has_topic, cites
samples.jsonl  # weak topic labels
```

Неизвестные и non-commercial лицензии исключаются по умолчанию. API-коды
без версии, например OpenAlex `cc-by`, также считаются неподтверждёнными;
у arXiv API информация о лицензии может отсутствовать. Поэтому строгий
фильтр может дать пустой граф. Для осознанного
исследовательского запуска есть `--allow-unknown-license` и
`--allow-noncommercial`, но это не заменяет юридическую проверку.

Weak labels в `samples.jsonl` создаются только для документов, попавших в
`train`; поле `document_split` сохраняет их детерминированное разбиение.
Документы validation/test остаются в графе, но weak-метки для них не создаются.
В samples нет целей `root`, `route` или `spawn_strength`: их нельзя честно
вывести из библиографической темы.

## Подготовка признаков

```bash
python3 tools/prepare_science_training.py data/science/all.jsonl data/science/prepared
```

Результат — разреженные признаки `samples.jsonl` и `metadata.json` с хэшем
входа, словарём, статистикой лицензий и дубликатов. Словарь строится только
по train. Текстовые признаки требуют `--text-rights-verified` после проверки
прав на конкретные тексты. Метки held-out необходимо получить и проверить
отдельно. Текущий формат ещё не является входом `WaveTrainer`: пока отсутствуют
адаптер в волну, маска выходов и обучающий readout.

## Standalone science proxy — не обучение AE runtime

`prepare_wave_science.py` создаёт исследовательский proxy, **не runtime dataset**
и не готовый train/eval benchmark. После проверки прав на конкретные title и
abstract оператор должен явно подтвердить это:

```bash
python3 tools/prepare_wave_science.py data/science/all.jsonl data/science/wave --text-rights-verified
```

Неизвестные и неподдерживаемые лицензии записей отбрасываются; даже разрешённая
лицензия записи сама по себе не подтверждает права на текст. Файлы назначения
не перезаписываются. Выходные `samples.jsonl` имеют поля и ширину, принимаемые
`WaveDataset.from_records`, но только по форме. Один 64-широкий тик с
хэшированными признаками не соответствует AE runtime: runtime inject только
node 0 на первом тике и использует три тика. Targets также не являются runtime
или teacher targets. Признаки использует AE parser при его доступности, иначе
детерминированный lexical/structure fallback; обучение статистик на held-out
отсутствует. JSONL не принимается методом `WaveDataset.from_json` напрямую.

Targets — слабые эвристические hash-bucket метки из metadata `topics`, не
проверенная разметка. Для `val`/`test` targets и masks нулевые. Нулевая маска
не является оценочной меткой: `WaveWrapper.fit` и `evaluate` отклоняют такие
samples, чтобы нулевой loss не влиял на early stopping. Перед обучением и
оценкой нужны независимые метки с ненулевыми масками; при отсутствии held-out
samples защитная проверка не заменяет проверку наличия независимого набора.
Разбиение по document group (первое из `provenance.document_group`, `group`,
`work_id`, `family`; иначе `id`) использует SHA-256 и 80/10/10. Связанные
документы с разными ID следует явно сгруппировать. `source`, `license` и
исходный `provenance` сохраняются в каждом sample.

Независимая разметка научных title/abstract, near-duplicate аудит и readout
runtime-признаков описаны в [LABELING_SCIENCE.md](LABELING_SCIENCE.md).
Волна `science_manual_v1` пока не human-verified: первый проход сделан
ассистентом, статус — `pending_human_audit`.

См. [готовность обучения](WAVE_TRAINING_READINESS.md).

## Утечки и ограничения

Citation edges могут передавать информацию между train/validation/test. Для
оценки нужно строить split-specific графы или удалять межсплитовые рёбра.
Связи создаются только если конечный документ присутствует локально; внешние
цитируемые работы не создаются автоматически.

Метаданные OpenAlex/arXiv, abstracts и полный текст имеют разные правовые
режимы. Сохраняйте `source`, `license`, `license_uncertainty`, `retrieved_at`
и provenance. Набор не является ручной разметкой и не может заменить
независимый validation/test для контекстного управления.
