# Независимая разметка научных записей

Документ описывает волну `science_manual_v1`: независимую разметку
научных title/abstract, отдельную от weak-меток OpenAlex. Она нужна, чтобы
проверять AE runtime на осмысленных метках, а не на 65 хэшированных темах,
которые частично назначались эвристически.

## Статус разметки

`science_manual_v1` — **не human-verified**. Первый проход сделан
ассистентом (`annotator: "assistant-independent-v1"`) по title и abstract.
Метки независимы от OpenAlex `topics`, но для статуса human-verified нужен
второй, человеческий проход. До него в файле стоят:

```json
"human_verified": false,
"review_status": "pending_human_audit"
```

Нельзя выставлять `human_verified: true` без `reviewed_by` и `reviewed_at`.
Валидатор это проверяет.

## Файлы

| Файл | Назначение |
|---|---|
| `training/corpora/science_manual_v1.json` | 100 записей, 14 меток, split и provenance |
| `tools/validate_science_annotations.py` | схема, покрытие, split, near-duplicate groups, хэш источника |
| `tools/export_science_review.py` | Markdown worksheet для второго человеческого прохода |
| `tools/collect_science_runtime.py` | сбор runtime-наблюдений, включая per-tick wave trace |
| `tools/evaluate_science_manual.py` | readout runtime-признаков против manual labels |
| `data/wave/science-runtime-observations.json` | runtime-наблюдения и wave trace (генерируется, в git не входит) |
| `data/science/openalex-knowledge-graph.jsonl` | исходный корпус (генерируется, в git не входит) |
| `reports/experiments/science-manual-readout.json` | отчёт оценки (в git не входит) |

Формат записи:

```json
{
  "id": "https://openalex.org/W...",
  "title": "Knowledge graph neural network for ...",
  "year": 2024,
  "split": "train",
  "labels": ["recommendation"],
  "confidence": 0.95,
  "evidence": "Knowledge graph neural network for recommender systems.",
  "flags": [],
  "related_ids": [],
  "near_duplicate_group": null,
  "notes": null
}
```

`flags`:

| flag | Значение |
|---|---|
| `missing_abstract` | abstract пустой, метка поставлена только по title |
| `near_duplicate` | запись входит в группу одной работы/версий |
| `cross_split_near_duplicate` | группа пересекает train/val/test |
| `retraction_notice` | retraction notice, исключается из оценки |
| `ambiguous` | метка спорная, нужен второй проход |

## Таксономия

Метки мультилейбловые: у статьи может быть основная задача и прикладная
область. `survey_review` сосуществует с задачей, потому что обзор — это тип
работы, а не предмет.

| label | Что означает |
|---|---|
| `recommendation` | рекомендации и ранжирование: товары, POI, контент, фонды, еда |
| `knowledge_distillation` | teacher-student, сжатие GNN, перенос знаний между моделями |
| `kg_embedding_completion` | KG-эмбеддинги, KBC, link prediction, temporal KG completion |
| `kg_reasoning_alignment` | многошаговый KG-reasoning, выравнивание сущностей, важность узлов, cardinality, построение KG |
| `nlp_information_extraction` | QA/QG, relation extraction, entity disambiguation, агрегация текста |
| `graph_learning` | общие GNN-архитектуры, node classification, dynamic graphs, теория, neuro-symbolic |
| `biomedical_drug_discovery` | DDI, protein-ligand, synthetic lethality, microbe-disease, multi-omics, biomedical KG |
| `clinical_healthcare` | клиническая диагностика, риск, медицинские изображения, EHR |
| `cybersecurity_privacy` | malware, intrusion, smart contracts, threat intelligence, privacy/federated |
| `education_analytics` | knowledge tracing, оценка студентов, feedback, learning analytics |
| `industrial_energy` | энергосистемы, производство, maintenance, fault diagnosis, supply chain |
| `environment_mobility` | качество воздуха, экологический прогноз, трафик, POI/mobility |
| `social_networks` | социальные рекомендации, анализ соцграфов, доставка контента |
| `survey_review` | обзор, review, tutorial, introduction, overview |

## Правила

1. **Источник метки — title + abstract.** OpenAlex `topics` не используются:
   именно их шумность и проверяется.
2. **Главная задача и прикладная область — разные вещи.** Например,
   recommendation для fund/food — это `recommendation`, а не отдельная
   предметная метка. `biomedical_drug_discovery` ставится, когда есть
   биомедицинская задача, даже если метод — KG completion.
3. **Не больше трёх меток.** Если хочется четвёртую, скорее всего одна из
   них — контекст, а не тема.
4. **Обзор получает `survey_review` плюс задачу.** Например, обзор KG
   completion — `survey_review` + `kg_embedding_completion`.
5. **Нет abstract — ниже confidence и flag `missing_abstract`.** Такие
   записи годятся для диагностики, но не как единственный test anchor.
6. **Одна работа — одна группа.** Версии, перефразировки и копии получают
   общий `near_duplicate_group` и `related_ids`. Валидатор проверяет
   взаимность ссылок и флаг `cross_split_near_duplicate`.
7. **Retraction notice не оценивается.** Он остаётся в файле с флагом
   `retraction_notice`, но исключается из readout.
8. **Не подгонять val/test под модель.** После просмотра ошибок можно
   исправлять только объективно неверную метку; причина фиксируется в
   `notes` или отдельном review-файле.
9. **Human review обязателен.** Второй проход проверяет все `val`/`test`
   и выборочно `train`; после него создаётся отдельный reviewed-файл с
   `human_verified: true`, `reviewed_by`, `reviewed_at`.

## Проверка

```bash
python3 tools/validate_science_annotations.py \
  training/corpora/science_manual_v1.json \
  --observations data/wave/science-runtime-observations.json \
  --source data/science/openalex-knowledge-graph.jsonl
```

Валидатор проверяет:

- 100/100 id совпадают с runtime-наблюдениями и исходным корпусом;
- split совпадает с наблюдениями;
- метки входят в `label_schema`, без дублей и пустых значений;
- `confidence` в `[0, 1]`, `evidence` не пустой;
- `missing_abstract` совпадает с реально пустым abstract;
- near-duplicate groups взаимны и корректно помечают cross-split;
- `source_sha256` не изменился;
- `human_verified=true` невозможен без reviewer-полей.

## Human review

Для второго прохода удобно выгрузить worksheet (по умолчанию все split'ы,
для приоритета — только `val`/`test`):

```bash
python3 tools/export_science_review.py \
  training/corpora/science_manual_v1.json \
  --observations data/wave/science-runtime-observations.json \
  --split val --split test \
  --output data/science/science-manual-v1-review-val-test.md
```

В worksheet на каждую запись есть title, текущие метки, confidence,
evidence, flags, фрагмент abstract и отметки `accept` / `change to` /
`exclude`. Reviewer заполняет его вручную; после этого исправления
сохраняются отдельным reviewed-файлом, а `science_manual_v1` остаётся
неизменным аудиторским следом первого прохода.

## Оценка

```bash
python3 tools/evaluate_science_manual.py \
  training/corpora/science_manual_v1.json \
  data/wave/science-runtime-observations.json \
  --output reports/experiments/science-manual-readout.json
```

Readout сравнивает:

- `baseline_majority` — все train-лейблы с prevalence ≥ 0.5; если таких
  нет, fallback на самый частый;
- `baseline_top1` — только самый частый лейбл;
- `runtime_intent` — 16-мерный intent vector;
- `runtime_scalars` — wave temperature, morphemes, centroid, hops, flow,
  bottleneck, latency, NL consistency;
- `runtime_path` — 64-битная маска optimal path;
- `runtime_trace` — 236 признаков из per-tick trace: 3 такта × (64 node
  values + temperature/active/mean_abs + 4 context values + 6 edge-сводок)
  плюс 5 полей context command;
- `runtime_all` — intent + scalars + path (прежний набор);
- `runtime_plus_trace` — intent + scalars + path + trace;
- `lexical` — фиксированный hashed unigram/bigram baseline по тому же query;
- `runtime_plus_lexical` — проверка, добавляют ли runtime-признаки что-то
  сверх текста;
- `trace_plus_lexical` — проверка, добавляет ли новый trace что-то сверх
  текста.

Порог выбирается только на train-части: `0.5 * median` положительных
score. Абсолютного floor `0.5` больше нет: score у intent, lexical и trace
имеют разный масштаб, и старый floor обнулял предсказания у
низкодисперсных групп.

Есть два разреза:

- фиксированный split из runtime-наблюдений (`train`/`val`/`test`);
- grouped 5-fold CV, где near-duplicate groups не разрываются. Он нужен,
  потому что test содержит всего 8 записей, а после удаления cross-split
  near-duplicates остаётся 5.

Дополнительно отчёт строит `permutation_controls`: признаки перемешиваются
между запросами и grouped CV повторяется. Если реальный score не выходит за
распределение перемешанных, сигнал считается несемантическим.

## Наблюдаемость runtime

`InferenceResult` теперь содержит `wave_trace`: три request-local такта с
`node_values` (64 узла), `context` reader-узла, `edges` (источник,
получатель, вес, activity, feedback), `temperature`, `active_nodes`,
`mean_abs_state`, `final_node_values`, `final_context` и
`context_command`. C ABI отдаёт тот же trace как JSON через
`ae_engine_get_last_wave_trace`, не ломая фиксированный
`AEInferenceMetrics`.

Диагностика по 99 записям после исключения retraction notice:

| observable | Что видно |
|---|---|
| `intent_vector` | 16 измерений, rank 16, 97 уникальных строк |
| `optimal_path` | один и тот же путь `0,8,21,38,52,63` во всех 99 записях |
| `path_bottleneck` | всегда `120` |
| `nl_consistent` | `True` в 100% записей |
| `centroid_id` / `centroid_hops` | 7 и 4 уникальных значения |
| tick 0 | 1 активный узел, 97 уникальных векторов, rank 1 |
| tick 1 | 13 активных узлов, 97 уникальных векторов, rank 13 |
| tick 2 | 28 активных узлов, 77 уникальных векторов, rank 27 |
| edge activity | tick 0: сумма `5.8e-3`; tick 1: `1.3e-5`; tick 2: `0` |
| `context` | ненулевой только на tick 0, L2 ≈ `6.6e-3` |
| `context_command` | одно уникальное значение на все 99 записей |

То есть trace теперь действительно различает запросы: node state и набор
активных узлов меняются, а не являются константой. Но `optimal_path`,
`path_bottleneck` и `context_command` остаются константными, а `context`
затухает за один такт. Это важно: `runtime_path` в readout — фактически
per-label prevalence baseline, а не путь; `runtime_trace` несёт реальную
вариацию, но она в основном отражает длину/структуру запроса и динамику
затухания.

## Текущее состояние

- 100 записей: 81 `train`, 11 `val`, 8 `test`;
- 159 положительных меток, в среднем 1.59 на запись;
- 16 записей размечены только по title (`missing_abstract`);
- 1 retraction notice исключён, поэтому в readout `train=80`, `val=11`,
  `test=8`, а диагностика считается по 99 записям;
- 4 near-duplicate groups, 3 из них пересекают split:
  `mi-kgnn` (train/test), `graph-knowledge-tracing` (train/test),
  `kegnn` (train/test); `kbc-ookb` — обе записи в `val`;
- clean test содержит 5 уникальных работ, поэтому test-метрики ниже —
  иллюстративные, а не доказательные.

Grouped 5-fold CV, micro-F1:

| Вариант | micro-F1 |
|---|---:|
| majority / top-1 | 0.234 |
| runtime intent | 0.255 |
| runtime scalars | 0.261 |
| runtime path (constant) | 0.285 |
| runtime trace | 0.293 |
| runtime all | 0.237 |
| runtime + trace | 0.223 |
| lexical | 0.311 |
| runtime + lexical | 0.304 |
| trace + lexical | 0.292 |

Permutation control (grouped CV, 10 перемешиваний):

| Вариант | real | permuted mean ± std |
|---|---:|---:|
| runtime intent | 0.255 | 0.243 ± 0.027 |
| runtime trace | 0.293 | 0.269 ± 0.016 |
| runtime all | 0.237 | 0.237 ± 0.024 |
| runtime + trace | 0.223 | 0.233 ± 0.030 |
| lexical | 0.311 | 0.125 ± 0.026 |

Фиксированный clean test (n=5), micro-F1:

| Вариант | micro-F1 |
|---|---:|
| majority | 0.364 |
| runtime trace | 0.258 |
| runtime all | 0.308 |
| runtime + trace | 0.320 |
| lexical | 0.364 |
| runtime + lexical | 0.400 |
| trace + lexical | 0.400 |

Выводы:

- lexical baseline — единственный сигнал, который явно выходит за
  permutation control (`0.311` против `0.125 ± 0.026`);
- `runtime_trace` немного выше majority и своего permutation control
  (`0.293` против `0.269 ± 0.016`), но разница около 1.5σ и меньше
  lexical; добавлять trace к lexical бессмысленно (`0.292` против `0.311`);
- `runtime_path` даёт `0.285` только потому, что путь константен, а
  ridge-интерсепты кодируют prevalence меток; это не сигнал пути;
- фиксированный clean test на 5 работах не доказательство, а иллюстрация.

Поэтому:

- увеличивать число эпох на тех же метках по-прежнему бессмысленно;
- нельзя заявлять, что Wave или trace полезны для научной классификации;
- расширение trace API выполнено, но само по себе не дало семантического
  прироста; следующий шаг — human audit меток и расширение корпуса за
  пределы одного запроса `knowledge graph neural network`.

## Следующие шаги

1. Провести human audit `val`/`test` (19 записей) и выборочно `train`;
   исправления оформить отдельным reviewed-файлом, не переписывая
   `science_manual_v1` задним числом.
2. Расширить корпус: сейчас почти все 100 работ — KGNN-приложения, поэтому
   метки смещены к `kg_embedding_completion` и `graph_learning`.
3. Добавить near-duplicate grouping на этапе сбора, до split, а не после.
4. Добавить в trace `pending` и сохраняемый между тактами контекст: сейчас
   `context` затухает за один такт, а `context_command` константен.
5. После human audit и расширения корпуса повторить grouped CV и
   permutation control; сравнивать runtime не с majority, а с lexical
   baseline и с `runtime + lexical`.
