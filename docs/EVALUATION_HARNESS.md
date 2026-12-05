# Evaluation harness

`training/evaluate_agents.py` provides one offline harness for `Agent`,
`AgentGraph`, `AEAgent`, `LLMAgent`, and compatible callables.

## JSONL input

Each non-empty line is an object with `id`, `query` (aliases: `input` or
`text`) and `expected`. An optional `metadata` object is preserved on the
case. For example:

```jsonl
{"id":"greeting","query":"hello","expected":"HELLO"}
```

## Python API

```python
from training.evaluate_agents import EvaluationCase, evaluate_cases
from bindings.ae_composition import FunctionAgent

report = evaluate_cases(
    FunctionAgent(lambda inputs: inputs["query"].upper()),
    [EvaluationCase("greeting", "hello", "HELLO")],
)
print(report.aggregate)
report.write_json("report.json")
```

The report has per-case `status` (`passed`, `failed`, or `error`), actual and
expected values, latency in milliseconds, success, verification metadata, and
error details. Aggregate fields include `accuracy`, executable `coverage`,
error count, verification rate, and mean/max latency.

## Real AE offline benchmark

`benchmarks/ae_offline_corpus.jsonl` is a small checked-in RU/EN corpus for the
real local `AEArchEngine`. Run it through the existing harness:

```bash
python -m benchmarks.run_ae_offline --rag-nodes 128 \
  --output reports/ae_offline.json
```

The benchmark has two deliberately separate layers:

1. **Engine invariants** are executable checks over the returned AE object:
   non-empty morpheme mask, minimum matched morphemes, root-to-sink path,
   `path_bottleneck <= max_flow`, and `nl_consistent`.
2. **Manual expected QA fields** (`expected.qa`) record language, topics, and
   an annotation for human review. They are schema-checked for presence but
   are not compared with the AE text and are not factual-QA accuracy labels.

`verified=true` means only that the AE output/trace passed the declared local
invariants (`verification_scope` says so); it does not establish factual
correctness or generalization. The corpus uses `rag_nodes=128`, hence its
expected sink node is `63`; changing the graph size requires regenerating or
updating that fixture.

## CLI and network safety

```bash
python -m training.evaluate_agents queries.jsonl --agent llm --output report.json
```

The default LLM agent uses `FakeLLMClient`, so this command never accesses the
network. Inject an explicit client in Python when a live OpenAI-compatible
endpoint is intentionally required. AE execution remains local, using the
existing engine adapter.
