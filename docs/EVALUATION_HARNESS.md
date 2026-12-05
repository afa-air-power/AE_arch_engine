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

## CLI and network safety

```bash
python -m training.evaluate_agents queries.jsonl --agent llm --output report.json
```

The default LLM agent uses `FakeLLMClient`, so this command never accesses the
network. Inject an explicit client in Python when a live OpenAI-compatible
endpoint is intentionally required. AE execution remains local, using the
existing engine adapter.
