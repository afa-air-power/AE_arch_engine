# TRIZ case dataset and feature adapter

`data/triz/triz_cases.jsonl` is a small curated bilingual (Russian/English)
training corpus for contradiction-to-principle experiments. It contains 60
non-generated cases: 42 train, 10 validation, and 8 test examples. Every record
has an explicit improving/worsening contradiction, operating conditions,
hard constraints, and one or more IDs from the 40 classical TRIZ principles.
The English and Russian records are paired domain examples, but their text is
not copied between splits as a training template. `generated` is explicitly
`false`; generated text must not be added to validation or test.

## Record contract

Each JSONL object contains:

- `id`, `language` (`ru` or `en`), and `split` (`train`, `validation`, `test`);
- `problem`: the design situation;
- `contradiction.improves` and `contradiction.worsens`;
- non-empty `conditions` and `constraints` arrays;
- `expected_principle_ids`: integer IDs in 1..40;
- `generated: false` and a provenance marker.

The loader rejects duplicate IDs, malformed fields, unsupported splits,
generated cases, and principle IDs outside the classical range. It preserves
JSONL order and does not randomly reshuffle, so a run is deterministic.

## Python adapter

`training/triz_dataset.py` is dependency-light apart from NumPy:

```python
from training.triz_dataset import build_triz_dataset

data = build_triz_dataset("data/triz/triz_cases.jsonl", dimension=32)
X_train = data["train"]["features"]
Y_train = data["train"]["targets"]
```

`vectorize_cases` creates deterministic float32 hashed lexical features from
only `problem`, contradiction fields, conditions, and constraints. It also
adds four transparent fields: language flag, normalized problem length,
condition count, and constraint count. Expected principle IDs and `split` are
never read by the vectorizer, preventing target leakage. Hashing uses stable
BLAKE2b rather than Python's process-randomized `hash()`.

`principle_targets` produces a 40-dimensional multi-hot target vector. The
adapter is optional and intentionally does not modify the C++ core or CMake.

Run checks with:

```bash
python -m pytest tests/test_triz_dataset.py
```

This dataset is a curated engineering benchmark, not a claim that a listed
principle is the only valid solution. Human review remains required before
using a prediction in a design.
