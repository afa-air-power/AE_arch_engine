# Native WaveTrainer wrapper

`training.wave_wrapper` provides a reusable Python lifecycle around the bound
`ae_mind_pybind.WaveTrainer`:

- `WaveExample` and `WaveDataset` validate finite, flattened node-major
  sequences, targets, optional binary masks, and explicit `train`/`val`/`test`
  assignments.
- `WaveDataset.deterministic_split(seed=...)` creates reproducible disjoint
  splits without fitting anything on held-out data.
- `WaveWrapper.fit(...)` trains only the train split, monitors validation loss,
  performs early stopping, restores the best model, and optionally writes a
  checkpoint.
- `predict`, `evaluate`, `save_checkpoint`, and `WaveWrapper.load` cover the
  inference and checkpoint lifecycle. Checkpoint writes use the existing
  versioned atomic implementation in `training.native_wave_checkpoint`.

Example:

```python
from training.wave_wrapper import WaveDataset, WaveWrapper

data = WaveDataset.from_json("dataset.json").deterministic_split(seed=42)
trainer = WaveWrapper.create(nodes=2, dimension=1)
history = trainer.fit(data, epochs=100, patience=8,
                      checkpoint="checkpoints/wave.json")
print(trainer.evaluate(data, "test"))
```

Dataset JSON is either a list or `{ "samples": [...] }`; each sample has
`inputs` (a non-empty list of ticks), `target`, and optionally `split`, `mask`,
and `id`.

CLI:

```bash
python -m training.wave_wrapper dataset.json checkpoints/wave.json \
  --nodes 2 --dimension 1 --epochs 100 --patience 8
```
