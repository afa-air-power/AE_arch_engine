"""Reusable training API for the native ``ae_mind_pybind.WaveTrainer``.

The wrapper owns the dataset contract and the training lifecycle.  It never
infers labels or preprocessing from validation/test data: callers provide
samples and, optionally, deterministic split assignments.  Checkpoints use the
existing versioned, atomic ``native_wave_checkpoint`` format.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .native_wave_checkpoint import load_checkpoint, save_checkpoint

_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class WaveExample:
    inputs: tuple[tuple[float, ...], ...]
    target: tuple[float, ...]
    split: str = "train"
    mask: tuple[float, ...] | None = None
    id: str | int | None = None

    def __post_init__(self) -> None:
        if self.split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}")
        if not self.inputs or not self.inputs[0]:
            raise ValueError("inputs must be a non-empty sequence")
        width = len(self.inputs[0])
        if any(len(tick) != width for tick in self.inputs):
            raise ValueError("all input ticks must have the same width")
        if len(self.target) != width:
            raise ValueError("target width must equal flattened input width")
        values = (*self.target, *(x for tick in self.inputs for x in tick))
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError("dataset values must be finite")
        if self.mask is not None:
            if len(self.mask) != width or any(x not in (0.0, 1.0) for x in self.mask):
                raise ValueError("mask must be binary and match target width")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], split: str | None = None) -> "WaveExample":
        if not isinstance(value, Mapping) or "inputs" not in value or "target" not in value:
            raise ValueError("each sample requires inputs and target")
        return cls(
            tuple(tuple(float(x) for x in tick) for tick in value["inputs"]),
            tuple(float(x) for x in value["target"]),
            split or str(value.get("split", "train")),
            None if value.get("mask") is None else tuple(float(x) for x in value["mask"]),
            value.get("id"),
        )


@dataclass(frozen=True)
class WaveDataset:
    examples: tuple[WaveExample, ...]

    def __post_init__(self) -> None:
        if not self.examples:
            raise ValueError("dataset must not be empty")
        widths = {len(example.target) for example in self.examples}
        if len(widths) != 1:
            raise ValueError("all samples must have the same flattened width")

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> "WaveDataset":
        return cls(tuple(WaveExample.from_mapping(record) for record in records))

    @classmethod
    def from_json(cls, path: str | Path) -> "WaveDataset":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        records = data.get("samples") if isinstance(data, dict) else data
        if not isinstance(records, list):
            raise ValueError("dataset JSON must be a list or contain a samples list")
        return cls.from_records(records)

    def split(self, name: str) -> tuple[WaveExample, ...]:
        if name not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}")
        return tuple(x for x in self.examples if x.split == name)

    @property
    def width(self) -> int:
        return len(self.examples[0].target)

    def deterministic_split(self, *, seed: int = 0, train_fraction: float = .8,
                            val_fraction: float = .1) -> "WaveDataset":
        if not 0 < train_fraction < 1 or not 0 <= val_fraction < 1 or train_fraction + val_fraction >= 1:
            raise ValueError("fractions must satisfy 0 < train, 0 <= val, train + val < 1")
        indices = list(range(len(self.examples)))
        random.Random(seed).shuffle(indices)
        n_train = max(1, int(len(indices) * train_fraction))
        n_val = int(len(indices) * val_fraction)
        if len(indices) >= 3:
            n_val = max(1, n_val)
            n_train = min(n_train, len(indices) - n_val - 1)
        assignments = {i: "test" for i in indices}
        for i in indices[:n_train]: assignments[i] = "train"
        for i in indices[n_train:n_train + n_val]: assignments[i] = "val"
        return WaveDataset(tuple(WaveExample(x.inputs, x.target, assignments[i], x.mask, x.id)
                                for i, x in enumerate(self.examples)))


class WaveWrapper:
    """Train/evaluate/predict facade around a native ``WaveTrainer`` instance."""

    def __init__(self, model: Any):
        self.model = model

    @classmethod
    def create(cls, nodes: int, dimension: int = 1) -> "WaveWrapper":
        import ae_mind_pybind as ae
        return cls(ae.WaveTrainer(nodes, dimension))

    @classmethod
    def load(cls, path: str | Path) -> "WaveWrapper":
        return cls(load_checkpoint(path))

    def _validate_model(self, dataset: WaveDataset) -> None:
        width = len(self.model.coefficients) * int(self.model.vector_dimension)
        if dataset.width != width:
            raise ValueError(f"dataset width {dataset.width} does not match model width {width}")

    @staticmethod
    def _mask(example: WaveExample, width: int) -> list[float]:
        return list(example.mask or (1.0,) * width)

    def predict(self, inputs: Sequence[Sequence[float]]) -> list[float]:
        return list(self.model.predict([list(map(float, tick)) for tick in inputs]))

    def evaluate(self, dataset: WaveDataset, split: str = "test") -> dict[str, float | int]:
        self._validate_model(dataset)
        examples = dataset.split(split)
        if not examples:
            raise ValueError(f"dataset has no {split} examples")
        if any(x.mask is not None and not any(x.mask) for x in examples):
            raise ValueError(f"{split} contains an all-zero mask; independent targets are required")
        losses = [float(self.model.loss_masked([list(t) for t in x.inputs], list(x.target), self._mask(x, dataset.width)))
                  for x in examples]
        mean = sum(losses) / len(losses)
        mse = 2 * mean / dataset.width
        return {"count": len(losses), "loss": mean, "mse": mse, "rmse": math.sqrt(mse)}

    def fit(self, dataset: WaveDataset, *, epochs: int = 100, learning_rate: float = .04,
            max_gradient_norm: float = .5, patience: int = 10, min_delta: float = 0.0,
            checkpoint: str | Path | None = None) -> list[dict[str, Any]]:
        self._validate_model(dataset)
        train = dataset.split("train")
        if not train:
            raise ValueError("dataset must contain a train split")
        if any(x.mask is not None and not any(x.mask) for x in dataset.examples):
            raise ValueError("dataset contains an all-zero mask; independent targets are required before fit")
        if epochs < 1 or learning_rate <= 0 or max_gradient_norm <= 0 or patience < 0 or min_delta < 0:
            raise ValueError("invalid fit options")
        monitor_split = "val" if dataset.split("val") else "train"
        best = math.inf
        stale = 0
        history: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="wave-wrapper-") as temp_dir:
            best_path = Path(temp_dir) / "best.json"
            for epoch in range(1, epochs + 1):
                for example in train:
                    self.model.train_masked([list(t) for t in example.inputs], list(example.target),
                                            self._mask(example, dataset.width), learning_rate, max_gradient_norm)
                row: dict[str, Any] = {"epoch": epoch}
                for split in _SPLITS:
                    if dataset.split(split): row[split] = self.evaluate(dataset, split)
                history.append(row)
                score = float(row[monitor_split]["loss"])
                if score < best - min_delta:
                    best, stale = score, 0
                    save_checkpoint(self.model, best_path)
                else:
                    stale += 1
                    if stale > patience:
                        break
            if best_path.exists():
                self.model = load_checkpoint(best_path)
        if checkpoint is not None:
            save_checkpoint(self.model, checkpoint)
        return history

    def save_checkpoint(self, path: str | Path) -> None:
        save_checkpoint(self.model, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--dimension", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()
    dataset = WaveDataset.from_json(args.dataset)
    wrapper = WaveWrapper.create(args.nodes, args.dimension)
    history = wrapper.fit(dataset, epochs=args.epochs, patience=args.patience, checkpoint=args.checkpoint)
    print(json.dumps({"epochs": len(history), "test": wrapper.evaluate(dataset, "test")}, indent=2))


if __name__ == "__main__":
    main()
