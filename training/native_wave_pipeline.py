"""Reusable dataset and training wrapper for the bound native ``WaveTrainer``.

The module deliberately keeps the native model API small and explicit: datasets
contain complete sequences, targets, optional output masks, and an explicit
``train``/``val``/``test`` split.  No preprocessing or split inference is done
by the trainer, which makes the wrapper suitable for production experiments and
repeatable command-line runs.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .native_wave_checkpoint import load_checkpoint, save_checkpoint

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class WaveSample:
    """One native trainer example.

    ``inputs`` is a non-empty sequence of flattened node-major vectors;
    ``target`` and ``mask`` are flattened node-major vectors of equal length.
    The mask is binary and defaults to all ones.
    """

    inputs: tuple[tuple[float, ...], ...]
    target: tuple[float, ...]
    split: str
    mask: tuple[float, ...] | None = None
    sample_id: str | int | None = None

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if not self.inputs or any(not row for row in self.inputs):
            raise ValueError("inputs must be a non-empty sequence of non-empty vectors")
        width = len(self.inputs[0])
        if any(len(row) != width for row in self.inputs):
            raise ValueError("all input ticks must have the same width")
        if len(self.target) != width:
            raise ValueError("target width must equal input width")
        if self.mask is not None:
            if len(self.mask) != width or any(value not in (0.0, 1.0) for value in self.mask):
                raise ValueError("mask must be binary and match target width")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "WaveSample":
        required = {"inputs", "target", "split"}
        missing = required - set(value)
        if missing:
            raise ValueError(f"sample missing fields: {sorted(missing)}")
        inputs = tuple(tuple(float(x) for x in tick) for tick in value["inputs"])
        target = tuple(float(x) for x in value["target"])
        raw_mask = value.get("mask")
        mask = None if raw_mask is None else tuple(float(x) for x in raw_mask)
        return cls(inputs, target, str(value["split"]), mask, value.get("id"))

    def as_mapping(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "inputs": [list(tick) for tick in self.inputs],
            "target": list(self.target),
            "split": self.split,
        }
        if self.mask is not None:
            result["mask"] = list(self.mask)
        if self.sample_id is not None:
            result["id"] = self.sample_id
        return result


@dataclass(frozen=True)
class WaveDataset:
    samples: tuple[WaveSample, ...]

    def __post_init__(self) -> None:
        if not self.samples:
            raise ValueError("dataset must not be empty")
        widths = {len(sample.target) for sample in self.samples}
        if len(widths) != 1:
            raise ValueError("all samples must have the same flattened width")
        if not all(sample.inputs[0] for sample in self.samples):
            raise ValueError("sample vectors must not be empty")

    @classmethod
    def load(cls, path: str | Path) -> "WaveDataset":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_samples = data.get("samples") if isinstance(data, dict) else data
        if not isinstance(raw_samples, list):
            raise ValueError("dataset JSON must be a list or an object with 'samples'")
        return cls(tuple(WaveSample.from_mapping(item) for item in raw_samples))

    def by_split(self, split: str) -> tuple[WaveSample, ...]:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        return tuple(sample for sample in self.samples if sample.split == split)

    @property
    def width(self) -> int:
        return len(self.samples[0].target)


class NativeWavePipeline:
    """Train/evaluate/checkpoint facade over ``ae_mind_pybind.WaveTrainer``."""

    def __init__(self, model: Any):
        self.model = model

    @classmethod
    def create(cls, nodes: int, dimension: int = 1) -> "NativeWavePipeline":
        if nodes < 1 or dimension < 1:
            raise ValueError("nodes and dimension must be positive")
        import ae_mind_pybind as ae
        return cls(ae.WaveTrainer(nodes, dimension))

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "NativeWavePipeline":
        return cls(load_checkpoint(path))

    def _check_dataset(self, dataset: WaveDataset) -> None:
        expected = len(self.model.coefficients) * int(self.model.vector_dimension)
        if dataset.width != expected:
            raise ValueError(f"dataset width {dataset.width} does not match model width {expected}")

    def evaluate(self, dataset: WaveDataset, split: str = "test") -> dict[str, float | int]:
        self._check_dataset(dataset)
        samples = dataset.by_split(split)
        if not samples:
            raise ValueError(f"dataset has no {split} samples")
        losses = [float(self.model.loss_masked(list(s.inputs), list(s.target),
                                                list(s.mask or (1.0,) * dataset.width)))
                  for s in samples]
        mean_loss = sum(losses) / len(losses)
        return {"count": len(losses), "mean_loss": mean_loss,
                "mse": 2.0 * mean_loss / dataset.width,
                "rmse": (2.0 * mean_loss / dataset.width) ** 0.5}

    def evaluate_all(self, dataset: WaveDataset) -> dict[str, dict[str, float | int]]:
        return {split: self.evaluate(dataset, split) for split in SPLITS if dataset.by_split(split)}

    def train(self, dataset: WaveDataset, *, epochs: int = 1, learning_rate: float = 0.04,
              max_gradient_norm: float = 0.5, patience: int = 0) -> list[dict[str, Any]]:
        self._check_dataset(dataset)
        if epochs < 1 or learning_rate <= 0 or max_gradient_norm <= 0 or patience < 0:
            raise ValueError("epochs must be positive, patience non-negative, and optimizer values positive")
        train_samples = dataset.by_split("train")
        if not train_samples:
            raise ValueError("dataset has no train samples")
        history = []
        best_val = float("inf")
        stale = 0
        with tempfile.TemporaryDirectory(prefix="ae-wave-best-") as directory:
            best_path = Path(directory) / "best.json"
            for epoch in range(1, epochs + 1):
                for sample in train_samples:
                    self.model.train_masked(list(sample.inputs), list(sample.target),
                                            list(sample.mask or (1.0,) * dataset.width),
                                            learning_rate, max_gradient_norm)
                row: dict[str, Any] = {"epoch": epoch, "train": self.evaluate(dataset, "train")}
                for split in ("val", "test"):
                    if dataset.by_split(split):
                        row[split] = self.evaluate(dataset, split)
                history.append(row)
                score = float(row.get("val", row["train"])["mean_loss"])
                if score < best_val:
                    best_val, stale = score, 0
                    save_checkpoint(self.model, best_path)
                else:
                    stale += 1
                    if patience and stale >= patience:
                        break
            if best_path.exists():
                self.model = load_checkpoint(best_path)
        return history

    def save_checkpoint(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> None:
        save_checkpoint(self.model, path)
        if metadata is not None:
            meta_path = Path(str(path) + ".meta.json")
            meta_path.write_text(json.dumps(dict(metadata), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--dimension", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--max-gradient-norm", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=0)
    args = parser.parse_args()
    dataset = WaveDataset.load(args.dataset)
    pipeline = NativeWavePipeline.from_checkpoint(args.resume) if args.resume else NativeWavePipeline.create(args.nodes, args.dimension)
    history = pipeline.train(dataset, epochs=args.epochs, learning_rate=args.learning_rate,
                             max_gradient_norm=args.max_gradient_norm, patience=args.patience)
    pipeline.save_checkpoint(args.checkpoint, metadata={"epochs": args.epochs, "history": history})
    print(json.dumps({"checkpoint": str(args.checkpoint), "metrics": pipeline.evaluate_all(dataset)}, indent=2))


if __name__ == "__main__":
    main()
