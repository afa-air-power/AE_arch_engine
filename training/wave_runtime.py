"""Load a native WaveTrainer checkpoint into the pybind AE runtime pipeline.

The checkpoint must have the exact wave topology and roles exported by the
pipeline. Loading validates before replacing any already-active parameters.
AEEnginePipeline itself must not be accessed concurrently without external
synchronization: inference mutates other engine components.
"""
from __future__ import annotations

from pathlib import Path

from .native_wave_checkpoint import load_checkpoint, save_checkpoint


def create_training_checkpoint(pipeline, path: str | Path) -> None:
    """Save a trainable baseline with the exact current runtime topology."""
    save_checkpoint(pipeline.make_wave_trainer(), path)


def load_into_pipeline(pipeline, path: str | Path) -> None:
    """Validate a checkpoint and atomically install its model parameters."""
    trainer = load_checkpoint(path)
    pipeline.apply_wave_trainer(trainer)
