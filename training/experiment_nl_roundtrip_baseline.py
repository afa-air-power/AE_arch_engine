"""Diagnostic baseline for NL round-trip and independent text re-inference.

This is deliberately *not* a wave-to-text experiment: the current verbalizer
consumes intent/morpheme mask, while the wave receives only intent[0].  The
second pipeline only checks whether generated text preserves the source
semantic clusters when parsed afresh.  A baseline WaveTrainer checkpoint is
created and loaded to make the two runtime instances independently initialized.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import ae_mind_pybind as ae

from training.native_wave_checkpoint import load_checkpoint, save_checkpoint
from training.wave_runtime import create_training_checkpoint, load_into_pipeline


CASES = (
    "граф знаний",
    "поток данных",
    "нейронный граф",
    "текст и число",
    "время и пространство",
    "программа и сеть",
    "graph knowledge",
    "flow text",
)
CLUSTERS = (1 << 20) - 1


def cluster_bits(mask: int) -> int:
    return (int(mask) >> 28) & CLUSTERS


def overlap(expected: int, observed: int) -> tuple[float, float]:
    expected = cluster_bits(expected)
    observed = cluster_bits(observed)
    both = (expected & observed).bit_count()
    return (
        1.0 if not expected else both / expected.bit_count(),
        1.0 if not observed else both / observed.bit_count(),
    )


def run(output: Path, checkpoint: Path) -> dict:
    source = ae.AEEnginePipeline(128, 6)
    independent = ae.AEEnginePipeline(128, 6)
    create_training_checkpoint(source, checkpoint)
    # Exercise the existing versioned checkpoint path without changing its API.
    load_into_pipeline(independent, checkpoint)

    rows = []
    for query in CASES:
        original = source.infer_with_control(query, ae.ControlContext(), False)
        text = original.natural_language
        reparsed = independent.infer_with_control(text.text, ae.ControlContext(), False)
        recall, precision = overlap(original.morpheme_mask, reparsed.morpheme_mask)
        rows.append({
            "query": query,
            "text": text.text,
            "source_cluster_mask": cluster_bits(original.morpheme_mask),
            "re_inferred_cluster_mask": cluster_bits(reparsed.morpheme_mask),
            "wave_enabled": bool(original.wave_trace.enabled),
            "wave_temperature": float(original.wave_temperature),
            "nl_cluster_recall": float(text.cluster_recall),
            "nl_cluster_precision": float(text.cluster_precision),
            "nl_consistent": bool(text.consistent),
            "nl_refinement_passes": int(text.refinement_passes),
            "text_reinference_cluster_recall": recall,
            "text_reinference_cluster_precision": precision,
            "text_reinference_consistent": recall >= 0.99 and precision >= 0.8,
        })

    def mean(name):
        return statistics.fmean(row[name] for row in rows)

    report = {
        "experiment": "nl_roundtrip_independent_text_reinference_baseline",
        "version": 1,
        "dataset": {"kind": "independent_fixed_small_set", "size": len(CASES), "seed": None},
        "limitations": [
            "The verbalizer does not decode WaveTrace; it consumes intent and morpheme mask.",
            "The wave currently receives intent[0], so these are not wave_to_text metrics.",
            "Text re-inference measures semantic preservation by a fresh pipeline, not causal wave influence.",
        ],
        "baseline_checkpoint": str(checkpoint),
        "aggregate": {
            "nl_cluster_recall": mean("nl_cluster_recall"),
            "nl_cluster_precision": mean("nl_cluster_precision"),
            "nl_consistent_rate": statistics.fmean(row["nl_consistent"] for row in rows),
            "nl_refinement_passes_mean": mean("nl_refinement_passes"),
            "text_reinference_cluster_recall": mean("text_reinference_cluster_recall"),
            "text_reinference_cluster_precision": mean("text_reinference_cluster_precision"),
            "text_reinference_consistent_rate": statistics.fmean(row["text_reinference_consistent"] for row in rows),
        },
        "cases": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("reports/nl_roundtrip_baseline.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/wave/nl-roundtrip-baseline.json"))
    args = parser.parse_args()
    report = run(args.output, args.checkpoint)
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
