"""Adapter from AE lexical diagnostics to the small semantic-quality harness.

Unobserved modality is 'unknown'; conflicting markers are 'mixed'. Neither is
an assertion about the scope or truth of the input.
"""
from __future__ import annotations

import ae_mind_pybind as ae


def analyze(text: str) -> dict:
    frame = ae.parse_semantic_frame(text)
    negatives = set()
    modalities = set()
    concepts = set()
    for item in frame.evidence:
        if item.kind == ae.SemanticEvidenceKind.NEGATION:
            negatives.add(text.encode("utf-8")[item.begin:item.end].decode("utf-8").lower())
        elif item.kind == ae.SemanticEvidenceKind.MODALITY:
            modalities.add(item.normalized)
        elif item.kind == ae.SemanticEvidenceKind.TERM:
            concepts.add(item.normalized)
    return {
        "negation_markers": sorted(negatives),
        "modality": next(iter(modalities)) if len(modalities) == 1 else ("mixed" if modalities else "unknown"),
        "concepts": sorted(concepts),
    }
