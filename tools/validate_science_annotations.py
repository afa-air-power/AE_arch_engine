#!/usr/bin/env python3
"""Validate an independent manual annotation wave for science records.

The annotation file is deliberately separate from the OpenAlex topic metadata:
it carries an explicit annotator, confidence, evidence and review status. This
tool checks schema, coverage, split consistency, near-duplicate grouping and
whether the source hash still matches. It never upgrades assistant annotations
to human-verified labels.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
FLAG_NAMES = {
    "missing_abstract", "near_duplicate", "cross_split_near_duplicate",
    "retraction_notice", "ambiguous",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate(annotation_path: str | Path, *, observations_path: str | Path | None = None,
             source_path: str | Path | None = None, require_human: bool = False) -> dict[str, Any]:
    annotation_path = Path(annotation_path)
    payload = _load_json(annotation_path)
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(payload, dict):
        raise ValueError("annotation file must be a JSON object")
    if payload.get("format") != "science-manual-annotations-v1":
        errors.append("format must be 'science-manual-annotations-v1'")
    schema = payload.get("label_schema")
    if (not isinstance(schema, list) or not schema or
            any(not _nonempty_string(label) for label in schema) or len(set(schema)) != len(schema)):
        errors.append("label_schema must be a nonempty list of distinct strings")
        schema = []
    schema_set = set(schema)
    if payload.get("human_verified") is True:
        if not _nonempty_string(payload.get("reviewed_by")) or not _nonempty_string(payload.get("reviewed_at")):
            errors.append("human_verified=true requires reviewed_by and reviewed_at")
    else:
        if payload.get("human_verified") is not False:
            errors.append("human_verified must be explicitly true or false")
        if payload.get("annotator") == "assistant-independent-v1":
            warnings.append("annotations are assistant-produced; human review is still pending")
    if require_human and payload.get("human_verified") is not True:
        errors.append("require_human=True but human_verified is not true")

    rows = payload.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("samples must be a nonempty list")

    seen: dict[str, dict[str, Any]] = {}
    near_duplicates: dict[str, list[str]] = defaultdict(list)
    label_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    for index, row in enumerate(rows):
        where = f"sample {index}"
        if not isinstance(row, dict):
            errors.append(f"{where}: expected object")
            continue
        ident = row.get("id")
        if not _nonempty_string(ident):
            errors.append(f"{where}: id must be a nonempty string")
            continue
        ident = ident.strip()
        if ident in seen:
            errors.append(f"{where}: duplicate id {ident!r}")
            continue
        if not _nonempty_string(row.get("title")):
            errors.append(f"{where}: title must be a nonempty string")
        seen[ident] = row
        split = row.get("split")
        if split not in SPLITS:
            errors.append(f"{where}: invalid split {split!r}")
        else:
            split_counts[split] += 1
        labels = row.get("labels")
        if (not isinstance(labels, list) or not labels or
                any(not _nonempty_string(label) for label in labels) or len(set(labels)) != len(labels)):
            errors.append(f"{where}: labels must be a nonempty list of distinct strings")
        else:
            unknown = sorted(set(labels) - schema_set)
            if unknown:
                errors.append(f"{where}: unknown labels {unknown}")
            label_counts.update(labels)
        confidence = row.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0.0 <= float(confidence) <= 1.0:
            errors.append(f"{where}: confidence must be a number in [0, 1]")
        if not _nonempty_string(row.get("evidence")):
            errors.append(f"{where}: evidence must be a nonempty string")
        flags = row.get("flags")
        if not isinstance(flags, list) or any(flag not in FLAG_NAMES for flag in flags) or len(set(flags)) != len(flags):
            errors.append(f"{where}: flags must be a distinct subset of {sorted(FLAG_NAMES)}")
        related = row.get("related_ids")
        if not isinstance(related, list) or any(not _nonempty_string(value) for value in related):
            errors.append(f"{where}: related_ids must be a list of nonempty strings")
            related = []
        group = row.get("near_duplicate_group")
        if group is not None and not _nonempty_string(group):
            errors.append(f"{where}: near_duplicate_group must be null or a nonempty string")
        if group is not None:
            near_duplicates[group].append(ident)

    for group, members in near_duplicates.items():
        if len(members) < 2:
            errors.append(f"near-duplicate group {group!r} has fewer than two members")
        splits = {seen[member].get("split") for member in members if member in seen}
        cross_split = len(splits) > 1
        for member in members:
            row = seen.get(member)
            if row is None:
                continue
            expected = sorted(other for other in members if other != member)
            actual = sorted(row.get("related_ids") or [])
            if actual != expected:
                errors.append(f"near-duplicate group {group!r}: {member} related_ids mismatch")
            flags = set(row.get("flags") or [])
            if "near_duplicate" not in flags:
                errors.append(f"near-duplicate group {group!r}: {member} lacks near_duplicate flag")
            flagged_cross = "cross_split_near_duplicate" in flags
            if flagged_cross != cross_split:
                errors.append(f"near-duplicate group {group!r}: {member} cross_split flag mismatch")

    split_label_counts: dict[str, Counter[str]] = {split: Counter() for split in SPLITS}
    for row in seen.values():
        split = row.get("split")
        if split in SPLITS:
            split_label_counts[split].update(row.get("labels") or [])

    excluded_ids = sorted(ident for ident, row in seen.items()
                          if "retraction_notice" in set(row.get("flags") or []))
    cross_split_ids = sorted(ident for ident, row in seen.items()
                             if "cross_split_near_duplicate" in set(row.get("flags") or []))
    if excluded_ids:
        warnings.append(f"{len(excluded_ids)} retraction notices must be excluded from topic evaluation")
    if cross_split_ids:
        warnings.append(f"{len(cross_split_ids)} records belong to cross-split near-duplicate groups")
    rare = sorted(label for label, count in label_counts.items() if count < 3)
    if rare:
        warnings.append(f"labels with fewer than three positives: {rare}")

    if observations_path is not None:
        observations_path = Path(observations_path)
        manifest = _load_json(observations_path)
        observed = manifest.get("samples") if isinstance(manifest, dict) else None
        if not isinstance(observed, list) or not observed:
            errors.append("observations manifest has no samples")
        else:
            observed_ids = {row.get("id"): row.get("split") for row in observed if isinstance(row, dict)}
            missing = sorted(set(observed_ids) - set(seen))
            extra = sorted(set(seen) - set(observed_ids))
            if missing:
                errors.append(f"annotations missing {len(missing)} observed ids")
            if extra:
                errors.append(f"annotations contain {len(extra)} ids absent from observations")
            mismatched = sorted(ident for ident in set(seen) & set(observed_ids)
                                if seen[ident].get("split") != observed_ids[ident])
            if mismatched:
                errors.append(f"split mismatch for {len(mismatched)} ids: {mismatched[:5]}")

    source_hashes: dict[str, str] = {}
    if source_path is not None:
        source_path = Path(source_path)
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        source_hashes["actual"] = digest
        expected = payload.get("source_sha256")
        source_hashes["expected"] = expected if isinstance(expected, str) else None
        if expected != digest:
            errors.append("source_sha256 does not match the supplied source file")
        source_ids: set[str] = set()
        abstractions: dict[str, str] = {}
        source_titles: dict[str, str] = {}
        for line_number, line in enumerate(source_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"source line {line_number}: invalid JSON")
                continue
            if not isinstance(document, dict) or not _nonempty_string(document.get("id")):
                errors.append(f"source line {line_number}: missing id")
                continue
            ident = document["id"].strip()
            if ident in source_ids:
                warnings.append(f"source contains duplicate id {ident!r}")
            source_ids.add(ident)
            abstractions[ident] = str(document.get("abstract") or "")
            source_titles[ident] = str(document.get("title") or "")
        missing = sorted(source_ids - set(seen))
        extra = sorted(set(seen) - source_ids)
        if missing:
            errors.append(f"annotations missing {len(missing)} source ids")
        if extra:
            errors.append(f"annotations contain {len(extra)} ids absent from source")
        for ident in set(seen) & source_ids:
            flagged = "missing_abstract" in set(seen[ident].get("flags") or [])
            actually_missing = not abstractions[ident].strip()
            if flagged != actually_missing:
                errors.append(f"{ident}: missing_abstract flag does not match source")
            if seen[ident].get("title") != source_titles[ident]:
                errors.append(f"{ident}: title does not match source")

    report = {
        "format": "science-annotation-audit-v1",
        "valid": not errors,
        "human_verified": payload.get("human_verified"),
        "review_status": payload.get("review_status"),
        "annotator": payload.get("annotator"),
        "source_sha256": source_hashes or None,
        "counts": {
            "samples": len(seen),
            "split": dict(sorted(split_counts.items())),
            "labels": len(label_counts),
            "positives": sum(label_counts.values()),
            "mean_labels_per_sample": round(sum(label_counts.values()) / len(seen), 4) if seen else 0.0,
        },
        "label_counts": dict(sorted(label_counts.items())),
        "split_label_counts": {split: dict(sorted(counts.items())) for split, counts in split_label_counts.items()},
        "near_duplicate_groups": {group: sorted(members) for group, members in sorted(near_duplicates.items())},
        "excluded_ids": excluded_ids,
        "cross_split_near_duplicate_ids": cross_split_ids,
        "errors": errors,
        "warnings": warnings,
    }
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--require-human", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true", help="exit nonzero on validation errors")
    args = parser.parse_args(argv)
    try:
        report = validate(args.annotations, observations_path=args.observations,
                          source_path=args.source, require_human=args.require_human)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.strict and not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
