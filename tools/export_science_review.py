#!/usr/bin/env python3
"""Render a human review worksheet for an independent science annotation wave.

The worksheet is read-only: reviewers mark accept/change in their own copy and
the reviewed labels are stored as a separate file. It never sets
human_verified=true.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def render(annotation_path: str | Path, observations_path: str | Path | None = None,
           splits: tuple[str, ...] = ("train", "val", "test"), max_query: int = 1200) -> str:
    annotations = _load(Path(annotation_path))
    rows = annotations.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("annotation file has no samples")
    observed = {}
    if observations_path is not None:
        manifest = _load(Path(observations_path))
        observed = {row["id"]: row for row in manifest.get("samples", [])
                    if isinstance(row, dict) and "id" in row}
    selected = [row for row in rows if row.get("split") in splits]
    selected.sort(key=lambda row: (row.get("split", ""), row.get("title", ""), row.get("id", "")))
    lines = [
        "# Science annotation review",
        "",
        f"- source: `{annotations.get('name')}`",
        f"- annotator: `{annotations.get('annotator')}`",
        f"- human_verified: `{annotations.get('human_verified')}`",
        f"- review_status: `{annotations.get('review_status')}`",
        f"- records: {len(selected)} ({', '.join(splits)})",
        "",
        "Mark one box per record. On `change`, write the corrected labels in the",
        "same comma-separated form. Save reviewed labels as a separate file and",
        "set `human_verified`, `reviewed_by` and `reviewed_at` only after the",
        "second pass is complete.",
        "",
    ]
    for row in selected:
        ident = row.get("id", "")
        lines.extend([
            f"## [{row.get('split')}] {row.get('title') or ident}",
            "",
            f"- id: `{ident}`",
            f"- year: `{row.get('year')}`",
            f"- labels: {', '.join(f'`{label}`' for label in row.get('labels', []))}",
            f"- confidence: `{row.get('confidence')}`",
            f"- evidence: {row.get('evidence')}",
            f"- flags: {', '.join(row.get('flags') or []) or 'none'}",
        ])
        if row.get("notes"):
            lines.append(f"- notes: {row['notes']}")
        observation = observed.get(ident)
        if observation and observation.get("query"):
            query = " ".join(str(observation["query"]).split())
            if len(query) > max_query:
                query = query[:max_query].rstrip() + " ..."
            lines.extend(["", f"> {query}"])
        lines.extend([
            "",
            "- [ ] accept",
            "- [ ] change to: ",
            "- [ ] exclude",
            "",
        ])
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--split", action="append", choices=("train", "val", "test"))
    parser.add_argument("--max-query", type=int, default=1200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    splits = tuple(args.split) if args.split else ("train", "val", "test")
    try:
        text = render(args.annotations, args.observations, splits=splits, max_query=args.max_query)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
