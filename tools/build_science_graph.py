#!/usr/bin/env python3
"""Build a small, reproducible graph from normalized document metadata.

Input is JSONL, not full articles. Output consists of nodes.jsonl, edges.jsonl,
and samples.jsonl. Topic labels are weak metadata labels, not root/route targets.
Citation edges can leak information across document splits; remove cross-split
edges or build split-specific graphs before evaluating a model.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

# Conservative allowlist: an unrecognized license is not treated as permissive.
OPEN_LICENSES = {"cc0-1.0", "cc-by-4.0", "cc-by-3.0", "cc-by-sa-4.0", "cc-by-sa-3.0", "public-domain"}
NONCOMMERCIAL_LICENSES = {"cc-by-nc-4.0", "cc-by-nc-3.0", "cc-by-nc-sa-4.0", "cc-by-nc-sa-3.0", "cc-by-nc-nd-4.0", "cc-by-nc-nd-3.0"}
MAX_LINE_BYTES = 2_000_000
MAX_DOCUMENTS = 100_000
MAX_ITEMS = 10_000


def split_for(document_id, seed="0"):
    digest = hashlib.sha256(json.dumps([seed, document_id], ensure_ascii=False, separators=(",", ":")).encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10000
    return "train" if bucket < 8000 else "val" if bucket < 9000 else "test"


def _key(kind, value):
    return kind + ":" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _text(value, field, allow_empty=False):
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise ValueError(f"{field} must be a {'string' if allow_empty else 'nonempty string'}")
    return value.strip()


def normalize(raw):
    if not isinstance(raw, dict):
        raise ValueError("document must be an object")
    required = {"id", "title", "abstract", "topics", "references", "source", "license"}
    missing = required - raw.keys()
    if missing:
        raise ValueError("missing fields: " + ", ".join(sorted(missing)))
    doc = {field: _text(raw[field], field, field in ("abstract", "title")) for field in ("id", "title", "abstract", "source", "license")}
    doc["license"] = doc["license"].lower()
    doc["retrieved_at"] = raw.get("retrieved_at")
    doc["license_uncertainty"] = raw.get("license_uncertainty")
    doc["metadata_license"] = raw.get("metadata_license")
    doc["provenance"] = raw.get("provenance")
    # Generic API codes do not identify a version; retain them unchanged.
    for field in ("topics", "references"):
        values = raw[field]
        if not isinstance(values, list) or len(values) > MAX_ITEMS:
            raise ValueError(f"{field} must be a list of at most {MAX_ITEMS} strings")
        doc[field] = sorted({_text(value, field) for value in values})
    return doc


def license_allowed(license_id, allow_unknown=False, allow_noncommercial=False):
    if license_id in OPEN_LICENSES:
        return True
    if license_id in NONCOMMERCIAL_LICENSES or "-nc" in license_id.lower() or "noncommercial" in license_id.lower():
        return allow_noncommercial
    return allow_unknown


def build(input_path, output_dir, *, seed="0", include_abstract=False,
          allow_unknown=False, allow_noncommercial=False, max_documents=MAX_DOCUMENTS):
    if not 1 <= max_documents <= MAX_DOCUMENTS:
        raise ValueError(f"max_documents must be between 1 and {MAX_DOCUMENTS}")
    output_dir = Path(output_dir)
    if any((output_dir / name).resolve() == Path(input_path).resolve() for name in ("nodes.jsonl", "edges.jsonl", "samples.jsonl")):
        raise ValueError("input must not be an output file")
    docs = {}
    with Path(input_path).open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            if line_number > MAX_DOCUMENTS * 10:
                raise ValueError("input exceeds line limit")
            if len(line) > MAX_LINE_BYTES:
                raise ValueError(f"line {line_number}: exceeds {MAX_LINE_BYTES} bytes")
            try:
                doc = normalize(json.loads(line))
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(f"line {line_number}: {exc}") from exc
            previous = docs.get(doc["id"])
            if previous is not None and previous != doc:
                raise ValueError(f"line {line_number}: conflicting duplicate id {doc['id']!r}")
            docs[doc["id"]] = doc
            if len(docs) > max_documents:
                raise ValueError(f"input exceeds max_documents ({max_documents})")

    docs = {key: doc for key, doc in docs.items() if license_allowed(doc["license"], allow_unknown, allow_noncommercial)}
    nodes, edges, samples = {}, [], []
    for doc_id in sorted(docs):
        doc = docs[doc_id]
        document_node = _key("document", doc_id)
        split = split_for(doc_id, seed)
        provenance = {"document_id": doc_id, "source": doc["source"], "license": doc["license"],
                      "retrieved_at": doc["retrieved_at"], "license_uncertainty": doc["license_uncertainty"],
                      "metadata_license": doc["metadata_license"], "upstream": doc["provenance"]}
        nodes[document_node] = {"id": document_node, "type": "document", "document_id": doc_id, "title": doc["title"], "split": split, "provenance": provenance}
        if include_abstract and doc["abstract"]:
            section = _key("section", doc_id)
            nodes[section] = {"id": section, "type": "section", "section": "abstract", "text": doc["abstract"], "split": split, "provenance": provenance}
            edges.append({"source": document_node, "target": section, "type": "has_section", "provenance": provenance})
        for topic in doc["topics"]:
            topic_node = _key("topic", topic)
            nodes[topic_node] = {"id": topic_node, "type": "topic", "name": topic}
            edges.append({"source": document_node, "target": topic_node, "type": "has_topic", "provenance": {**provenance, "field": "topics"}})
            if split == "train":
                samples.append({"document_id": doc_id, "document_node": document_node, "topic_node": topic_node, "label": topic, "label_kind": "weak_topic", "split": "train", "document_split": split, "provenance": {**provenance, "field": "topics"}})
        for reference in doc["references"]:
            if reference in docs:
                edges.append({"source": document_node, "target": _key("document", reference), "type": "cites", "provenance": {**provenance, "field": "references"}})

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, records in (("nodes.jsonl", [nodes[key] for key in sorted(nodes)]), ("edges.jsonl", edges), ("samples.jsonl", samples)):
        with (output_dir / filename).open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    return {"documents": len(docs), "nodes": len(nodes), "edges": len(edges), "samples": len(samples)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="normalized document JSONL")
    parser.add_argument("output_dir", help="directory for nodes, edges and samples JSONL")
    parser.add_argument("--seed", default="0", help="document split hash seed")
    parser.add_argument("--include-abstract", action="store_true", help="include an abstract section when present; not full article text")
    parser.add_argument("--allow-unknown-license", action="store_true", help="include licenses outside the recognized lists")
    parser.add_argument("--allow-noncommercial", action="store_true", help="include recognized noncommercial licenses")
    parser.add_argument("--max-documents", type=int, default=MAX_DOCUMENTS)
    args = parser.parse_args(argv)
    try:
        result = build(args.input, args.output_dir, seed=args.seed, include_abstract=args.include_abstract,
                       allow_unknown=args.allow_unknown_license, allow_noncommercial=args.allow_noncommercial,
                       max_documents=args.max_documents)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("Warning: citation edges can leak information across document splits; use split-specific graphs for evaluation.", file=sys.stderr)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
