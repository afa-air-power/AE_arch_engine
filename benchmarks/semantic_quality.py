"""Small, implementation-independent semantic diagnostic evaluation."""
import argparse
import importlib
import json
from pathlib import Path

FIELDS = ("negation_markers", "modality", "concepts")
DEFAULT_CASES = Path(__file__).with_name("semantic_quality_cases.jsonl")


def _validate_result(value, context):
    if not isinstance(value, dict):
        raise ValueError(f"{context}: expected a dict")
    for field in FIELDS:
        if field not in value:
            raise ValueError(f"{context}: missing {field}")
        item = value[field]
        if field == "modality":
            if not isinstance(item, str) or not item:
                raise ValueError(f"{context}: modality must be a nonempty string")
        elif (not isinstance(item, list) or
              any(not isinstance(x, str) or not x for x in item) or
              len(item) != len(set(item))):
            raise ValueError(f"{context}: {field} must be a list of unique nonempty strings")


def load_cases(path=DEFAULT_CASES):
    cases = []
    ids = set()
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(case, dict):
                raise ValueError(f"line {line_number}: expected an object")
            for key in ("id", "category", "text"):
                if not isinstance(case.get(key), str) or not case[key].strip():
                    raise ValueError(f"line {line_number}: invalid {key}")
            if case["id"] in ids:
                raise ValueError(f"line {line_number}: duplicate id {case['id']}")
            ids.add(case["id"])
            _validate_result(case.get("expected"), f"line {line_number} expected")
            cases.append(case)
    if not cases:
        raise ValueError("corpus is empty")
    return cases


def evaluate(analyze, cases):
    """Return exact-match scores and detailed errors; adapter failures propagate."""
    if not cases:
        raise ValueError("corpus is empty")
    groups = {}
    errors = []
    for case in cases:
        actual = analyze(case["text"])
        _validate_result(actual, f"case {case['id']} adapter output")
        expected = case["expected"]
        mismatches = {}
        for field in FIELDS:
            same = (actual[field] == expected[field] if field == "modality" else
                    set(actual[field]) == set(expected[field]))
            if not same:
                mismatches[field] = {"expected": expected[field], "actual": actual[field]}
        group = groups.setdefault(case["category"], {"total": 0, "exact": 0, "field_correct": dict.fromkeys(FIELDS, 0)})
        group["total"] += 1
        group["exact"] += not mismatches
        for field in FIELDS:
            group["field_correct"][field] += field not in mismatches
        if mismatches:
            errors.append({"id": case["id"], "category": case["category"], "text": case["text"], "fields": mismatches})
    def summarize(group):
        total = group["total"]
        return {**group, "exact_accuracy": group["exact"] / total,
                "field_accuracy": {field: group["field_correct"][field] / total for field in FIELDS}}
    overall = {"total": sum(g["total"] for g in groups.values()),
               "exact": sum(g["exact"] for g in groups.values()),
               "field_correct": {field: sum(g["field_correct"][field] for g in groups.values()) for field in FIELDS}}
    return {"overall": summarize(overall), "categories": {name: summarize(group) for name, group in sorted(groups.items())}, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", help="Python module:function accepting text and returning a dict")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    args = parser.parse_args()
    module, separator, name = args.adapter.partition(":")
    if not separator or not module or not name:
        parser.error("adapter must have the form module:function")
    analyze = getattr(importlib.import_module(module), name)
    print(json.dumps(evaluate(analyze, load_cases(args.cases)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
