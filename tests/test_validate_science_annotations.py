import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.validate_science_annotations import validate


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


class ValidateScienceAnnotationsTests(unittest.TestCase):
    def build(self, root):
        source = root / "source.jsonl"
        documents = [
            {"id": "a", "title": "A", "abstract": "graph paper"},
            {"id": "b", "title": "B", "abstract": ""},
        ]
        source.write_text("".join(json.dumps(row) + "\n" for row in documents), encoding="utf-8")
        observations = write_json(root / "observations.json", {
            "samples": [{"id": "a", "split": "train"}, {"id": "b", "split": "test"}]
        })
        annotation = {
            "format": "science-manual-annotations-v1",
            "name": "fixture",
            "annotator": "assistant-independent-v1",
            "human_verified": False,
            "review_status": "pending_human_audit",
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "label_schema": ["graph", "text"],
            "samples": [
                {"id": "a", "title": "A", "split": "train", "labels": ["graph"], "confidence": 0.9,
                 "evidence": "graph", "flags": [], "related_ids": [],
                 "near_duplicate_group": None, "notes": None},
                {"id": "b", "title": "B", "split": "test", "labels": ["text"], "confidence": 0.7,
                 "evidence": "title", "flags": ["missing_abstract"], "related_ids": [],
                 "near_duplicate_group": None, "notes": None},
            ],
        }
        path = write_json(root / "annotations.json", annotation)
        return path, observations, source, annotation

    def test_valid_annotation_and_source_hash(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path, observations, source, _annotation = self.build(root)
            report = validate(path, observations_path=observations, source_path=source)
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["counts"]["samples"], 2)
            self.assertIn("assistant-produced", " ".join(report["warnings"]))

    def test_duplicate_id_and_unknown_label_fail(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path, observations, source, annotation = self.build(root)
            annotation["samples"][1]["id"] = "a"
            annotation["samples"][1]["labels"] = ["unknown"]
            write_json(path, annotation)
            report = validate(path, observations_path=observations, source_path=source)
            self.assertFalse(report["valid"])
            self.assertTrue(any("duplicate id" in error for error in report["errors"]))

    def test_split_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path, observations, source, annotation = self.build(root)
            annotation["samples"][1]["split"] = "val"
            write_json(path, annotation)
            report = validate(path, observations_path=observations, source_path=source)
            self.assertFalse(report["valid"])
            self.assertTrue(any("split mismatch" in error for error in report["errors"]))

    def test_human_verified_requires_reviewer(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path, observations, source, annotation = self.build(root)
            annotation["human_verified"] = True
            write_json(path, annotation)
            report = validate(path, observations_path=observations, source_path=source,
                              require_human=True)
            self.assertFalse(report["valid"])
            self.assertTrue(any("reviewed_by" in error for error in report["errors"]))

    def test_near_duplicate_cross_split_flags(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path, observations, source, annotation = self.build(root)
            for row in annotation["samples"]:
                row["near_duplicate_group"] = "same-work"
                row["flags"] = ["near_duplicate", "cross_split_near_duplicate"]
            annotation["samples"][1]["flags"].append("missing_abstract")
            annotation["samples"][0]["related_ids"] = ["b"]
            annotation["samples"][1]["related_ids"] = ["a"]
            write_json(path, annotation)
            report = validate(path, observations_path=observations, source_path=source)
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(len(report["cross_split_near_duplicate_ids"]), 2)


if __name__ == "__main__":
    unittest.main()
