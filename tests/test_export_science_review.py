import json
from pathlib import Path
import tempfile
import unittest

from tools.export_science_review import render


class ExportScienceReviewTests(unittest.TestCase):
    def test_render_filters_splits_and_keeps_provenance(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            annotations = {
                "format": "science-manual-annotations-v1",
                "name": "fixture",
                "annotator": "fixture",
                "human_verified": False,
                "review_status": "pending_human_audit",
                "samples": [
                    {"id": "a", "title": "Alpha", "year": 2024, "split": "val",
                     "labels": ["graph"], "confidence": 0.9, "evidence": "a",
                     "flags": [], "related_ids": [], "near_duplicate_group": None, "notes": None},
                    {"id": "b", "title": "Beta", "year": 2024, "split": "train",
                     "labels": ["text"], "confidence": 0.8, "evidence": "b",
                     "flags": [], "related_ids": [], "near_duplicate_group": None, "notes": None},
                ],
            }
            observations = {"samples": [{"id": "a", "query": "alpha abstract"}]}
            annotation_path = root / "annotations.json"
            observation_path = root / "observations.json"
            annotation_path.write_text(json.dumps(annotations), encoding="utf-8")
            observation_path.write_text(json.dumps(observations), encoding="utf-8")
            text = render(annotation_path, observation_path, splits=("val",))
            self.assertIn("## [val] Alpha", text)
            self.assertNotIn("## [train] Beta", text)
            self.assertIn("alpha abstract", text)
            self.assertIn("human_verified: `False`", text)


if __name__ == "__main__":
    unittest.main()
