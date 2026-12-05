import json
from pathlib import Path
import tempfile
import unittest

from tools.prepare_wave_science import WIDTH, fallback_features, prepare, split_for


class PrepareWaveScienceTests(unittest.TestCase):
    def record(self, ident, group=None, topics=None):
        provenance = {"fixture": True}
        if group:
            provenance["document_group"] = group
        return {
            "id": ident, "title": "A scientific paper", "abstract": "A short abstract.",
            "topics": topics or ["physics"], "license": "cc-by-4.0",
            "provenance": provenance,
        }

    def write_input(self, directory, records):
        path = directory / "input.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        return path

    def test_fallback_is_fixed_finite_and_deterministic(self):
        values = fallback_features("Café 123.")
        self.assertEqual(len(values), WIDTH)
        self.assertEqual(values, fallback_features("Café 123."))
        self.assertTrue(all(isinstance(value, float) and value == value for value in values))

    def test_shape_provenance_and_held_out_mask(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = self.write_input(root, [self.record(str(index), group=str(index)) for index in range(20)])
            metadata = prepare(source, root / "out", seed="test", text_rights_verified=True)
            rows = [json.loads(line) for line in (root / "out" / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(metadata["width"], WIDTH)
            self.assertEqual(len(rows), 20)
            for row in rows:
                self.assertEqual(len(row["inputs"]), 1)
                self.assertEqual(len(row["inputs"][0]), WIDTH)
                self.assertEqual(len(row["target"]), WIDTH)
                self.assertEqual(len(row["mask"]), WIDTH)
                self.assertIn("record_provenance", row["provenance"])
                if row["split"] == "train":
                    self.assertEqual(sum(row["mask"]), WIDTH)
                    self.assertEqual(row["label_status"], "weak_metadata_topics")
                else:
                    self.assertEqual(sum(row["mask"]), 0)
                    self.assertEqual(sum(row["target"]), 0)
                    self.assertEqual(row["label_status"], "held_out_masked")

    def test_rights_license_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            unknown = self.record("unknown")
            unknown["license"] = "unknown"
            source = self.write_input(root, [self.record("allowed"), unknown])
            with self.assertRaisesRegex(ValueError, "text-rights-verified"):
                prepare(source, root / "out")
            metadata = prepare(source, root / "out", text_rights_verified=True)
            self.assertEqual(metadata["rejected_license_counts"], {"unknown": 1})
            self.assertFalse(metadata["runtime_compatibility"]["runtime_ready"])
            rows = (root / "out" / "samples.jsonl").read_text()
            self.assertNotIn('"id":"unknown"', rows)
            with self.assertRaises(FileExistsError):
                prepare(source, root / "out", text_rights_verified=True)
            self.assertEqual(rows, (root / "out" / "samples.jsonl").read_text())

    def test_group_is_never_split_and_output_is_reproducible(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            records = [self.record("a", "same"), self.record("b", "same"), self.record("c", "other")]
            source = self.write_input(root, records)
            prepare(source, root / "one", seed="same-seed", text_rights_verified=True)
            prepare(source, root / "two", seed="same-seed", text_rights_verified=True)
            one = (root / "one" / "samples.jsonl").read_bytes()
            two = (root / "two" / "samples.jsonl").read_bytes()
            self.assertEqual(one, two)
            rows = [json.loads(line) for line in one.splitlines()]
            self.assertEqual(rows[0]["split"], rows[1]["split"])
            self.assertIn(split_for("explicit:same", "same-seed"), {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()
