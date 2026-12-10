import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.semantic_quality import evaluate, load_cases


class SemanticQualityTests(unittest.TestCase):
    def test_gold_and_perfect_adapter(self):
        cases = load_cases()
        answers = {case["text"]: case["expected"] for case in cases}
        self.assertEqual(len(answers), len(cases))
        result = evaluate(answers.__getitem__, cases)
        self.assertEqual(result["overall"]["exact_accuracy"], 1)
        self.assertFalse(result["errors"])
        self.assertEqual(set(result["categories"]), {"negation", "modality", "concepts", "combined"})

    def test_exact_errors_and_category_scores(self):
        cases = load_cases()
        answers = {case["text"]: dict(case["expected"]) for case in cases}
        answers["The cat sees the dog."]["concepts"] = ["cat", "bird"]
        answers["The cat may not see the dog."]["concepts"] = ["dog", "cat"]
        result = evaluate(answers.__getitem__, cases)
        self.assertEqual(result["overall"]["exact"], len(cases) - 1)
        self.assertEqual(result["categories"]["concepts"]["exact_accuracy"], 0.5)
        self.assertEqual(result["errors"], [{"id": "two_concepts", "category": "concepts", "text": "The cat sees the dog.", "fields": {"concepts": {"expected": ["cat", "dog"], "actual": ["cat", "bird"]}}}])

    def test_invalid_adapter_and_empty_corpus(self):
        with self.assertRaisesRegex(ValueError, "missing modality"):
            evaluate(lambda _: {"negation_markers": []}, load_cases())
        with self.assertRaisesRegex(ValueError, "unique"):
            evaluate(lambda _: {"negation_markers": [], "modality": "assertion", "concepts": ["cat", "cat"]}, load_cases())
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate(lambda _: {}, [])

    def test_invalid_corpus(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            case = load_cases()[0]
            path.write_text(json.dumps(case) + "\n" + json.dumps(case) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                load_cases(path)
            path.write_text("not json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1: invalid JSON"):
                load_cases(path)


if __name__ == "__main__":
    unittest.main()
