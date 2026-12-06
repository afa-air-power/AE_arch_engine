import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.evaluate_science_manual import (evaluate, lexical_features, runtime_groups,
                                           trace_features)


def write_fixture(root):
    labels = ["alpha", "beta", "gamma", "delta"]
    rng = np.random.default_rng(7)
    samples = []
    annotations = []
    for index in range(24):
        split = "train" if index < 16 else "val" if index < 20 else "test"
        active = index % len(labels)
        intent = [0.0] * 16
        for label_index in range(len(labels)):
            intent[label_index] = 1.0 if label_index == active else 0.0
            intent[label_index] += float(rng.normal(0.0, 0.03))
        path = [int((index * 7 + step) % 64) for step in range(3)]
        observations = {
            "id": f"id-{index}", "split": split,
            "query": f"paper {active} {labels[active]} graph science",
            "runtime_observed": {
                "intent_vector": intent,
                "wave_temperature": 0.5 + 0.01 * index,
                "matched_morphemes": index % 5,
                "centroid_id": index % 3,
                "centroid_hops": index % 4,
                "max_flow": 10 + index % 6,
                "path_bottleneck": index % 7,
                "optimal_path": path,
                "latency_us": 100.0 + index,
                "nl_consistent": index % 2 == 0,
            },
        }
        samples.append(observations)
        annotations.append({
            "id": f"id-{index}", "split": split, "labels": [labels[active]],
            "confidence": 0.9, "evidence": labels[active], "flags": [],
            "related_ids": [], "near_duplicate_group": None, "notes": None,
        })
    annotation_payload = {
        "format": "science-manual-annotations-v1",
        "name": "fixture",
        "annotator": "fixture",
        "human_verified": False,
        "review_status": "pending_human_audit",
        "label_schema": labels,
        "samples": annotations,
    }
    observation_payload = {"format": "fixture", "samples": samples}
    annotation_path = root / "annotations.json"
    observation_path = root / "observations.json"
    annotation_path.write_text(json.dumps(annotation_payload), encoding="utf-8")
    observation_path.write_text(json.dumps(observation_payload), encoding="utf-8")
    return annotation_path, observation_path


class EvaluateScienceManualTests(unittest.TestCase):
    def test_lexical_features_are_fixed_and_normalized(self):
        first = lexical_features("Knowledge graph neural network")
        second = lexical_features("Knowledge graph neural network")
        self.assertEqual(len(first), 512)
        self.assertEqual(first, second)
        self.assertAlmostEqual(sum(value * value for value in first), 1.0, places=9)

    def test_runtime_groups_have_expected_widths(self):
        row = {
            "runtime_observed": {
                "intent_vector": [0.0] * 16,
                "wave_temperature": 0.5, "matched_morphemes": 2,
                "centroid_id": 1, "centroid_hops": 2, "max_flow": 3,
                "path_bottleneck": 4, "optimal_path": [1, 2, 3],
                "latency_us": 10.0, "nl_consistent": True,
            }
        }
        groups = runtime_groups(row)
        self.assertEqual(len(groups["runtime_intent"]), 16)
        self.assertEqual(len(groups["runtime_scalars"]), 8)
        self.assertEqual(len(groups["runtime_path"]), 64)
        self.assertEqual(len(groups["runtime_all"]), 88)
        # Three ticks: 64 node values, 3 summary values, 4 context values,
        # 6 edge summaries; plus 5 context-command fields.
        self.assertEqual(len(groups["runtime_trace"]), 236)
        self.assertEqual(len(groups["runtime_plus_trace"]), 88 + 236)

    def test_trace_features_follow_exposed_trace(self):
        trace = {
            "enabled": True, "node_count": 2, "vector_dimension": 1,
            "ticks": [{
                "temperature": 0.5, "active_nodes": 1, "mean_abs_state": 0.25,
                "node_values": [1.0, -0.5], "context": [0.1],
                "edges": [{"source": 0, "destination": 1, "weight": 0.2,
                           "activity": -0.1, "feedback": True}],
            }],
            "final_node_values": [1.0, -0.5], "final_context": [0.1],
            "context_command": {"requested_root": 0, "spawn_parent": 0,
                                "spawn_strength": 0.2, "graph_shift": 0.1,
                                "confidence": 0.3},
        }
        values = trace_features({"wave_trace": trace})
        self.assertEqual(len(values), 236)
        self.assertEqual(values[:2], [1.0, -0.5])
        self.assertEqual(values[64], 0.5)   # temperature
        self.assertEqual(values[65], 1.0)   # active nodes
        self.assertEqual(values[-5:], [0.0, 0.0, 0.2, 0.1, 0.3])

    def test_evaluate_returns_fixed_split_and_grouped_cv(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            annotation_path, observation_path = write_fixture(root)
            report = evaluate(annotation_path, observation_path, ridge=1.0, folds=4)
            self.assertEqual(report["format"], "ae-science-manual-readout-v1")
            self.assertEqual(report["label_count"], 4)
            self.assertEqual(report["fixed_split"]["counts"], {"train": 16, "val": 4, "test": 4})
            self.assertIn("runtime_all", report["fixed_split"]["features"])
            self.assertIn("runtime_trace", report["fixed_split"]["features"])
            self.assertIn("lexical", report["grouped_cv"]["features"])
            self.assertIn("runtime_trace", report["permutation_controls"]["features"])
            runtime = report["fixed_split"]["features"]["runtime_all"]["splits"]["test"]["micro_f1"]
            self.assertGreater(runtime, 0.7)


if __name__ == "__main__":
    unittest.main()
