"""Small contract tests for deterministic TRIZ teacher preparation."""

from training.triz_wave_teacher import (
    build_triz_dataset,
    deterministic_algo_features,
    train_triz_teacher,
    triz_teacher_target,
)


CASES = [
    {"id": "a", "language": "en", "problem": "A hot bearing wears quickly", "split": "train",
     "contradiction": {"improves": "life", "worsens": "speed"}, "conditions": ["load"],
     "constraints": ["mass"], "expected_principle_ids": [1]},
    {"id": "b", "language": "en", "problem": "A cold bearing is too slow", "split": "validation",
     "contradiction": {"improves": "speed", "worsens": "heat"}, "conditions": ["load"],
     "constraints": ["mass"], "expected_principle_ids": [2]},
    {"id": "c", "language": "en", "problem": "A bearing must be both strong and light", "split": "test",
     "contradiction": {"improves": "strength", "worsens": "mass"}, "conditions": ["load"],
     "constraints": ["size"], "expected_principle_ids": [3]},
]


def test_features_and_targets_are_deterministic_and_bounded():
    assert deterministic_algo_features(CASES[0], 6) == deterministic_algo_features(CASES[0], 6)
    target = triz_teacher_target(CASES[0], 6)
    assert len(target) == 6
    assert all(-1.0 <= value <= 1.0 for value in target)


def test_dataset_has_independent_explicit_splits():
    class FakeFeatures:
        def extract(self, query):
            return [0.1] * 118
    first = build_triz_dataset(CASES, dimension=64, feature_extractor=FakeFeatures())
    second = build_triz_dataset(CASES, dimension=64, feature_extractor=FakeFeatures())
    assert first == second
    assert [x.id for x in first.split("train")] == ["a"]
    assert first.width == 64


def test_training_report_uses_mock_wrapper(monkeypatch, tmp_path):
    class FakeWrapper:
        def fit(self, dataset, **kwargs):
            assert len(dataset.split("train")) == 1
            return [{"epoch": 1}]

        def evaluate(self, dataset, split):
            return {"count": len(dataset.split(split)), "loss": 0.0, "mse": 0.0, "rmse": 0.0}

    class FakeFeatures:
        def extract(self, query):
            return [0.1] * 118
    monkeypatch.setattr("training.triz_wave_teacher.WaveWrapper.create", lambda nodes: FakeWrapper())
    checkpoint = tmp_path / "teacher.v1.json"
    report = tmp_path / "teacher.report.json"
    result = train_triz_teacher(CASES, checkpoint=checkpoint, report=report, dimension=64,
                                 epochs=1, feature_extractor=FakeFeatures())
    assert result["teacher"] == "deterministic-triz-v1"
    assert result["split_counts"] == {"train": 1, "val": 1, "test": 1}
    assert report.exists()
