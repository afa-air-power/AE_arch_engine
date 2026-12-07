import json

import pytest

pytest.importorskip("ae_mind_pybind")

from training.experiment_nl_roundtrip_baseline import run


def test_independent_text_reinference_baseline(tmp_path):
    report = run(tmp_path / "result.json", tmp_path / "baseline.json")
    assert report["dataset"]["size"] == 8
    assert report["limitations"]
    assert report["aggregate"]["nl_cluster_recall"] >= 0.99
    assert report["aggregate"]["nl_cluster_precision"] >= 0.99
    assert report["aggregate"]["text_reinference_cluster_recall"] >= 0.99
    assert report["aggregate"]["text_reinference_cluster_precision"] >= 0.99
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert len(saved["cases"]) == 8
