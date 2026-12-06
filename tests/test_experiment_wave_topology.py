"""Contract tests for the bounded topology experiment."""
import json
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_experiment_reproducible_shape(tmp_path):
    output = tmp_path / "results.json"
    env = os.environ.copy()
    build = ROOT / "build"
    env["PYTHONPATH"] = str(build) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([
        sys.executable, "training/experiment_wave_topology.py",
        "--seeds", "11", "22", "--epochs", "1", "--train-count", "2",
        "--val-count", "2", "--output", str(output),
    ], check=True, capture_output=True, text=True, env=env)
    report = json.loads(output.read_text())
    assert report["synthetic"] is True
    assert len(report["results"]) == 16
    assert {r["cross_lane_weight"] for r in report["results"]} == {0.0, 0.05}
    assert {r["d_mode"] for r in report["results"]} == {"none", "d1", "d2", "both"}
    assert all("seconds" in r and "validation" in r["final"] for r in report["results"])
