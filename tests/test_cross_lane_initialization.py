import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_cross_lane_conditions_and_training(tmp_path):
    output = tmp_path / "results.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "build") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "training/experiment_cross_lane_initialization.py",
                    "--seeds", "11", "--epochs", "1", "--train-count", "2",
                    "--val-count", "2", "--output", str(output)],
                   cwd=ROOT, env=env, check=True, capture_output=True, text=True)
    report = json.loads(output.read_text())
    assert len(report["results"]) == 16
    assert {r["condition"] for r in report["results"]} == {"absent", "zero", "float_min", "0.05"}
    for result in report["results"]:
        initial = result["initial_cross_lane_weights"]
        final = result["final_cross_lane_weights"]
        if result["condition"] == "absent":
            assert not initial and not final
        else:
            assert len(initial) == len(final) == 4
            assert all(e["weight"] == result["cross_lane_weight"] for e in initial)
            assert any(a["weight"] != b["weight"] for a, b in zip(initial, final))
