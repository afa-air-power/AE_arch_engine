import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/visualize_wave_experiment.py"


def run_plot(source, output):
    return subprocess.run([sys.executable, str(SCRIPT), str(source), "-o", str(output)], capture_output=True, text=True)


def test_current_results(tmp_path):
    result = run_plot(ROOT / "docs/wave_topology_experiment_results.json", tmp_path)
    assert result.returncode == 0, result.stderr
    paths = list(tmp_path.glob("*.svg"))
    assert len(list(tmp_path.glob("run_*.svg"))) == 24
    assert (tmp_path / "validation_comparison.svg").exists()
    assert list(tmp_path.glob("cross_weight_*.svg"))
    for path in paths:
        ET.parse(path)


def test_future_variants_and_missing_values(tmp_path):
    data = {"results": [{"variant": "new <variant>", "history": [
        {"epoch": 1, "train_loss": 0, "validation_loss": 2},
        {"epoch": 2, "train_loss": float("nan")},
        {"epoch": 3, "train_loss": -1}],
        "final": {"validation": {"loss": 0}}}],
        "summary": [{"variant": "new <variant>", "cross_lane_weight": 0.1, "validation_loss_mean": 2}]}
    source = tmp_path / "input.json"
    source.write_text(json.dumps(data))
    out = tmp_path / "plots"
    result = run_plot(source, out)
    assert result.returncode == 0, result.stderr
    for path in out.glob("*.svg"):
        ET.parse(path)
    assert "new &lt;variant&gt;" in (out / "run_001.svg").read_text()
    assert "nan" not in (out / "run_001.svg").read_text().lower()


def test_invalid_or_empty_input(tmp_path):
    source = tmp_path / "input.json"
    source.write_text('{"results": []}')
    result = run_plot(source, tmp_path / "out")
    assert result.returncode != 0
    assert "No plottable data" in result.stderr
    source.write_text('{')
    result = run_plot(source, tmp_path / "out")
    assert result.returncode != 0
    assert "error:" in result.stderr
