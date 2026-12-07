import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "generate_neuron_diagram.py"

spec = importlib.util.spec_from_file_location("diagram", SCRIPT)
diagram = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagram)


def test_render_describes_default_topology():
    text = diagram.render(12, 6)
    assert text.startswith("%% GENERATED FILE")
    assert "Synchronous tick" in text
    assert "N0 INPUT" in text
    assert "feedback" in text
    assert "n0 -->|0.75 lane A| n1" in text
    assert "n0 -->|0.7 lane B| n2" in text
    assert "n1 -->|1.175494e-38 cross-lane| n4" in text
    assert "n2 -->|1.175494e-38 cross-lane| n3" in text
    assert "n3 -->|0.05 cross-lane| n6" not in text
    assert "n4 -->|0.05 cross-lane| n5" not in text
    assert "n3 -->|0.7 merge| n5" in text
    assert "nodes=12" in text


def test_edges_match_cpp_builder():
    source = r'''
#include "wave_architecture.hpp"
#include <cstdlib>
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    ae::mind::WaveArchitecture graph(std::stoull(argv[1]), 1, std::stoull(argv[2]));
    for (const auto& edge : graph.connections())
        std::cout << edge.source << ' ' << edge.destination << ' '
                  << edge.weight << ' ' << edge.feedback << '\n';
}
'''
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "edges"
        subprocess.run(["c++", "-std=c++23", "-pthread", "-I", str(ROOT / "include"),
                        "-x", "c++", "-", "-o", str(binary)], input=source, text=True, check=True)
        for nodes, group_size in [(n, 5) for n in range(1, 23)] + [(32, 16), (140, 16)]:
            output = subprocess.check_output([str(binary), str(nodes), str(group_size)], text=True)
            expected = {(int(a), int(b), round(float(weight), 4), bool(int(feedback)))
                        for a, b, weight, feedback in map(str.split, output.splitlines())}
            text = diagram.render(nodes, group_size)
            pattern = r"n(\d+) (-->|-\.->)\|([\d.eE+-]+) [^|]+\| n(\d+)"
            actual = {(int(a), int(b), round(float(weight), 4), arrow == "-.->")
                      for a, arrow, weight, b in re.findall(pattern, text)}
            assert actual == expected, (nodes, group_size, expected - actual, actual - expected)


def test_generated_file_is_current():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--output", "docs/neuron_structure.mmd"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_invalid_sizes_are_rejected():
    try:
        diagram.render(0, 16)
    except ValueError:
        pass
    else:
        raise AssertionError("zero nodes must be rejected")
