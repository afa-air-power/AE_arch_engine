"""Contract test for the documented text -> text pybind example."""

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "e2e_text_control", ROOT / "tools" / "e2e_text_control.py"
)
assert _SPEC and _SPEC.loader
_example = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_example)


@pytest.mark.skipif(
    importlib.util.find_spec("ae_mind_pybind") is None,
    reason="requires the optional CMake pybind11 build",
)
def test_text_to_text_control_contract():
    output = _example.run("граф знаний", rag_nodes=128, rag_avg_degree=6)

    assert output["context"]["version"] == 1
    assert output["context"]["rag_target_hint"] == -1
    assert output["pipeline"]["wave_enabled"] is True
    assert output["pipeline"]["wave_ticks"] == 3
    assert isinstance(output["wave_control"]["tokens"], list)
    assert "AST" in output["ast"] or "ast" in output["ast"]
    assert output["natural_language"]["text"]
    assert output["natural_language"]["consistent"]
