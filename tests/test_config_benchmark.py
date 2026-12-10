import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "config_benchmark.py"
spec = importlib.util.spec_from_file_location("config_benchmark", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def test_opt_in():
    result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0
    assert "Opt-in required" in result.stdout


def test_factor_validation_and_metric(tmp_path):
    config = tmp_path / "config.h"
    config.write_text("#define AE_CONFIG_TAYLOR_UNROLL_FACTOR 1\n")
    assert bench.set_factor(config, 4) == 1
    assert config.read_text().endswith("4\n")
    with pytest.raises(ValueError):
        bench.set_factor(config, 3)
    assert bench.parse_metric("forward_taylor (5th-order) : 42.5 ns/call") == 42.5
    with pytest.raises(ValueError):
        bench.parse_metric("forward_taylor (5th-order) : 0 ns/call")


def test_snapshot_includes_uncommitted_source_without_mutation(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "include").mkdir()
    (root / "include/config.h").write_text("#define AE_CONFIG_TAYLOR_UNROLL_FACTOR 1\n")
    dest = tmp_path / "snapshot"
    dest.mkdir()
    bench.snapshot(root, dest)
    bench.set_factor(dest / "include/config.h", 8)
    assert (root / "include/config.h").read_text().endswith("1\n")


def test_sweep_baseline_and_round_rotation(tmp_path, monkeypatch):
    (tmp_path / "include").mkdir()
    (tmp_path / "include/config.h").write_text("#define AE_CONFIG_TAYLOR_UNROLL_FACTOR 2\n")
    monkeypatch.setattr(bench, "snapshot", lambda root, dest: shutil.copytree(root / "include", dest / "include"))
    monkeypatch.setattr(bench, "build", lambda source, build_dir, jobs: None)
    order = []
    def command(args, cwd):
        factor = int(cwd.name.split("-")[-1])
        order.append(factor)
        return f"forward_taylor (5th-order) : {100 - factor} ns/call"
    monkeypatch.setattr(bench, "command", command)
    result = bench.run_sweep(tmp_path, 2, 1, 5)
    assert result["baseline"] == 2
    assert result["best_factor"] == 8
    assert result["improved"]
    assert order == [2, 1, 4, 8, 1, 4, 8, 2]
    json.dumps(result)


def test_kernel_factors_match_scalar_reference(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "check.cpp"
    source.write_text(r'''#include "taylor_intent_kernel.hpp"
#include <array>
#include <cstring>
int main() {
  ae::mind::TaylorIntentKernel k;
  for (int n=0; n<100; ++n) {
    std::array<float, k.INPUT_DIM> x{};
    for (size_t j=0; j<x.size(); ++j) x[j] = float((int(j)*17+n*13)%31-15)/11;
    std::array<float, k.HIDDEN_DIM> h{};
    for (size_t i=0; i<h.size(); ++i) {
      float s=k.b1[i];
      for (size_t j=0; j<x.size(); ++j) s += k.W1[i*x.size()+j]*x[j];
      h[i]=k.taylor_gelu(s);
    }
    std::array<float, k.INTENT_DIM> out{};
    for (size_t i=0; i<out.size(); ++i) {
      float s=k.b2[i];
      for (size_t j=0; j<h.size(); ++j) s += k.W2[i*h.size()+j]*h[j];
      out[i]=k.taylor_tanh(s);
    }
    auto actual=k.forward_taylor(x);
    if (std::memcmp(out.data(), actual.data(), sizeof(out)) != 0) return 1;
  }
}
''')
    for factor in bench.VALUES:
        include = tmp_path / str(factor)
        include.mkdir()
        shutil.copy(ROOT / "include/taylor_intent_kernel.hpp", include)
        shutil.copy(ROOT / "include/config.h", include)
        bench.set_factor(include / "config.h", factor)
        exe = tmp_path / f"check-{factor}"
        subprocess.run([compiler, "-std=c++23", "-O3", "-I", str(include), str(source), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
