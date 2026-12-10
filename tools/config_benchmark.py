#!/usr/bin/env python3
"""Opt-in isolated sweep of the Taylor kernel's first-layer unroll factor.

Example: python tools/config_benchmark.py --run --repeats 3 --threshold 5
Measurements are median ns/call from ae_bench, not whole-process timings.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FACTOR = "AE_CONFIG_TAYLOR_UNROLL_FACTOR"
VALUES = (1, 2, 4, 8)
DEFINE = re.compile(r"(?m)^(#define\s+AE_CONFIG_TAYLOR_UNROLL_FACTOR\s+)(\d+)(\s*)$")
METRIC = re.compile(r"forward_taylor\s*\(5th-order\)\s*:\s*([\d.]+)\s+ns/call")


def command(args: list[str], cwd: Path) -> str:
    return subprocess.run(args, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT).stdout


def snapshot(root: Path, dest: Path) -> None:
    # Include tracked and nonignored untracked source files, including local edits.
    names = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others",
                                     "--exclude-standard"], cwd=root).split(b"\0")
    allowed = {"include", "src", "tests", "bindings", "examples", "training", "tools",
               "benchmarks", "docs", "cmake"}
    for raw in set(names):
        if not raw:
            continue
        rel = Path(raw.decode("utf-8", errors="surrogateescape"))
        if rel != Path("CMakeLists.txt") and rel.parts[0] not in allowed:
            continue
        source = root / rel
        if source.is_symlink():
            raise ValueError(f"Refusing symlink in snapshot: {rel}")
        if source.is_file():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def set_factor(config: Path, value: int) -> int:
    text = config.read_text()
    matches = list(DEFINE.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one integer {FACTOR} definition")
    previous = int(matches[0].group(2))
    if previous not in VALUES or value not in VALUES:
        raise ValueError("Unsupported unroll factor")
    config.write_text(DEFINE.sub(lambda m: m.group(1) + str(value) + m.group(3), text))
    return previous


def parse_metric(output: str) -> float:
    matches = METRIC.findall(output)
    if len(matches) != 1:
        raise ValueError("Benchmark output must contain exactly one Taylor measurement")
    value = float(matches[0])
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid Taylor measurement")
    return value


def build(source: Path, build_dir: Path, jobs: int) -> None:
    command(["cmake", "-S", str(source), "-B", str(build_dir),
             "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -UNDEBUG",
             "-DAE_BUILD_SHARED=OFF", "-DAE_BUILD_EXAMPLES=OFF",
             "-DAE_BUILD_TESTS=ON", "-DAE_BUILD_BENCHMARK=ON"], source)
    command(["cmake", "--build", str(build_dir), "--parallel", str(jobs),
             "--target", "ae_bench", "ae_tests"], source)
    command(["ctest", "--test-dir", str(build_dir), "--output-on-failure",
             "-R", "^AE_CppCoreTests$"], source)


def run_sweep(root: Path, repeats: int, jobs: int, threshold: float) -> dict:
    temp_root = Path("/tmp/opencode")
    with tempfile.TemporaryDirectory(prefix="ae-config-benchmark-",
                                     dir=temp_root if temp_root.is_dir() else None) as temp:
        tmp = Path(temp)
        original = tmp / "original"
        original.mkdir()
        snapshot(root, original)
        config = original / "include/config.h"
        match = list(DEFINE.finditer(config.read_text()))
        if len(match) != 1 or int(match[0].group(2)) not in VALUES:
            raise ValueError("Invalid baseline factor in snapshot")
        baseline = int(match[0].group(2))
        factors = [baseline] + [x for x in VALUES if x != baseline]
        builds = {}
        for factor in factors:
            source = tmp / f"source-{factor}"
            shutil.copytree(original, source)
            set_factor(source / "include/config.h", factor)
            build_dir = tmp / f"build-{factor}"
            print(f"Building and testing factor {factor}...", flush=True)
            build(source, build_dir, jobs)
            builds[factor] = (source, build_dir / "ae_bench")
        samples = {factor: [] for factor in factors}
        # Rotate the order across rounds to reduce order bias.
        for round_no in range(repeats):
            order = factors[round_no % len(factors):] + factors[:round_no % len(factors)]
            for factor in order:
                source, binary = builds[factor]
                print(f"Measuring factor {factor}, round {round_no + 1}/{repeats}...", flush=True)
                samples[factor].append(parse_metric(command([str(binary)], source)))
        medians = {factor: statistics.median(samples[factor]) for factor in factors}
        best = min(factors, key=medians.get)
        improvement = 100 * (medians[baseline] - medians[best]) / medians[baseline]
        return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "parameter": FACTOR,
                "metric": "forward_taylor ns/call", "baseline": baseline,
                "repeats": repeats, "threshold_percent": threshold,
                "results": [{"factor": f, "samples_ns": samples[f], "median_ns": medians[f],
                             "correctness": "AE_CppCoreTests passed"} for f in factors],
                "best_factor": best, "improvement_percent": improvement,
                "improved": best != baseline and improvement >= threshold}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="explicitly opt in to building and measuring")
    parser.add_argument("--repeats", type=int, default=3, help="independent benchmark runs per factor (>=2)")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=5.0, help="minimum improvement in percent")
    parser.add_argument("--output", type=Path, help="JSON output path (default: Git metadata directory)")
    args = parser.parse_args(argv)
    if not args.run:
        print("Opt-in required: pass --run to build and benchmark isolated snapshots.")
        return 0
    if args.repeats < 2 or args.jobs < 1 or not math.isfinite(args.threshold) or not 0 <= args.threshold <= 100:
        parser.error("repeats must be >= 2, jobs >= 1, and threshold between 0 and 100")
    try:
        if args.output:
            output = args.output.resolve()
            if output.is_relative_to(ROOT.resolve()):
                git_dir = Path(command(["git", "rev-parse", "--absolute-git-dir"], ROOT).strip()).resolve()
                if not output.is_relative_to(git_dir):
                    raise ValueError("Output inside the working tree must be in the Git metadata directory")
        else:
            git_dir = Path(command(["git", "rev-parse", "--absolute-git-dir"], ROOT).strip())
            output = git_dir / "config_benchmark.json"
        report = run_sweep(ROOT, args.repeats, args.jobs, args.threshold)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        if report["improved"]:
            print(f"Improvement: factor {report['best_factor']}, {report['improvement_percent']:.2f}% faster than baseline.")
        else:
            print(f"No improvement meeting {args.threshold:g}% threshold (best: {report['improvement_percent']:.2f}%).")
        print(f"Report: {output}")
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Sweep failed: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and exc.output:
            print(exc.output, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
