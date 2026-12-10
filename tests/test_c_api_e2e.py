#!/usr/bin/env python3
"""End-to-end contract test for the public C ABI executable."""

from __future__ import annotations

import argparse
import json
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    binary = parser.parse_args().binary
    result = subprocess.run(
        [
            binary,
            "--query",
            "граф знаний",
            "--target-hint",
            "42",
            "--dinitz-budget",
            "100",
            "--thought-root",
            "8",
            "--time-ray-window",
            "4",
            "--sync-time-ray",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    payload = json.loads(result.stdout)
    assert payload["api_version"] == 1
    assert payload["query"] == "граф знаний"
    assert payload["metrics"]["max_flow"] > 0
    assert len(payload["metrics"]["path"]) >= 2
    assert payload["metrics"]["nl_consistent"] is True
    assert "AE_VERIFIED_AST_V1.1" in payload["ast"]
    assert payload["natural_language"]
    assert isinstance(payload["wave_trace"], dict)
    assert len(payload["wave_trace"]["ticks"]) == 3
    print("[PASS] Public C ABI end-to-end contract succeeded")


if __name__ == "__main__":
    main()
