#!/usr/bin/env python3
"""Record existing training reports against the current commit, without training."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPORTS = (
    "docs/derivative_learning_results.json",
    "docs/wave_topology_experiment_results.json",
    "reports/experiments/runtime-training-240.json",
    "reports/experiments/science-runtime-proxy-training.json",
    "reports/experiments/science-runtime-proxy-training-continued.json",
)


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()


def github_commit(commit):
    try:
        remote = git("remote", "get-url", "origin")
    except subprocess.CalledProcessError:
        return None
    import re
    match = re.fullmatch(r"(?:git@github\.com:|ssh://git@github\.com/|https://github\.com/)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?", remote)
    return f"https://github.com/{match.group(1)}/commit/{commit}" if match else None


def extract(data):
    if not isinstance(data, dict):
        return None
    # These are the actual report layouts, not inferred metrics.
    if data.get("experiment") == "parallel_wave_cross_lane_ablation" and isinstance(data.get("results"), list):
        return {"experiment": data["experiment"], "runs": [
            {key: run.get(key) for key in ("seed", "cross_lane_weight", "d_mode", "final")}
            for run in data["results"] if isinstance(run, dict)
        ]}
    result = {key: data[key] for key in ("metrics", "baseline", "trained", "before", "after")
              if isinstance(data.get(key), dict) and data[key]}
    history = data.get("history")
    if not result and isinstance(history, list) and history and isinstance(history[-1], dict):
        last = history[-1]
        if isinstance(last.get("baseline"), dict) and isinstance(last.get("learned"), dict):
            result = {"final_history_entry": last}
    return result or None


def ledger_path():
    return Path(git("rev-parse", "--git-path", "training-results.jsonl")).resolve()


def pending_path():
    return Path(git("rev-parse", "--git-path", "training-results.pending.json")).resolve()


def tracked_table():
    return Path(git("rev-parse", "--show-toplevel")) / "reports" / "training_ledger.md"


def collect(commit):
    root = Path(git("rev-parse", "--show-toplevel"))
    timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
    rows = []
    for name in REPORTS:
        path = root / name
        try:
            raw = path.read_bytes()
            data = json.loads(raw)
            metrics = extract(data)
        except (OSError, ValueError, UnicodeError) as exc:
            if path.exists():
                print(f"training ledger: skipping {name}: {exc}", file=sys.stderr)
            continue
        if metrics:
            rows.append({"commit": commit, "timestamp_utc": timestamp, "source": name,
                         "source_sha256": hashlib.sha256(raw).hexdigest(),
                         "github_commit": github_commit(commit), "metrics": metrics})
    return rows


def record():
    commit = git("rev-parse", "--verify", "HEAD^{commit}")
    rows = collect(commit)
    if rows:
        with ledger_path().open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"training ledger: recorded {len(rows)} report(s) for {commit}")


def capture():
    commit = git("rev-parse", "--verify", "HEAD^{commit}")
    pending_path().write_text(json.dumps({"commit": commit, "rows": collect(commit)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    record()
    print(f"training ledger: captured results for {commit}")


def publish_pending():
    path = pending_path()
    if not path.exists():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("rows", [])
    if not rows:
        path.unlink()
        return False
    table = tracked_table()
    table.parent.mkdir(parents=True, exist_ok=True)
    if not table.exists():
        table.write_text("# Training results\n\n| Commit | Timestamp UTC | Source | GitHub | Metrics |\n|---|---|---|---|---|\n", encoding="utf-8")
    with table.open("a", encoding="utf-8") as out:
        for row in rows:
            metrics = json.dumps(row["metrics"], ensure_ascii=False, separators=(",", ":")).replace("|", "\\|")
            out.write(f"| `{row['commit']}` | {row['timestamp_utc']} | `{row['source']}` | {row.get('github_commit') or '—'} | `{metrics}` |\n")
    path.unlink()
    return True



def show():
    path = ledger_path()
    if not path.exists():
        print("Training ledger is empty.")
        return
    print("| timestamp UTC | commit | source | source SHA-256 | metrics (JSON) | GitHub |")
    print("| --- | --- | --- | --- | --- | --- |")
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            fields = (row["timestamp_utc"], row["commit"], row["source"], row["source_sha256"],
                      json.dumps(row["metrics"], ensure_ascii=False, separators=(",", ":")), row.get("github_commit") or "—")
            print("| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in fields) + " |")
        except (ValueError, KeyError, TypeError):
            print("training ledger: skipping malformed entry", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("record", "capture", "publish", "show"))
    args = parser.parse_args()
    try:
        action = {"record": record, "capture": capture, "publish": publish_pending, "show": show}[args.command]
        action()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"training ledger: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
