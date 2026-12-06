import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(repo, *args):
    return subprocess.run(args, cwd=repo, check=True, text=True, capture_output=True)


def setup_repo(tmp_path):
    run(tmp_path, "git", "init", "-q")
    run(tmp_path, "git", "config", "user.name", "Test")
    run(tmp_path, "git", "config", "user.email", "test@example.com")
    (tmp_path / "tools/git-hooks").mkdir(parents=True)
    shutil.copy(ROOT / "tools/training_ledger.py", tmp_path / "tools/training_ledger.py")
    shutil.copy(ROOT / "tools/git-hooks/post-commit", tmp_path / "tools/git-hooks/post-commit")
    run(tmp_path, "git", "config", "core.hooksPath", "tools/git-hooks")
    return tmp_path


def test_hook_records_real_worktree_report_and_full_commit(tmp_path):
    repo = setup_repo(tmp_path)
    report = repo / "reports/experiments/runtime-training-240.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"trained": {"test": {"loss": 0.125}}}))
    (repo / "tracked").write_text("hello")
    run(repo, "git", "add", "tracked")
    run(repo, "git", "commit", "-qm", "first")
    commit = run(repo, "git", "rev-parse", "HEAD").stdout.strip()
    ledger = repo / ".git/training-results.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["commit"] == commit
    assert rows[0]["metrics"] == {"trained": {"test": {"loss": 0.125}}}
    assert rows[0]["github_commit"] is None
    assert rows[0]["timestamp_utc"]
    assert report.exists()
    assert commit in run(repo, "python3", "tools/training_ledger.py", "show").stdout
    assert "training-results" not in run(repo, "git", "status", "--short").stdout


def test_missing_invalid_and_github_remote(tmp_path):
    repo = setup_repo(tmp_path)
    report = repo / "docs/derivative_learning_results.json"
    report.parent.mkdir()
    report.write_text("invalid")
    run(repo, "git", "remote", "add", "origin", "git@github.com:owner/project.git")
    (repo / "tracked").write_text("hello")
    run(repo, "git", "add", "tracked")
    run(repo, "git", "commit", "-qm", "first")
    assert not (repo / ".git/training-results.jsonl").exists()
    report.write_text(json.dumps({"history": [{"epoch": 2, "baseline": {"val": {"loss": 2}}, "learned": {"val": {"loss": 1}}}]}))
    run(repo, "python3", "tools/training_ledger.py", "record")
    row = json.loads((repo / ".git/training-results.jsonl").read_text())
    assert row["github_commit"] == "https://github.com/owner/project/commit/" + row["commit"]
    assert row["metrics"]["final_history_entry"]["epoch"] == 2
