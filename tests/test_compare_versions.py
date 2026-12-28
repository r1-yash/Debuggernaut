"""Tests for the old-versus-new benchmark comparison, using fake checkouts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "compare_versions", ROOT / "benchmark" / "tools" / "compare_versions.py"
)
compare_versions = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_versions)

# Writes one record per issue, taking each status from ``plan.json``.
FAKE_MAIN = '''
import json, pathlib, swe_agent.llm
plan = json.loads((pathlib.Path(__file__).parent / "plan.json").read_text())
runs = pathlib.Path("runs"); runs.mkdir(exist_ok=True)
stamp = len(list(runs.glob("*.json")))
for index, (issue, status) in enumerate(plan.items()):
    repository, number = issue.split("#")
    infra = status in ("errored", "provider_unavailable")
    (runs / f"{stamp + index:03}.json").write_text(json.dumps({
        "repository": repository, "issue": int(number), "status": status,
        "failure_class": None if status == "success"
        else "infrastructure" if infra else "agent",
    }))
'''


@pytest.fixture
def setup(tmp_path: Path, monkeypatch):
    config = tmp_path / "bench" / "repos.json"
    config.parent.mkdir()
    config.write_text(json.dumps({f"o/{n}": {"issue_number": 1} for n in "abc"}))
    monkeypatch.setattr(compare_versions, "CONFIG", config)
    for version in ("old", "new"):
        package = tmp_path / f"{version} tree" / "src" / "swe_agent"
        package.mkdir(parents=True)
        (package / "llm.py").touch()
        (package.parents[1] / "main.py").write_text(FAKE_MAIN)

    def plan(version: str, *statuses: str) -> None:
        path = tmp_path / f"{version} tree" / "plan.json"
        path.write_text(json.dumps(dict(zip(["o/a#1", "o/b#1", "o/c#1"], statuses))))

    def run(*options: str) -> str:
        monkeypatch.setattr(sys, "argv", [
            "compare", "--old", str(tmp_path / "old tree"),
            "--new", str(tmp_path / "new tree"),
            "--results", str(tmp_path / "out"), "--repeats", "2", "--", *options,
        ])
        try:
            compare_versions.main()
        finally:
            table = (tmp_path / "out" / "summary.md").read_text()
        return table

    return plan, run, tmp_path


def test_every_run_is_reported_out_of_all_issues(setup) -> None:
    plan, run, _ = setup
    plan("old", "success", "failed", "failed")
    plan("new", "success", "errored")
    table = run()
    assert "| Issue | old 1 | old 2 | new 1 | new 2 |" in table
    assert "| o/b#1 | failed | failed | infrastructure (errored)" in table
    gaps = "1/3 (1 infrastructure, 1 not run)"
    assert f"| **Solved** | 1/3 | 1/3 | {gaps} | {gaps} |" in table


def test_provider_failure_stops_with_a_current_summary(setup) -> None:
    plan, run, tmp_path = setup
    plan("old", "success", "provider_unavailable")
    plan("new", "success", "success", "success")
    with pytest.raises(SystemExit, match="provider is unavailable"):
        run()
    assert "| o/a#1 | pass |" in (tmp_path / "out" / "summary.md").read_text()
    plan("old", "success", "success", "success")
    table = run()
    assert "| o/b#1 | pass, run 2x | pass |" in table


@pytest.mark.parametrize("change", ["code", "options", "benchmark"])
def test_a_changed_comparison_can_not_be_resumed(setup, change: str) -> None:
    plan, run, tmp_path = setup
    plan("old", "success")
    plan("new", "success")
    run("--model", "a")
    options = ["--model", "a"]
    if change == "code":
        (tmp_path / "new tree" / "src" / "swe_agent" / "llm.py").write_text("x = 1\n")
    elif change == "options":
        options = ["--model", "b"]
    else:
        compare_versions.CONFIG.write_text("{}")
    with pytest.raises(SystemExit, match="new --results directory"):
        run(*options)


def test_unreadable_records_are_skipped(setup) -> None:
    plan, run, tmp_path = setup
    plan("old", "success")
    plan("new", "success")
    run()
    (tmp_path / "out" / "new" / "run-1" / "records" / "999.json").write_text("{")
    assert "| o/a#1 | pass" in compare_versions.write_summary(tmp_path / "out")
