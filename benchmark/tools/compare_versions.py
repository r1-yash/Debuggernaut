"""Run two checkouts of the agent on the same benchmark and compare them.

    python benchmark/tools/compare_versions.py --old ../debuggernaut-old \\
        --new . --results comparison_results --repeats 3 -- \\
        --provider tokenharbor --model deepseek-v4.1-flash:free \\
        --max-input-tokens 120000

Everything after ``--`` goes unchanged to each checkout's ``main.py``, so both
versions get the same model and settings. Both also use this checkout's
benchmark config and Python environment. Repeats alternate old, new, old, new,
so a change in the provider during the day affects both sides.

Each repeat has its own working directory: ``main.py`` skips issues already
recorded in ``./runs``, which would otherwise turn repeats into no-ops. Running
the same command again resumes, and retries infrastructure failures only. The
code, settings, and benchmark config are fingerprinted on the first run, and
resuming is refused when any of them changed.

``--summary-only`` rebuilds the table from existing results without any run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


CONFIG = Path(__file__).resolve().parents[1] / "repos.json"
VERSIONS = ("old", "new")
EXIT_PROVIDER_UNAVAILABLE = 3


def _environment(checkout: Path) -> dict[str, str]:
    """Return an environment whose ``swe_agent`` is the given checkout's."""
    from dotenv import dotenv_values

    env_file = Path(__file__).resolve().parents[2] / ".env"
    values = {k: v for k, v in dotenv_values(env_file).items() if v is not None}
    return {**values, **os.environ, "PYTHONPATH": str(checkout / "src")}


def _check_import(checkout: Path, env: dict[str, str]) -> None:
    """Stop unless Python really imports the agent from this checkout."""
    result = subprocess.run(
        [sys.executable, "-c", "import swe_agent.llm as m; print(m.__file__)"],
        env=env, cwd=checkout, capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"{checkout} cannot be imported:\n{result.stderr}")
    location = Path(result.stdout.strip()).resolve()
    if not location.is_relative_to(checkout / "src"):
        raise SystemExit(f"{checkout} would run the code in {location}.")
    print(f"{checkout}: agent code from {location}")


def _fingerprint(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def _manifest(checkouts: dict[str, Path], options: list[str]) -> dict:
    """Describe exactly what is being compared, including uncommitted code."""
    benchmark = CONFIG.parent
    manifest = {
        "options": options,
        "benchmark": _fingerprint(
            [CONFIG, *(benchmark / "patches").glob("*.diff")], benchmark
        ),
    }
    for version, checkout in checkouts.items():
        commit = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True,
        ).stdout.strip()
        code = [checkout / "main.py", *(checkout / "src").rglob("*.py")]
        manifest[version] = {
            "commit": commit, "code": _fingerprint(code, checkout),
        }
    return manifest


def _check_manifest(results: Path, manifest: dict) -> None:
    path = results / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise SystemExit(
                f"{path} describes different code, settings, or benchmark "
                "files. Use a new --results directory for this comparison."
            )
        return
    results.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _run(checkout: Path, directory: Path, env: dict, options: list[str]) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(checkout / "main.py"),
        "--config", str(CONFIG), "--retry-errored", *options,
    ]
    try:
        with (directory / "output.log").open("a", encoding="utf-8") as log:
            return subprocess.run(
                command, cwd=directory, env=env, stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
    finally:
        _keep_records(directory)


def _keep_records(directory: Path) -> None:
    """Copy records out of ``runs/``, which git ignores."""
    if (directory / "runs").is_dir():
        shutil.copytree(directory / "runs", directory / "records", dirs_exist_ok=True)


def _issues() -> list[str]:
    """Return every configured issue as ``owner/repository#number``."""
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    return [f"{name}#{entry['issue_number']}" for name, entry in config.items()]


def _records(directory: Path) -> dict[str, list[dict]]:
    """Return each configured issue's records, oldest first."""
    records: dict[str, list[dict]] = {issue: [] for issue in _issues()}
    # File names start with a timestamp.
    for path in sorted((directory / "records").glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            print(f"Skipped unreadable record {path}", file=sys.stderr)
            continue
        issue = f"{record.get('repository')}#{record.get('issue')}"
        if issue in records:
            records[issue].append(record)
    return records


def _cell(records: list[dict]) -> str:
    """Describe one issue's result in the same words for both versions."""
    if not records:
        return "not run"
    record = records[-1]
    if record["status"] == "success":
        text = "pass"
    elif record.get("failure_class") == "infrastructure":
        text = f"infrastructure ({record['status']})"
    else:
        label = record.get("failure_label")
        text = record["status"] + (f": {label}" if label else "")
    # A rerun follows an infrastructure failure; do not hide that it happened.
    return text if len(records) == 1 else f"{text}, run {len(records)}x"


def _total(records: dict[str, list[dict]]) -> str:
    """Return solved issues out of all configured ones, naming the gaps."""
    latest = [found[-1] for found in records.values() if found]
    solved = sum(record["status"] == "success" for record in latest)
    broken = sum(r.get("failure_class") == "infrastructure" for r in latest)
    missing = len(records) - len(latest)
    notes = [
        f"{count} {name}"
        for count, name in ((broken, "infrastructure"), (missing, "not run"))
        if count
    ]
    return f"{solved}/{len(records)}" + (f" ({', '.join(notes)})" if notes else "")


def write_summary(results: Path) -> str:
    """Write and return a Markdown table with every run of both versions."""
    columns = sorted(
        (version, int(path.name.removeprefix("run-")))
        for version in VERSIONS
        for path in (results / version).glob("run-*")
    )
    columns.sort(key=lambda column: (VERSIONS.index(column[0]), column[1]))
    records = {}
    for version, number in columns:
        directory = results / version / f"run-{number}"
        _keep_records(directory)
        records[version, number] = _records(directory)
    lines = [
        "| Issue | " + " | ".join(f"{v} {n}" for v, n in columns) + " |",
        "| --- |" + " --- |" * len(columns),
    ]
    for issue in _issues():
        cells = [_cell(records[column][issue]) for column in columns]
        lines.append(f"| {issue} | " + " | ".join(cells) + " |")
    totals = [_total(records[column]) for column in columns]
    lines.append("| **Solved** | " + " | ".join(totals) + " |")
    lines += ["", "The old version does not record a cause for its failures."]
    manifest = results / "manifest.json"
    if manifest.exists():
        lines += ["", "```json", manifest.read_text(encoding="utf-8").strip(), "```"]
    table = "\n".join(lines)
    (results / "summary.md").write_text(table + "\n", encoding="utf-8")
    return table


def main() -> None:
    arguments = sys.argv[1:]
    options: list[str] = []
    if "--" in arguments:
        split = arguments.index("--")
        arguments, options = arguments[:split], arguments[split + 1:]
    parser = argparse.ArgumentParser(description="Compare two agent checkouts.")
    parser.add_argument("--old", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--summary-only", action="store_true")
    parsed = parser.parse_args(arguments)
    results = parsed.results.resolve()
    if parsed.repeats < 1:
        parser.error("--repeats must be at least 1.")
    if any(option.split("=")[0] == "--config" for option in options):
        parser.error("Both versions always use this checkout's benchmark config.")
    if parsed.summary_only:
        if not results.is_dir():
            parser.error(f"{results} does not exist.")
        print(write_summary(results))
        return
    if parsed.old is None or parsed.new is None:
        parser.error("--old and --new are required to run the benchmark.")
    checkouts = {"old": parsed.old.resolve(), "new": parsed.new.resolve()}
    environments = {v: _environment(checkouts[v]) for v in VERSIONS}
    for version in VERSIONS:
        _check_import(checkouts[version], environments[version])
    manifest = _manifest(checkouts, options)
    _check_manifest(results, manifest)
    try:
        for number in range(1, parsed.repeats + 1):
            for version in VERSIONS:
                # The working tree must not change halfway through.
                _check_manifest(results, _manifest(checkouts, options))
                print(f"{version} run {number} of {parsed.repeats}", flush=True)
                directory = results / version / f"run-{number}"
                code = _run(
                    checkouts[version], directory, environments[version], options
                )
                # main.py stops early, without an error code, when the provider
                # fails partway; going on would leave this repeat incomplete.
                stopped = code == 0 and any(
                    found and found[-1]["status"] == "provider_unavailable"
                    for found in _records(directory).values()
                )
                if stopped or code == EXIT_PROVIDER_UNAVAILABLE:
                    raise SystemExit(
                        "The provider is unavailable; see output.log. Run the "
                        "same command again to resume."
                    )
                if code != 0:
                    raise SystemExit(
                        f"main.py exited with code {code}; see "
                        f"{directory / 'output.log'}."
                    )
    finally:
        print(write_summary(results))


if __name__ == "__main__":
    main()
