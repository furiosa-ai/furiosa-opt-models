#!/usr/bin/env python3
"""Run every selected Python license profile in an isolated virtualenv."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from audit_python_license_matrix import ROOT, matrix_rows


def run(command: list[str], *, env: dict[str, str]) -> int:
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


def profile_key(row: dict[str, str]) -> str:
    return f"{row['framework']}-py{row['python']}-{row['profile']}"


def clean_profile(row: dict[str, str], runner_temp: Path) -> None:
    shutil.rmtree(ROOT / f".venv-{row['framework']}", ignore_errors=True)
    source_root = runner_temp / "python-license-sources"
    for source in source_root.glob(f"{row['framework']}-py{row['python']}-{row['profile']}-*"):
        shutil.rmtree(source, ignore_errors=True)


def run_profile(row: dict[str, str], runner_temp: Path) -> bool:
    key = profile_key(row)
    audit_dir = runner_temp / "python-license-audit" / key
    audit_dir.mkdir(parents=True, exist_ok=True)
    output = runner_temp / "python-license-output" / f"{key}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    clean_profile(row, runner_temp)

    env = os.environ.copy()
    env.update(
        {
            "FRAMEWORKS": row["framework"],
            "SUITE": "license",
            "PYTHON_VERSION": row["python"],
            "LICENSE_PROFILE": row["profile"],
            "SCOPE": "pr",
            "UV_TORCH_BACKEND": "cpu",
            "GITHUB_OUTPUT": str(output),
            "RUNNER_TEMP": str(runner_temp),
        }
    )

    print(f"::group::Python license profile {key}", flush=True)
    success = True
    try:
        suite_script = ROOT / ".github/actions/setup/python-suite/run-python-suite.sh"
        install_status = run(["bash", str(suite_script)], env=env)
        if install_status != 0:
            print(f"::error::Python license profile {key} failed (exit {install_status}).")
            success = False

        scope = "development" if row["profile"] == "test" else "product"
        report_status = run(
            [
                "uv",
                "run",
                "--locked",
                "--only-group",
                "build",
                "python",
                str(ROOT / "scripts/audit_python_artifacts.py"),
                "--license-audit-dir",
                str(audit_dir),
                "--license-profile",
                f"{row['framework']}-{row['profile']}-cpython-{row['python']}-linux-x86_64",
                "--license-scope",
                scope,
            ],
            env=env,
        )
        if report_status != 0:
            print(f"::error::Python license artifacts for {key} failed verification.")
            success = False
    except OSError as error:
        print(f"::error::Python license profile {key} could not run: {error}")
        success = False
    finally:
        clean_profile(row, runner_temp)
        print("::endgroup::", flush=True)
    return success


def main() -> int:
    rows = matrix_rows()
    if "--list-profiles" in sys.argv[1:]:
        print(json.dumps(rows, separators=(",", ":")))
        return 0

    runner_temp_value = os.environ.get("RUNNER_TEMP")
    if not runner_temp_value:
        raise SystemExit("RUNNER_TEMP is required to run license profiles")
    runner_temp = Path(runner_temp_value)
    failures = [profile_key(row) for row in rows if not run_profile(row, runner_temp)]
    if failures:
        print(f"::error::Python license profiles failed: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
