#!/usr/bin/env python3
"""Run each selected Python license profile in an isolated environment."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

from audit_python_license_matrix import ROOT, matrix_rows

MAX_PROFILE_WORKERS = 3


def profile_key(row: dict[str, object]) -> str:
    return f"{row['framework']}-py{row['python']}-{row['profile']}"


def clean_profile_venv(row: dict[str, object], runner_temp: Path) -> None:
    venv = runner_temp / "python-license-venvs" / profile_key(row)
    if venv.is_symlink():
        venv.unlink()
    elif venv.exists():
        shutil.rmtree(venv)


def run_profile(
    row: dict[str, object],
    runner_temp: Path,
) -> tuple[bool, Path]:
    key = profile_key(row)
    audit_dir = runner_temp / "python-license-audit" / key
    log_path = runner_temp / "python-license-logs" / f"{key}.log"
    output_path = runner_temp / "python-license-output" / f"{key}.txt"
    venv = runner_temp / "python-license-venvs" / key
    audit_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    clean_profile_venv(row, runner_temp)

    env = os.environ.copy()
    env.pop("GITHUB_STEP_SUMMARY", None)
    env.update(
        {
            "FRAMEWORKS": row["framework"],
            "SUITE": "license",
            "PYTHON_VERSION": row["python"],
            "LICENSE_PROFILE": row["profile"],
            "PYTHON_LICENSE_EXTRAS": ",".join(row["extras"]),
            "PYTHON_LICENSE_SCOPE": row["scope"],
            "PYTHON_SUITE_VENV": str(venv),
            "PYTHON_LICENSE_METADATA_WHEELHOUSE": str(
                runner_temp / "python-license-metadata-wheels"
            ),
            "SCOPE": "pr",
            "UV_TORCH_BACKEND": "cpu",
            "GITHUB_OUTPUT": str(output_path),
            "RUNNER_TEMP": str(runner_temp),
        }
    )
    success = True
    try:
        with log_path.open("w", encoding="utf-8") as log:
            suite_script = ROOT / ".github/actions/setup/python-suite/run-python-suite.sh"
            install_status = subprocess.run(
                ["bash", str(suite_script)],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
            if install_status != 0:
                log.write(f"\n::error::Profile setup/audit exited {install_status}.\n")
                success = False

            scope = row["scope"]
            report_status = subprocess.run(
                [
                    str(ROOT / ".venv/bin/python"),
                    str(ROOT / "scripts/audit_python_artifacts.py"),
                    "--license-audit-dir",
                    str(audit_dir),
                    "--license-profile",
                    f"{row['framework']}-{row['profile']}-cpython-{row['python']}-linux-x86_64",
                    "--license-scope",
                    scope,
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
            if report_status != 0:
                log.write("\n::error::Dependency report and notices archive failed verification.\n")
                success = False
    except OSError as error:
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n::error::Could not run Python license profile {key}: {error}\n")
        success = False
    finally:
        clean_profile_venv(row, runner_temp)
    return success, log_path


def print_profile_result(key: str, success: bool, log_path: Path) -> None:
    result = "passed" if success else "failed"
    print(f"::group::Python license profile {key} ({result})")
    if log_path.exists():
        print(log_path.read_text(encoding="utf-8", errors="replace"), end="")
    print("::endgroup::", flush=True)


def write_step_summary(rows: list[dict[str, object]], workers: int) -> None:
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    frameworks = ", ".join(sorted({row["framework"] for row in rows}))
    with open(summary, "a", encoding="utf-8") as output:
        output.write(
            "## Python dependency profile audit\n\n"
            f"Audited {len(rows)} exact plugin/Python/profile combinations for {frameworks} "
            f"with up to {workers} isolated profiles at once. Plugin wheels do not declare the "
            "serving framework as a base dependency. Base, declared extra, and test rows audit "
            "the plugin wheel's exact resolved closure; source-installed framework releases and "
            "their separately selected runtime extras are outside this wheel inventory. "
            "Source-only direct dependencies use exact sdist metadata and license files without "
            "running package build hooks. Native components bundled in selected wheels are still "
            "checked.\n"
        )


def main() -> int:
    rows = matrix_rows()
    if "--list-profiles" in sys.argv[1:]:
        print(json.dumps(rows, separators=(",", ":")))
        return 0

    keys = [profile_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("license matrix contains duplicate framework/Python/profile rows")
    runner_temp_value = os.environ.get("RUNNER_TEMP")
    if not runner_temp_value:
        raise SystemExit("RUNNER_TEMP is required to run license profiles")
    runner_temp = Path(runner_temp_value)
    workers = min(MAX_PROFILE_WORKERS, len(rows))
    write_step_summary(rows, workers)
    metadata_packages = sorted(
        {
            package
            for row in rows
            for extra, package in (("suffix", "arctic-inference"), ("omni", "openai-whisper"))
            if row["framework"] == "vllm" and extra in row["extras"]
        }
    )
    if metadata_packages:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/prepare_python_license_sdist_metadata.py"),
                "--output",
                str(runner_temp / "python-license-metadata-wheels"),
                *metadata_packages,
            ],
            cwd=ROOT,
            check=True,
        )

    failures = []
    futures: dict[Future[tuple[bool, Path]], dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_profile, row, runner_temp): row for row in rows}
        pending = set(futures)
        completed = 0
        while pending:
            done, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not done:
                active = ", ".join(profile_key(futures[future]) for future in pending)
                print(f"Still auditing {len(pending)} profiles: {active}", flush=True)
                continue
            for future in done:
                row = futures[future]
                key = profile_key(row)
                try:
                    success, log_path = future.result()
                except Exception as error:
                    success = False
                    log_path = runner_temp / "python-license-logs" / f"{key}.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    log_path.write_text(f"::error::Profile runner failed: {error}\n")
                completed += 1
                print(f"Completed {completed}/{len(rows)} profile audits.", flush=True)
                print_profile_result(key, success, log_path)
                if not success:
                    failures.append(key)

    if failures:
        print(f"::error::Python license audit failures: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
