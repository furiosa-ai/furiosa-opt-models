#!/usr/bin/env python3
"""Run each selected Python license profile in an isolated environment."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from audit_python_license_matrix import ROOT, matrix_rows

MAX_PROFILE_WORKERS = 3
SOURCE_REPOSITORIES = {
    "vllm": "https://github.com/vllm-project/vllm.git",
    "sglang": "https://github.com/sgl-project/sglang.git",
}


@dataclass
class PreparedSources:
    worktrees: dict[str, Path]
    errors: dict[str, str]
    worktree_repositories: dict[str, Path]
    repositories: list[Path]


def profile_key(row: dict[str, object]) -> str:
    return f"{row['framework']}-py{row['python']}-{row['profile']}"


def requires_source(row: dict[str, object]) -> bool:
    return bool(row["source_required"])


def source_profile_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [row for row in rows if requires_source(row)]


def prepare_sources(rows: list[dict[str, object]], runner_temp: Path) -> PreparedSources:
    """Clone each pinned framework tag once and prepare isolated profile worktrees."""
    worktrees: dict[str, Path] = {}
    errors: dict[str, str] = {}
    worktree_repositories: dict[str, Path] = {}
    repositories: list[Path] = []
    source_rows = source_profile_rows(rows)
    frameworks = sorted({row["framework"] for row in source_rows})
    repo_root = runner_temp / "python-license-source-repos"
    checkout_root = runner_temp / "python-license-source-checkouts"

    for framework in frameworks:
        manifest = ROOT / f"integrations/furiosa-opt-{framework}/pyproject.toml"
        version = tomllib.loads(manifest.read_text())["tool"]["furiosa-opt"]["framework"]["version"]
        repository = repo_root / f"{framework}-{version}"
        repo_root.mkdir(parents=True, exist_ok=True)
        repository_rows = [row for row in source_rows if row["framework"] == framework]
        if repository.exists():
            error = f"pinned source repository already exists: {repository}"
            errors.update({profile_key(row): error for row in repository_rows})
            continue

        try:
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--depth",
                    "1",
                    "--branch",
                    f"v{version}",
                    SOURCE_REPOSITORIES[framework],
                    str(repository),
                ],
                cwd=ROOT,
                check=True,
            )
            commit = subprocess.check_output(
                ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
            ).strip()
            print(f"Prepared {framework} v{version} source checkout at {commit}.", flush=True)
        except (OSError, subprocess.CalledProcessError) as error:
            errors.update(
                {
                    profile_key(row): f"could not clone {framework} v{version}: {error}"
                    for row in repository_rows
                }
            )
            shutil.rmtree(repository, ignore_errors=True)
            continue

        repositories.append(repository)
        checkout_root.mkdir(parents=True, exist_ok=True)
        for row in repository_rows:
            key = profile_key(row)
            checkout = checkout_root / key
            try:
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(repository),
                        "worktree",
                        "add",
                        "--detach",
                        "--quiet",
                        str(checkout),
                        "HEAD",
                    ],
                    cwd=ROOT,
                    check=True,
                )
                worktrees[key] = checkout
                worktree_repositories[key] = repository
            except (OSError, subprocess.CalledProcessError) as error:
                errors[key] = f"could not prepare isolated source worktree: {error}"
                subprocess.run(
                    ["git", "-C", str(repository), "worktree", "remove", "--force", str(checkout)],
                    cwd=ROOT,
                    check=False,
                )

    return PreparedSources(worktrees, errors, worktree_repositories, repositories)


def clean_profile_venv(row: dict[str, object], runner_temp: Path) -> None:
    venv = runner_temp / "python-license-venvs" / profile_key(row)
    if venv.is_symlink():
        venv.unlink()
    elif venv.exists():
        shutil.rmtree(venv)


def run_profile(
    row: dict[str, object],
    runner_temp: Path,
    source_checkout: Path | None,
    source_error: str | None,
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
            "PYTHON_LICENSE_SOURCE_REQUIRED": str(row["source_required"]).lower(),
            "PYTHON_SUITE_VENV": str(venv),
            "SCOPE": "pr",
            "UV_TORCH_BACKEND": "cpu",
            "GITHUB_OUTPUT": str(output_path),
            "RUNNER_TEMP": str(runner_temp),
        }
    )
    if source_checkout is not None:
        env["PYTHON_LICENSE_SOURCE_CHECKOUT"] = str(source_checkout)
    else:
        env.pop("PYTHON_LICENSE_SOURCE_CHECKOUT", None)

    success = True
    try:
        with log_path.open("w", encoding="utf-8") as log:
            if source_error:
                log.write(f"::error::Python license profile {key}: {source_error}\n")
                success = False
            else:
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


def cleanup_sources(
    worktrees: dict[str, Path],
    worktree_repositories: dict[str, Path],
    repositories: list[Path],
) -> list[str]:
    errors = []
    for key, checkout in worktrees.items():
        repository = worktree_repositories.get(key)
        if repository is None:
            errors.append(f"no source repository recorded for worktree {checkout}")
            continue
        result = subprocess.run(
            ["git", "-C", str(repository), "worktree", "remove", "--force", str(checkout)],
            cwd=ROOT,
            check=False,
        )
        if result.returncode != 0:
            errors.append(f"could not remove source worktree for {key}")
    for repository in repositories:
        try:
            shutil.rmtree(repository)
            parent = repository.parent
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
        except OSError as error:
            errors.append(f"could not remove source repository {repository}: {error}")
    return errors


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
            f"Audited {len(rows)} exact framework/Python/profile combinations for {frameworks} "
            f"with up to {workers} isolated profiles at once. The plugin wheels intentionally "
            "omit their framework dependency: base/extra rows audit the plugin closure, while "
            "deployment/test rows install the pinned framework source in the empty-device or "
            "`srt_empty` configuration and audit the full transitive closure and bundled license "
            "files (deployment is product scope; test is development scope). Installation "
            "materializes that closure; it does not run inference or load models.\n"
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
    sources = prepare_sources(rows, runner_temp)

    failures = []
    futures: dict[Future[tuple[bool, Path]], dict[str, object]] = {}
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    run_profile,
                    row,
                    runner_temp,
                    sources.worktrees.get(profile_key(row)),
                    sources.errors.get(profile_key(row)),
                ): row
                for row in rows
            }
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
    finally:
        failures.extend(
            cleanup_sources(sources.worktrees, sources.worktree_repositories, sources.repositories)
        )

    if failures:
        print(f"::error::Python license audit failures: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
