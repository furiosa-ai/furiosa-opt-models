#!/usr/bin/env python3
"""Check every in-tree Go module against the repository license policy."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = {".git", ".venv", "build", "dist", "node_modules", "target", "vendor"}


def modules() -> list[Path]:
    """Find Go modules while excluding generated and vendored trees."""
    return sorted(
        path.parent
        for path in ROOT.rglob("go.mod")
        if not GENERATED.intersection(path.relative_to(ROOT).parts)
    )


def go_versions(module: Path) -> list[tuple[int, ...]]:
    """Read the minimum Go version and optional toolchain for an installed CI toolchain."""
    versions: list[tuple[int, ...]] = []
    for line in (module / "go.mod").read_text().splitlines():
        match = re.fullmatch(r"\s*(go|toolchain)\s+(?:go)?(\d+(?:\.\d+){0,2})\s*", line)
        if match:
            versions.append(tuple(int(part) for part in match.group(2).split(".")))
    return versions


def version_text(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def discover(github_output: Path | None) -> int:
    found = modules()
    for module in found:
        lock = module / "go.sum"
        if not lock.is_file() or not lock.read_text().strip():
            raise SystemExit(f"{lock.relative_to(ROOT)} is required to audit a pinned Go closure")
        print(f"Go module: {module.relative_to(ROOT)}")

    versions = [version for module in found for version in go_versions(module)]
    if github_output is not None:
        with github_output.open("a") as output:
            output.write(f"has_modules={'true' if found else 'false'}\n")
            if versions:
                output.write(f"go_version={version_text(max(versions))}\n")
            else:
                output.write("go_version=stable\n")
    elif found:
        print(f"Go toolchain: {version_text(max(versions)) if versions else 'stable'}")
    return 0


def check() -> int:
    found = modules()
    if not found:
        print("No Go modules found; skipping Go license audit")
        return 0

    deny = tomllib.loads((ROOT / "deny.toml").read_text())
    allowed = deny.get("licenses", {}).get("allow", [])
    if not allowed:
        raise SystemExit("deny.toml must define the approved license policy")

    command = [
        "go-licenses",
        "check",
        "--include_tests",
        f"--allowed_licenses={','.join(allowed)}",
        "./...",
    ]
    environment = os.environ | {"GOWORK": "off", "GOFLAGS": "-mod=readonly"}
    for module in found:
        lock = module / "go.sum"
        if not lock.is_file() or not lock.read_text().strip():
            raise SystemExit(f"{lock.relative_to(ROOT)} is required to audit a pinned Go closure")
        print(f"Checking Go dependencies in {module.relative_to(ROOT)}")
        try:
            subprocess.run(command, cwd=module, env=environment, check=True)
        except FileNotFoundError as error:
            raise SystemExit("go-licenses is required; install the pinned CI version") from error
        except subprocess.CalledProcessError as error:
            return error.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover", action="store_true", help="list modules and CI toolchain")
    parser.add_argument(
        "--github-output", type=Path, help="write module outputs for GitHub Actions"
    )
    parser.add_argument("--check", action="store_true", help="run go-licenses for each module")
    arguments = parser.parse_args()
    if arguments.discover == arguments.check:
        parser.error("choose exactly one of --discover or --check")
    return discover(arguments.github_output) if arguments.discover else check()


if __name__ == "__main__":
    sys.exit(main())
