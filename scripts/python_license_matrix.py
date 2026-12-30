#!/usr/bin/env python3
"""Emit CPython minor-version rows for each plugin's declared Python range."""

from __future__ import annotations

import argparse
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"^(>=|>|<=|<|==|!=)(\d+)\.(\d+)(?:\.(\d+))?$")


def supports(version: tuple[int, int, int], requirement: str) -> bool:
    parts = requirement.split(",")
    if not all(part == part.strip() for part in parts):
        raise ValueError(f"invalid requires-python specifier: {requirement!r}")
    matched = []
    for part in parts:
        match = VERSION.fullmatch(part)
        if match is None:
            raise ValueError(f"unsupported requires-python specifier: {part!r}")
        operator, major, minor, patch = match.groups()
        bound = (int(major), int(minor), int(patch or 0))
        comparison = (version > bound) - (version < bound)
        matched.append(
            {
                ">=": comparison >= 0,
                ">": comparison > 0,
                "<=": comparison <= 0,
                "<": comparison < 0,
                "==": comparison == 0,
                "!=": comparison != 0,
            }[operator]
        )
    return all(matched)


def python_versions(requirement: str) -> list[str]:
    if not any(part.startswith("<") for part in requirement.split(",")):
        raise ValueError("license matrix requires a finite upper Python version bound")
    versions = [f"3.{minor}" for minor in range(0, 100) if supports((3, minor, 0), requirement)]
    if not versions:
        raise ValueError(f"no CPython 3.x versions satisfy {requirement!r}")
    return versions


def profile_python_versions(framework: str, profile: str, versions: list[str]) -> list[str]:
    """Keep optional runtime profiles within their upstream framework's Python range."""
    if framework == "vllm" and profile in {"omni", "deployment"}:
        # The pinned vllm-omni 0.31.0rc1 package declares Requires-Python <3.14.
        return [version for version in versions if version != "3.14"]
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--framework",
        action="append",
        choices=("vllm", "sglang"),
        help="framework to include; defaults to both plugins",
    )
    arguments = parser.parse_args()
    rows = []
    for framework in arguments.framework or ("vllm", "sglang"):
        path = ROOT / f"integrations/furiosa-opt-{framework}/pyproject.toml"
        project = tomllib.loads(path.read_text())["project"]
        versions = python_versions(project["requires-python"])
        optional_dependencies = project.get("optional-dependencies", {})
        runtime_profiles = ["base", *sorted(set(optional_dependencies) - {"test"})]
        for profile in [*runtime_profiles, "deployment"]:
            rows.extend(
                {"framework": framework, "python": version, "profile": profile}
                for version in profile_python_versions(framework, profile, versions)
            )
        if "test" in optional_dependencies and "3.11" in versions:
            rows.append({"framework": framework, "python": "3.11", "profile": "test"})
    print(json.dumps({"include": rows}, separators=(",", ":")))


if __name__ == "__main__":
    main()
