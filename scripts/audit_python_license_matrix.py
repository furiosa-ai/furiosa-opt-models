#!/usr/bin/env python3
"""Emit framework, CPython, and dependency-profile rows for license audits."""

from __future__ import annotations

import json
import os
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
    upper_bounds = []
    for part in requirement.split(","):
        match = VERSION.fullmatch(part)
        if match is None:
            raise ValueError(f"unsupported requires-python specifier: {part!r}")
        operator, major, minor, _ = match.groups()
        if operator in {"<", "<="}:
            upper_bounds.append((int(major), int(minor)))
    if not upper_bounds:
        raise ValueError("license matrix requires a finite upper Python version bound")
    upper_major, upper_minor = min(upper_bounds)
    if upper_major != 3:
        raise ValueError(f"license matrix only supports CPython 3.x bounds: {requirement!r}")
    versions = [
        f"3.{minor}" for minor in range(upper_minor + 1) if supports((3, minor, 0), requirement)
    ]
    if not versions:
        raise ValueError(f"no CPython 3.x versions satisfy {requirement!r}")
    return versions


def profile_python_versions(framework: str, profile: str, versions: list[str]) -> list[str]:
    """Keep optional runtime profiles within their upstream framework's Python range."""
    if framework == "vllm" and profile in {"omni", "deployment"}:
        # The pinned vllm-omni 0.31.0rc1 package declares Requires-Python <3.14.
        return [version for version in versions if version != "3.14"]
    return versions


def selected_frameworks() -> tuple[str, ...]:
    """Read the selected CI frameworks, defaulting to both for local inspection."""
    flags = {"vllm": os.getenv("RUN_VLLM"), "sglang": os.getenv("RUN_SGLANG")}
    if not any(value is not None for value in flags.values()):
        return tuple(flags)
    invalid = [
        name
        for name, value in flags.items()
        if value is not None and value not in {"true", "false"}
    ]
    if invalid:
        raise ValueError(f"invalid framework selection flags: {', '.join(invalid)}")
    selected = tuple(name for name, value in flags.items() if value == "true")
    if not selected:
        raise ValueError("select at least one Python framework")
    return selected


def profile_metadata(
    framework: str, profile: str, optional_dependencies: dict[str, list[str]]
) -> dict[str, object]:
    """Define each profile's extras, source requirement, and audit scope once."""
    if profile == "base":
        extras: list[str] = []
    elif profile == "test":
        extras = sorted(optional_dependencies)
    elif profile == "deployment":
        extras = sorted(extra for extra in optional_dependencies if extra != "test")
    elif profile in optional_dependencies:
        extras = [profile]
    else:
        raise ValueError(f"unknown {framework} license profile: {profile}")
    return {
        "extras": extras,
        "source_required": profile in {"deployment", "test"},
        "scope": "development" if profile == "test" else "product",
    }


def matrix_rows(frameworks: tuple[str, ...] | None = None) -> list[dict[str, object]]:
    """Return every supported framework, CPython, and dependency-profile combination."""
    rows = []
    for framework in frameworks or selected_frameworks():
        path = ROOT / f"integrations/furiosa-opt-{framework}/pyproject.toml"
        project = tomllib.loads(path.read_text())["project"]
        versions = python_versions(project["requires-python"])
        optional_dependencies = project.get("optional-dependencies", {})
        runtime_profiles = ["base", *sorted(set(optional_dependencies) - {"test"})]
        for profile in [*runtime_profiles, "deployment"]:
            rows.extend(
                {
                    "framework": framework,
                    "python": version,
                    "profile": profile,
                    **profile_metadata(framework, profile, optional_dependencies),
                }
                for version in profile_python_versions(framework, profile, versions)
            )
        if "test" in optional_dependencies and "3.11" in versions:
            rows.append(
                {
                    "framework": framework,
                    "python": "3.11",
                    "profile": "test",
                    **profile_metadata(framework, "test", optional_dependencies),
                }
            )
    return rows


def main() -> None:
    rows = matrix_rows()
    print(json.dumps({"include": rows}, separators=(",", ":")))


if __name__ == "__main__":
    main()
