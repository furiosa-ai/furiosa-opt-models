"""Every Cargo workspace member is tested or archived by the build workflow."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Final, cast

import pytest

pytestmark = pytest.mark.cpu

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
_TEST_CMD: Final = re.compile(r"\bcargo\s+(?:test|furiosa-opt\s+nextest\s+archive)\b([^\n]+)")
_PACKAGE_FLAG: Final = re.compile(r"(?:-p|--package)(?:\s+|=)([A-Za-z0-9_-]+)")


def test_every_workspace_member_is_covered_in_build_workflow() -> None:
    """Every Cargo workspace crate is covered by host tests or the device test archive."""
    cargo = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text())
    members = cast("list[str]", cargo.get("workspace", {}).get("members", []))
    assert members, "Cargo.toml defines no workspace members"
    packages: set[str] = set()
    for pattern in members:
        matched = sorted(REPO_ROOT.glob(pattern))
        assert matched, f"Workspace member pattern {pattern!r} matched no paths"
        for directory in matched:
            manifest = tomllib.loads((directory / "Cargo.toml").read_text())
            packages.add(cast("str", manifest["package"]["name"]))

    workflow = (REPO_ROOT / ".github/workflows/build.yml").read_text().replace("\\\n", " ")
    covered = {
        pkg
        for match in _TEST_CMD.finditer(workflow)
        for pkg in _PACKAGE_FLAG.findall(match.group(1))
    }
    missing = sorted(packages - covered)
    extra = sorted(covered - packages)
    assert not missing and not extra, (
        f"Workspace test coverage mismatch: uncovered={missing}, stale={extra}"
    )
