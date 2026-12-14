"""Shared pytest fixtures for host and device scheduler contracts."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Returns the anonymous fixture directory under `tests/fixtures/`."""
    return Path(__file__).parent / "fixtures"
