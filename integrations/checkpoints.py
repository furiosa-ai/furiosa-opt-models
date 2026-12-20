"""Opt in to tests whose composite checkpoint is supplied locally."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("local checkpoints")
    # Both framework NPU conftests share one parser in a combined selection.
    if any("--checkpoint" in option.names() for option in group.options):
        return
    group.addoption(
        "--checkpoint",
        type=Path,
        default=None,
        metavar="PATH",
        help="local composite checkpoint for tests marked local_checkpoint",
    )


def checkpoint_path(config: pytest.Config) -> Path:
    """Validate a local directory without resolving its cache-overlay symlinks."""
    selected: Path | None = config.getoption("--checkpoint")
    if selected is None:
        pytest.fail("local checkpoint tests require --checkpoint PATH", pytrace=False)
    checkpoint = Path(os.path.abspath(selected))
    if not checkpoint.is_dir():
        pytest.fail(f"local checkpoint directory missing at {checkpoint}", pytrace=False)
    return checkpoint


class LocalCheckpoints:
    """Share one fixture and opt-in gate across selected NPU suites."""

    NAME = "furiosa-local-checkpoints"

    @pytest.fixture(scope="module")
    def local_checkpoint(self, pytestconfig: pytest.Config) -> Path:
        return checkpoint_path(pytestconfig)

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        disabled = pytest.mark.skip(reason="requires explicit --checkpoint PATH")
        for item in items:
            if (
                item.get_closest_marker("local_checkpoint") is not None
                and item.config.getoption("--checkpoint") is None
            ):
                item.add_marker(disabled)


def pytest_configure(config: pytest.Config) -> None:
    if not config.pluginmanager.has_plugin(LocalCheckpoints.NAME):
        config.pluginmanager.register(LocalCheckpoints(), name=LocalCheckpoints.NAME)
