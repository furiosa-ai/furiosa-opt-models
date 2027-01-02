"""Options, marks and fixtures that the tests of both plugins share."""

from __future__ import annotations

import gc
import traceback
from collections.abc import Generator
from pathlib import Path
from typing import Final, Literal, NamedTuple

import pytest

from tests.integrations.groups import GroupOrder
from tests.integrations.inventory import INVENTORY, REPO_ROOT


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("furiosa")
    group.addoption(
        "--all-models",
        action="store_true",
        default=False,
        help="run inventory accuracy tests across every checkpoint instead of one per signature",
    )
    group.addoption(
        "--references",
        type=Path,
        default=None,
        help="Directory of reference outputs (default: XDG cache furiosa-opt-models/references)",
    )
    group.addoption(
        "--checkpoint",
        type=Path,
        default=None,
        metavar="PATH",
        help="local copy of the checkpoint for tests marked checkpoint(id=..., source='local')",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    if not config.pluginmanager.hasplugin("xdist"):
        config.addinivalue_line(
            "markers", "xdist_group(name): run marked tests on one xdist worker"
        )
    if not config.pluginmanager.has_plugin(GroupOrder.NAME):
        _ = config.pluginmanager.register(GroupOrder(), name=GroupOrder.NAME)


KINDS: Final = ("decoder", "encoder", "diffusion")


def axes(path: Path) -> list[pytest.MarkDecorator]:
    """The tier, framework and model kind that the directory of the test file `path` states."""
    if not path.is_relative_to(REPO_ROOT):
        return []
    match path.relative_to(REPO_ROOT).parts:
        case ("integrations", plugin, "tests", tier, directory, _):
            framework = plugin.removeprefix("furiosa-opt-")
            marks = [getattr(pytest.mark, tier), getattr(pytest.mark, framework)]
            return [*marks, pytest.mark.kind(name=directory)] if directory in KINDS else marks
        case _:
            return [pytest.mark.cpu]


class Checkpoint(NamedTuple):
    """A `checkpoint` mark: the inventory entry a test opens, from the Hub's cache or a local
    copy."""

    id: str
    source: Literal["hub", "local"] = "hub"

    @classmethod
    def of(cls, node: pytest.Item | pytest.Collector) -> Checkpoint | None:
        """The mark closest to `node`, or none."""
        mark = node.get_closest_marker("checkpoint")
        if mark is None:
            return None
        if mark.args:
            raise ValueError(f"checkpoint mark takes keyword arguments only, not {mark.args!r}")
        checkpoint = cls(**mark.kwargs)
        _ = INVENTORY.entry(checkpoint.id)
        if checkpoint.source not in ("hub", "local"):
            raise ValueError(f"checkpoint mark `source` is hub or local, not {checkpoint.source!r}")
        return checkpoint


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        for mark in axes(item.path):
            item.add_marker(mark)
        checkpoint = Checkpoint.of(item)
        if (
            checkpoint is not None
            and checkpoint.source == "local"
            and item.config.getoption("--checkpoint") is None
        ):
            item.add_marker(pytest.mark.skip(reason="requires --checkpoint PATH"))
    GroupOrder.assign(items)


@pytest.fixture(scope="module")
def checkpoint(request: pytest.FixtureRequest) -> Path:
    """The directory of the checkpoint that the module's `checkpoint` mark names."""
    marked = Checkpoint.of(request.node)
    if marked is None:
        pytest.fail("the `checkpoint` fixture needs a module-level checkpoint mark", pytrace=False)
    if marked.source == "hub":
        return Path(INVENTORY.snapshot(marked.id))
    selected: Path | None = request.config.getoption("--checkpoint")
    assert selected is not None, "collection skips a local checkpoint that is not given"
    try:
        return INVENTORY.local(marked.id, selected)
    except ValueError as error:
        pytest.fail(str(error), pytrace=False)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[object]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Release traceback frames after formatting so failed tests do not keep NPU devices open."""
    _ = item
    report = yield
    if call.excinfo is not None:
        traceback.clear_frames(call.excinfo.tb)
        _ = gc.collect()
    return report
