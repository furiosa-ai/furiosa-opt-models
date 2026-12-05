import hashlib
import json
import os
from pathlib import Path

import pytest
from integrations.visible import share

# An xdist worker sees only its share of the chips, from before any framework loads.
if (worker := os.environ.get("PYTEST_XDIST_WORKER")) and (
    chips := share(worker, int(os.environ.get("FURIOSA_TEST_CHIPS", "1")))
):
    os.environ["FURIOSA_VISIBLE_CHIPS"] = ",".join(map(str, chips))


def pytest_configure(config: pytest.Config) -> None:
    if not config.pluginmanager.hasplugin("xdist"):
        config.addinivalue_line(
            "markers", "xdist_group(name): run marked tests on one xdist worker"
        )


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    # Marks are applied after import, but framework suites require wheels even to collect.
    if config.option.markexpr == "cpu" and collection_path.name == "tests":
        return True
    return None


def _encode(value: object) -> str:
    try:
        return json.dumps([type(value).__qualname__, value], sort_keys=True, default=repr)
    except TypeError:
        return f"{type(value).__qualname__}:{value!r}"


def _group(item: pytest.Item) -> str | None:
    if not isinstance(item, pytest.Function):
        return None
    defs = item._fixtureinfo.name2fixturedefs  # pyright: ignore[reportPrivateUsage]
    scoped = sorted(name for name, chain in defs.items() if chain and chain[-1].scope == "module")
    if not scoped:
        return None
    params: list[tuple[str, str]] = []
    if hasattr(item, "callspec"):
        values = item.callspec.params
        params = [(name, _encode(values[name])) for name in scoped if name in values]
    path = Path(os.path.relpath(item.path, item.config.rootpath)).as_posix()
    digest = hashlib.sha256(json.dumps([path, params]).encode()).hexdigest()[:16]
    return f"{item.path.stem}-{digest}"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # Share each module-scoped fixture instance on one worker while parallelizing distinct setups.
    for item in items:
        if item.get_closest_marker("xdist_group") is not None:
            continue
        if (name := _group(item)) is not None:
            item.add_marker(pytest.mark.xdist_group(name))
