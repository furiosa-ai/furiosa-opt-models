import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path, PurePath
from typing import Final, cast

import pytest
from integrations import selection, visible

_CHIP_MARKS: Final = ("chips2", "chips4", "chips8")
_ORDER_PLUGIN: Final = "furiosa-group-order"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("furiosa")
    group.addoption(
        "--chips",
        type=int,
        default=1,
        help="RNGD chips assigned to each xdist worker",
    )
    group.addoption(
        "--scope",
        choices=("pr", "nightly"),
        default="nightly",
        help="inventory scope to run",
    )
    group.addoption(
        "--models",
        default="",
        help="comma-separated inventory model IDs to run",
    )
    group.addoption(
        "--require-devices",
        action="store_true",
        default=False,
        help="fail if fewer than --chips RNGD management devices are visible",
    )


def _effective_group(item: pytest.Item) -> str | None:
    # Match xdist loadgroup's effective group key across positional, keyword, and stacked marks.
    names = {
        str(mark.args[0] if mark.args else mark.kwargs.get("name", "default"))
        for mark in item.iter_markers("xdist_group")
    }
    return "_".join(sorted(names)) if names else None


class _GroupOrder:
    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        # Keep items sharing a module-fixture group contiguous after pytest's fixture reordering.
        positions: dict[str, int] = {}
        buckets: list[list[pytest.Item]] = []
        for item in items:
            key = _effective_group(item)
            if key is None:
                buckets.append([item])
            elif key in positions:
                buckets[positions[key]].append(item)
            else:
                positions[key] = len(buckets)
                buckets.append([item])
        items[:] = [item for bucket in buckets for item in bucket]


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    size = cast("int", config.getoption("--chips", default=1))
    if size < 1:
        raise pytest.UsageError(f"--chips must be a positive integer, got {size}")
    raw_scope = cast("str", config.getoption("--scope", default="nightly"))
    raw_models = cast("str", config.getoption("--models", default=""))
    try:
        scope = selection.parse_scope(raw_scope)
        known = frozenset(entry.id for entry in selection.load_inventory().models)
        models = selection.parse_models(raw_models, known=known)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    _ = selection.configure(scope, models)

    require_devices = bool(config.getoption("--require-devices", default=False))

    # An xdist worker sees only its share of the chips, from before any test module imports.
    if worker := os.environ.get("PYTEST_XDIST_WORKER"):
        devices = visible.installed()
        if not devices:
            if require_devices:
                raise RuntimeError(
                    f"xdist worker {worker} requires {size} RNGD devices, but none were found"
                )
        else:
            chips = visible.share(worker, size)
            if len(chips) != size:
                raise RuntimeError(
                    f"xdist worker {worker} requires {size} chips from {devices}, got {chips}"
                )
            os.environ["FURIOSA_VISIBLE_CHIPS"] = ",".join(map(str, chips))
    elif require_devices:
        devices = visible.installed()
        if len(devices) < size:
            raise RuntimeError(
                f"--require-devices needs at least {size} RNGD devices, found {len(devices)}"
            )

    if not config.pluginmanager.hasplugin("xdist"):
        config.addinivalue_line(
            "markers", "xdist_group(name): run marked tests on one xdist worker"
        )
    if not config.pluginmanager.has_plugin(_ORDER_PLUGIN):
        _ = config.pluginmanager.register(_GroupOrder(), name=_ORDER_PLUGIN)


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    # Marks are applied after import, but framework suites require wheels even to collect.
    if (
        config.option.markexpr == "cpu"
        and collection_path.name == "tests"
        and collection_path.parent.name in ("furiosa-opt-vllm", "furiosa-opt-sglang")
    ):
        return True
    return None


def _canonical(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, (int, float, str)):
        return [type(value).__qualname__, value]
    if isinstance(value, PurePath):
        return ["Path", value.as_posix()]
    if type(value).__name__ == "NotSetType":
        return ["NotSetType"]
    if isinstance(value, tuple):
        elements = cast("tuple[object, ...]", value)
        asdict = getattr(elements, "_asdict", None)
        if hasattr(elements, "_fields") and callable(asdict):
            fields = cast("Mapping[str, object]", asdict())
            return [
                type(elements).__qualname__,
                [[k, _canonical(v)] for k, v in fields.items()],
            ]
        return ["tuple", [_canonical(item) for item in elements]]
    if isinstance(value, list):
        elements = cast("list[object]", value)
        return ["list", [_canonical(item) for item in elements]]
    if isinstance(value, dict):
        entries = cast("dict[object, object]", value)
        pairs: list[list[object]] = []
        for k, v in entries.items():
            if not isinstance(k, str):
                raise TypeError(f"unsupported module fixture dict key type: {type(k).__qualname__}")
            pairs.append([k, _canonical(v)])
        pairs.sort(key=lambda pair: cast("str", pair[0]))
        return ["dict", pairs]
    raise TypeError(f"unsupported module fixture parameter type: {type(value).__qualname__}")


def _encode(value: object) -> str:
    return json.dumps(_canonical(value), sort_keys=True, allow_nan=False)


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
        chip_marks = [name for name in _CHIP_MARKS if item.get_closest_marker(name) is not None]
        if len(chip_marks) > 1:
            raise pytest.UsageError(
                f"{item.nodeid} carries conflicting chip-class marks: {', '.join(chip_marks)}"
            )
        if item.get_closest_marker("xdist_group") is not None:
            continue
        if (name := _group(item)) is not None:
            item.add_marker(pytest.mark.xdist_group(name))
