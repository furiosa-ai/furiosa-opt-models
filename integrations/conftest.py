import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePath
from typing import Final, TypeVar, cast

import pytest
from integrations import reference as _reference

_ORDER_PLUGIN: Final = "furiosa-group-order"
_CHIP_NODE: Final = re.compile(r"^npu([0-9]+)mgmt$")
_DEFAULT_DEVICES: Final = Path("/dev/rngd")
_DEFAULT_POOL: Final = Path("/tmp/furiosa-rngd-pool")
_DEFAULT_GATE: Final = Path("/tmp/furiosa-rngd-gate.lock")
_POLL_SECONDS: Final = 0.05
RowT = TypeVar("RowT", bound=Mapping[str, object])

_all_models = False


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


def all_models() -> bool:
    """Whether `--all-models` was passed to pytest."""
    return _all_models


def _configured_references(config: pytest.Config) -> Path | None:
    value: object = config.getoption("--references", default=None)
    return Path(value) if isinstance(value, (Path, str)) else None


def references_dir(config: pytest.Config | None = None) -> Path:
    """Configured `--references` directory, or the XDG cache default."""
    if config is None:
        return _reference.references_dir()
    if (configured := _configured_references(config)) is not None:
        return configured
    return _reference.default_references_dir()


def signature_key(row: Mapping[str, object]) -> str:
    """Canonical `(architecture, quantization, serve)` signature for an inventory row."""
    return json.dumps(
        [row.get("architecture"), row.get("quantization"), row.get("serve", [])],
        sort_keys=True,
    )


def select_signatures(rows: Sequence[RowT], *, include_all: bool | None = None) -> list[RowT]:
    """Every row when `--all-models` is active, else the first row per unique signature."""
    if _all_models if include_all is None else include_all:
        return list(rows)
    seen: set[str] = set()
    selected: list[RowT] = []
    for row in rows:
        key = signature_key(row)
        if key not in seen:
            seen.add(key)
            selected.append(row)
    return selected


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
    global _all_models
    _all_models = bool(config.getoption("--all-models", default=False))
    _reference.set_references_dir(_configured_references(config))

    if not config.pluginmanager.hasplugin("xdist"):
        config.addinivalue_line(
            "markers", "xdist_group(name): run marked tests on one xdist worker"
        )
    if not config.pluginmanager.has_plugin(_ORDER_PLUGIN):
        _ = config.pluginmanager.register(_GroupOrder(), name=_ORDER_PLUGIN)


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
        if item.get_closest_marker("xdist_group") is not None:
            continue
        if (name := _group(item)) is not None:
            item.add_marker(pytest.mark.xdist_group(name))


def installed_chips(devices: Path = _DEFAULT_DEVICES) -> tuple[int, ...]:
    """Numerically sorted chip indices exposed under `devices` (default `/dev/rngd`)."""
    if not devices.is_dir():
        return ()
    return tuple(
        sorted(
            int(match.group(1))
            for entry in devices.iterdir()
            if (match := _CHIP_NODE.match(entry.name))
        )
    )


def visible_chips(chips: Sequence[int]) -> str:
    """Format leased chip indices for `FURIOSA_VISIBLE_CHIPS`."""
    return ",".join(map(str, chips))


@contextmanager
def open_chips(
    count: int,
    *,
    devices: Path = _DEFAULT_DEVICES,
    pool: Path = _DEFAULT_POOL,
    gate: Path | None = None,
    timeout: float = 600.0,
) -> Generator[tuple[int, ...], None, None]:
    """Open `count` exclusive RNGD chips via FIFO gate + per-chip `flock` locks."""
    if sys.platform == "win32":
        raise OSError("RNGD chip leasing requires POSIX flock")
    import fcntl

    if count < 1:
        raise ValueError(f"chip count must be at least 1, got {count}")

    available = installed_chips(devices)
    if len(available) < count:
        raise RuntimeError(f"need {count} RNGD chips, found {len(available)} in {devices}")

    gate_path = (
        gate
        if gate is not None
        else (_DEFAULT_GATE if pool == _DEFAULT_POOL else pool / "gate.lock")
    )
    pool.mkdir(parents=True, exist_ok=True)
    gate_path.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as lease:
        with gate_path.open("a+b") as gate_file:
            fcntl.flock(gate_file.fileno(), fcntl.LOCK_EX)
            held, locks = _acquire(available, count, pool, time.monotonic() + timeout)
            _ = lease.enter_context(locks)

        yield held


def _try_lock(stack: ExitStack, path: Path) -> bool:
    if sys.platform == "win32":
        raise OSError("RNGD chip leasing requires POSIX flock")
    import fcntl

    with ExitStack() as probe:
        lock = probe.enter_context(path.open("a+b"))
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False

        _ = stack.enter_context(probe.pop_all())
        return True


def _acquire(
    available: tuple[int, ...], count: int, pool: Path, deadline: float
) -> tuple[tuple[int, ...], ExitStack]:
    while True:
        with ExitStack() as attempt:
            held: list[int] = []
            for chip in available:
                if _try_lock(attempt, pool / f"chip-{chip}.lock"):
                    held.append(chip)
                    if len(held) == count:
                        return tuple(held), attempt.pop_all()

        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {count} free RNGD chips")

        time.sleep(_POLL_SECONDS)
