from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import ClassVar, Final, TypeVar, cast, final

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
RowT = TypeVar("RowT", bound=Mapping[str, object])


@dataclass(frozen=True)
class Device:
    """Exclusive RNGD chip allocation coordinated through a host FIFO gate and `flock` pool."""

    DEVICES: ClassVar[Path] = Path("/dev/rngd")
    POOL: ClassVar[Path] = Path("/tmp/furiosa-rngd-pool")
    GATE: ClassVar[Path] = Path("/tmp/furiosa-rngd-gate.lock")
    POLL: ClassVar[float] = 0.05
    NODE: ClassVar[re.Pattern[str]] = re.compile(r"^npu([0-9]+)mgmt$")

    chips: tuple[int, ...]

    @classmethod
    def installed(cls, devices: Path = DEVICES) -> tuple[int, ...]:
        """Numerically sorted chip indices exposed under `devices`."""
        if not devices.is_dir():
            return ()
        return tuple(
            sorted(
                int(match.group(1))
                for entry in devices.iterdir()
                if (match := cls.NODE.match(entry.name))
            )
        )

    @classmethod
    @contextmanager
    def open(
        cls,
        count: int,
        *,
        devices: Path = DEVICES,
        pool: Path = POOL,
        gate: Path | None = None,
        timeout: float = 600.0,
    ) -> Generator[Device]:
        """Open `count` exclusive RNGD chips via FIFO gate + per-chip `flock` locks."""
        if sys.platform == "win32":
            raise OSError("RNGD chip leasing requires POSIX flock")
        import fcntl

        if count < 1:
            raise ValueError(f"chip count must be at least 1, got {count}")

        available = cls.installed(devices)
        if len(available) < count:
            raise RuntimeError(f"need {count} RNGD chips, found {len(available)} in {devices}")

        gate_path = (
            gate if gate is not None else (cls.GATE if pool == cls.POOL else pool / "gate.lock")
        )
        pool.mkdir(parents=True, exist_ok=True)
        gate_path.parent.mkdir(parents=True, exist_ok=True)

        def try_lock(stack: ExitStack, path: Path) -> bool:
            with ExitStack() as probe:
                lock = probe.enter_context(path.open("a+b"))
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                _ = stack.enter_context(probe.pop_all())
                return True

        def acquire(deadline: float) -> tuple[tuple[int, ...], ExitStack]:
            while True:
                with ExitStack() as attempt:
                    held: list[int] = []
                    for chip in available:
                        if try_lock(attempt, pool / f"chip-{chip}.lock"):
                            held.append(chip)
                            if len(held) == count:
                                return tuple(held), attempt.pop_all()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for {count} free RNGD chips")
                time.sleep(cls.POLL)

        with ExitStack() as lease:
            with gate_path.open("a+b") as gate_file:
                fcntl.flock(gate_file.fileno(), fcntl.LOCK_EX)
                held, locks = acquire(time.monotonic() + timeout)
                _ = lease.enter_context(locks)
            yield cls(held)

    @property
    def visible(self) -> str:
        """Format leased chip indices for `FURIOSA_VISIBLE_CHIPS`."""
        return ",".join(map(str, self.chips))

    def env(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        """Environment mapping binding `FURIOSA_VISIBLE_CHIPS` to this device."""
        return dict(os.environ if base is None else base) | {"FURIOSA_VISIBLE_CHIPS": self.visible}

    @contextmanager
    def bind(self) -> Generator[None]:
        """Bind `FURIOSA_VISIBLE_CHIPS` for the scope and restore the prior value."""
        previous = os.environ.get("FURIOSA_VISIBLE_CHIPS")
        os.environ["FURIOSA_VISIBLE_CHIPS"] = self.visible
        try:
            yield
        finally:
            if previous is None:
                _ = os.environ.pop("FURIOSA_VISIBLE_CHIPS", None)
            else:
                os.environ["FURIOSA_VISIBLE_CHIPS"] = previous


@dataclass(frozen=True)
class Inventory:
    """Shared view of `docs/models/inventory.json`."""

    PATH: ClassVar[Path] = REPO_ROOT / "docs/models/inventory.json"

    tasks: Mapping[str, Mapping[str, object]]
    models: tuple[dict[str, object], ...]
    fixtures: tuple[dict[str, object], ...]

    @classmethod
    def load(cls, path: Path = PATH) -> Inventory:
        raw = cast("dict[str, object]", json.loads(path.read_text()))
        tasks = cast("Mapping[str, Mapping[str, object]]", raw.get("tasks", {}))
        models = tuple(cast("list[dict[str, object]]", raw.get("models", [])))
        fixtures = tuple(cast("list[dict[str, object]]", raw.get("fixtures", [])))
        return cls(tasks=tasks, models=models, fixtures=fixtures)

    def revision(self, checkpoint: str) -> str:
        """Pinned commit SHA for `checkpoint` across models and test fixtures."""
        for entry in (*self.models, *self.fixtures):
            if entry.get("id") == checkpoint and isinstance((rev := entry.get("revision")), str):
                return rev
        raise KeyError(checkpoint)

    def row(self, checkpoint: str) -> dict[str, object]:
        """Inventory model row for `checkpoint`."""
        for entry in self.models:
            if entry.get("id") == checkpoint:
                return entry
        raise KeyError(checkpoint)

    def task(self, name: str) -> list[dict[str, object]]:
        """Model rows belonging to `name`."""
        return [entry for entry in self.models if entry.get("task") == name]

    def quantized(self) -> frozenset[str]:
        """Model IDs declaring a quantization configuration."""
        return frozenset(
            row_id
            for entry in self.models
            if entry.get("quantization") and isinstance((row_id := entry.get("id")), str)
        )

    def nonquantized(self) -> frozenset[str]:
        """Model IDs without a quantization configuration."""
        return frozenset(
            row_id
            for entry in self.models
            if not entry.get("quantization") and isinstance((row_id := entry.get("id")), str)
        )

    @staticmethod
    def signature(row: Mapping[str, object]) -> str:
        """Canonical `(architecture, quantization, serve)` signature for an inventory row."""
        return json.dumps(
            [row.get("architecture"), row.get("quantization"), row.get("serve", [])],
            sort_keys=True,
        )

    @staticmethod
    def select(rows: Sequence[RowT], *, all_models: bool | None = None) -> list[RowT]:
        """Every row when `--all-models` is active, else the first row per unique signature."""
        if Session.current.all_models if all_models is None else all_models:
            return list(rows)
        seen: set[str] = set()
        selected: list[RowT] = []
        for entry in rows:
            key = Inventory.signature(entry)
            if key not in seen:
                seen.add(key)
                selected.append(entry)
        return selected


INVENTORY: Final = Inventory.load()


@dataclass(frozen=True)
class Session:
    """Active pytest CLI options shared across test modules."""

    all_models: bool = False
    references: Path | None = None
    current: ClassVar[Session]

    @classmethod
    def default_references(cls) -> Path:
        """Default XDG cache directory for reference outputs."""
        base = Path(xdg) if (xdg := os.environ.get("XDG_CACHE_HOME")) else Path.home() / ".cache"
        return base / "furiosa-opt-models" / "references"

    @classmethod
    def configure(cls, config: pytest.Config) -> Session:
        """Read Furiosa CLI options from `config` and store them as the active session."""
        raw: object = config.getoption("--references", default=None)
        session = cls(
            all_models=bool(config.getoption("--all-models", default=False)),
            references=Path(raw) if isinstance(raw, (Path, str)) else None,
        )
        cls.current = session
        return session

    @classmethod
    def references_dir(cls, config: pytest.Config | None = None) -> Path:
        """Configured `--references` directory, or the XDG cache default."""
        if config is not None:
            raw: object = config.getoption("--references", default=None)
            return Path(raw) if isinstance(raw, (Path, str)) else cls.default_references()
        return (
            cls.current.references
            if cls.current.references is not None
            else cls.default_references()
        )


Session.current = Session()


@final
class GroupOrder:
    """Assign and preserve contiguous xdist `loadgroup` groups by module-fixture setup."""

    NAME: Final = "furiosa-group-order"

    @classmethod
    def canonical(cls, value: object) -> object:
        """Canonical JSON-serializable encoding of a module-fixture parameter value."""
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
                    [[k, cls.canonical(v)] for k, v in fields.items()],
                ]
            return ["tuple", [cls.canonical(item) for item in elements]]
        if isinstance(value, list):
            elements = cast("list[object]", value)
            return ["list", [cls.canonical(item) for item in elements]]
        if isinstance(value, dict):
            entries = cast("dict[object, object]", value)
            pairs: list[list[object]] = []
            for k, v in entries.items():
                if not isinstance(k, str):
                    raise TypeError(
                        f"unsupported module fixture dict key type: {type(k).__qualname__}"
                    )
                pairs.append([k, cls.canonical(v)])
            pairs.sort(key=lambda pair: cast("str", pair[0]))
            return ["dict", pairs]
        raise TypeError(f"unsupported module fixture parameter type: {type(value).__qualname__}")

    @classmethod
    def group(cls, item: pytest.Item) -> str | None:
        """Group key for `item`'s module-scoped fixtures, or None when it uses none."""
        if not isinstance(item, pytest.Function):
            return None
        defs = item._fixtureinfo.name2fixturedefs  # pyright: ignore[reportPrivateUsage]
        scoped = sorted(
            name for name, chain in defs.items() if chain and chain[-1].scope == "module"
        )
        if not scoped:
            return None
        params: list[tuple[str, str]] = []
        if hasattr(item, "callspec"):
            values = item.callspec.params
            params = [
                (name, json.dumps(cls.canonical(values[name]), sort_keys=True, allow_nan=False))
                for name in scoped
                if name in values
            ]
        path = Path(os.path.relpath(item.path, item.config.rootpath)).as_posix()
        digest = hashlib.sha256(json.dumps([path, params]).encode()).hexdigest()[:16]
        return f"{item.path.stem}-{digest}"

    @staticmethod
    def effective(item: pytest.Item) -> str | None:
        """Effective xdist `loadgroup` key across positional, keyword, and stacked marks."""
        names = {
            str(mark.args[0] if mark.args else mark.kwargs.get("name", "default"))
            for mark in item.iter_markers("xdist_group")
        }
        return "_".join(sorted(names)) if names else None

    @classmethod
    def assign(cls, items: list[pytest.Item]) -> None:
        """Share each module-scoped fixture instance on one worker while parallelizing setups."""
        for item in items:
            if item.get_closest_marker("xdist_group") is not None:
                continue
            if (name := cls.group(item)) is not None:
                item.add_marker(pytest.mark.xdist_group(name))

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        """Keep items sharing a module-fixture group contiguous after fixture reordering."""
        positions: dict[str, int] = {}
        buckets: list[list[pytest.Item]] = []
        for item in items:
            key = self.effective(item)
            if key is None:
                buckets.append([item])
            elif key in positions:
                buckets[positions[key]].append(item)
            else:
                positions[key] = len(buckets)
                buckets.append([item])
        items[:] = [item for bucket in buckets for item in bucket]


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


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    _ = Session.configure(config)
    if not config.pluginmanager.hasplugin("xdist"):
        config.addinivalue_line(
            "markers", "xdist_group(name): run marked tests on one xdist worker"
        )
    if not config.pluginmanager.has_plugin(GroupOrder.NAME):
        _ = config.pluginmanager.register(GroupOrder(), name=GroupOrder.NAME)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    GroupOrder.assign(items)
