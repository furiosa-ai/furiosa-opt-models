from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import sys
import time
import traceback
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path, PurePath
from typing import (
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    NotRequired,
    TypedDict,
    TypeVar,
    cast,
    final,
)

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
RowT = TypeVar("RowT", bound=Mapping[str, object])


@dataclass(frozen=True)
class Device:
    """Exclusive RNGD chip allocation coordinated through a host FIFO gate and `flock` pool."""

    DEVICES: ClassVar[Path] = Path("/dev/rngd")
    POOL: ClassVar[Path] = Path("/tmp/furiosa-rngd-pool")
    GATE: ClassVar[Path] = Path("/tmp/furiosa-device.lock")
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
            try:
                yield cls(held)
            except BaseException as error:
                # Drop frames holding engine devices before releasing the chip lock.
                traceback.clear_frames(error.__traceback__)
                _ = gc.collect()
                raise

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


class Task(TypedDict, total=False):
    """The flags every row of a task documents."""

    serve: list[str]


class Row(TypedDict):
    """A served checkpoint and the task its tests serve."""

    id: str
    architecture: str
    task: str
    revision: str
    serve: NotRequired[list[str]]
    download: NotRequired[list[str]]
    reference: NotRequired[str]
    chat: NotRequired[bool]
    thinking: NotRequired[bool]
    tools: NotRequired[str]
    quantization: NotRequired[dict[str, list[str]]]
    precision_witness: NotRequired[bool]


class Media(TypedDict):
    """The one video and audio stream a generation returns."""

    height: int
    width: int
    frames: int
    fps: int
    sample_rate: int
    channels: int
    samples: int


class Fixture(TypedDict):
    """An ancillary test checkpoint or dataset."""

    id: str
    revision: str
    type: NotRequired[Literal["model", "dataset"]]
    download: NotRequired[list[str]]
    # The served part of a composite repository, whose `model_index.json` alone has `marker`.
    subfolder: NotRequired[str]
    marker: NotRequired[str]
    # A generation request, and what it returns.
    request: NotRequired[dict[str, Any]]
    media: NotRequired[Media]


@dataclass(frozen=True)
class Inventory:
    """The checkpoints `docs/models/inventory.json` pins."""

    PATH: ClassVar[Path] = REPO_ROOT / "docs/models/inventory.json"

    tasks: Mapping[str, Task]
    models: tuple[Row, ...]
    fixtures: tuple[Fixture, ...]

    @classmethod
    def load(cls, path: Path = PATH) -> Inventory:
        raw = cast("dict[str, object]", json.loads(path.read_text()))
        fixtures = tuple(cast("list[Fixture]", raw.get("fixtures", [])))
        for fixture in fixtures:
            kind = fixture.get("type", "model")
            if kind not in ("model", "dataset"):
                raise ValueError(f"unsupported inventory type {kind!r} for {fixture['id']}")
        return cls(
            tasks=cast("Mapping[str, Task]", raw.get("tasks", {})),
            models=tuple(cast("list[Row]", raw.get("models", []))),
            fixtures=fixtures,
        )

    @cached_property
    def revisions(self) -> Mapping[str, str]:
        """The commit SHA pinned for each checkpoint, a model or a fixture."""
        return {entry["id"]: entry["revision"] for entry in (*self.models, *self.fixtures)}

    def snapshot(self, checkpoint: str) -> str:
        """The cached snapshot directory of `checkpoint` at its pinned revision and patterns."""
        entry = self.entry(checkpoint)
        import huggingface_hub

        patterns = entry.get("download")
        download = cast("Callable[..., str]", huggingface_hub.snapshot_download)
        return download(
            checkpoint,
            repo_type=entry.get("type", "model"),
            revision=entry["revision"],
            allow_patterns=list(patterns) if patterns is not None else None,
        )

    def local(self, checkpoint: str, selected: Path) -> Path:
        """The served directory of `checkpoint` in its local copy `selected`, by the caller's own
        path: an overlay's symlinks stay unresolved."""
        entry, path = self.entry(checkpoint), Path(os.path.abspath(selected))
        if (subfolder := entry.get("subfolder")) is not None:
            index = path / "model_index.json"
            fields = json.loads(index.read_text()) if index.is_file() else {}
            if entry["marker"] not in fields:
                path /= subfolder
        if not path.is_dir():
            raise ValueError(f"{checkpoint} has no {path.name} directory at {path}")
        for parent in (path, *path.parents):
            if parent.parent.name == "snapshots" and parent.name != entry["revision"]:
                raise ValueError(f"{checkpoint} pins revision {entry['revision']}, not {parent}")
        return path

    def entry(self, checkpoint: str) -> Row | Fixture:
        """The model row or fixture of `checkpoint`."""
        for entry in (*self.models, *self.fixtures):
            if entry["id"] == checkpoint:
                return entry
        raise KeyError(checkpoint)

    def row(self, checkpoint: str) -> Row:
        """The model row of `checkpoint`."""
        for row in self.models:
            if row["id"] == checkpoint:
                return row
        raise KeyError(checkpoint)

    def task(self, name: str) -> list[Row]:
        """The model rows of task `name`."""
        return [row for row in self.models if row["task"] == name]

    def quantized(self) -> frozenset[str]:
        """The models that declare a quantization."""
        return frozenset(row["id"] for row in self.models if row.get("quantization"))

    def nonquantized(self) -> frozenset[str]:
        """The models that declare no quantization."""
        return frozenset(row["id"] for row in self.models if not row.get("quantization"))

    @staticmethod
    def signature(row: Mapping[str, object]) -> str:
        """The `(architecture, quantization, serve)` a row's kernels and server depend on."""
        return json.dumps(
            [row.get("architecture"), row.get("quantization"), row.get("serve", [])],
            sort_keys=True,
        )


INVENTORY: Final = Inventory.load()


@dataclass(frozen=True)
class Session:
    """The options a pytest run was started with."""

    all_models: bool = False
    references: Path = field(
        default_factory=lambda: (
            Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "furiosa-opt-models/references"
        )
    )

    @classmethod
    def of(cls, config: pytest.Config) -> Session:
        """The session `config` describes."""
        session = cls(all_models=bool(config.getoption("--all-models", default=False)))
        references: Path | None = config.getoption("--references", default=None)
        return session if references is None else replace(session, references=references)

    def select(self, rows: Sequence[RowT]) -> list[RowT]:
        """Every row under `--all-models`, else the first row of each signature."""
        if self.all_models:
            return list(rows)
        first: dict[str, RowT] = {}
        for row in rows:
            _ = first.setdefault(Inventory.signature(row), row)
        return list(first.values())

    def precision_witnesses(self) -> list[Row]:
        """The row of each precision (BF16, FP8) under `--all-models`, else of BF16 alone."""
        return [
            row
            for row in INVENTORY.models
            if row.get("precision_witness") and (self.all_models or not row.get("quantization"))
        ]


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
        checkpoint = cls(*mark.args, **mark.kwargs)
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
    selected: Path = request.config.getoption("--checkpoint")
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
