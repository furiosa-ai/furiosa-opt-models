"""The checkpoints the model inventory pins, and which of them a pytest run selects."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Final, Literal, NotRequired, TypedDict, TypeVar, cast

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
RowT = TypeVar("RowT", bound=Mapping[str, object])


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


class Generation(TypedDict):
    """A request, and the media it returns."""

    request: dict[str, Any]
    media: Media


class Part(TypedDict):
    """The served directory of a composite repository, whose `model_index.json` alone has
    `marker`."""

    directory: str
    marker: str


class Fixture(TypedDict):
    """An ancillary test checkpoint or dataset."""

    id: str
    revision: str
    type: NotRequired[Literal["model", "dataset"]]
    download: NotRequired[list[str]]
    part: NotRequired[Part]
    generation: NotRequired[Generation]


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
        if (part := cast("Fixture", entry).get("part")) is not None:
            index = path / "model_index.json"
            fields = json.loads(index.read_text()) if index.is_file() else {}
            if part["marker"] not in fields:
                path /= part["directory"]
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

    def generation(self, checkpoint: str) -> Generation:
        """The generation request that the fixture `checkpoint` states."""
        for fixture in self.fixtures:
            if fixture["id"] == checkpoint and "generation" in fixture:
                return fixture["generation"]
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
