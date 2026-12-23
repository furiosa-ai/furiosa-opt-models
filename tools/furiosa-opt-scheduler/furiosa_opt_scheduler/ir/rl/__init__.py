"""Loader for compiler `rlir-structure` JSON dumps projected onto `ir.work.Graph`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from ...result import Err, Ok, Result
from ..schema import ParseError
from ..work import Edge, Graph
from .loops import (
    LoopStructure,
    SingleLoop,
    UnsupportedCommand,
    UnsupportedLoop,
    path_scale,
    resolve_loops,
)
from .schema import RawRlCommand, RawRlDocument, RlCommandKind, RlContext, RlSchema

__all__ = [
    "LoopStructure",
    "RlIr",
    "SingleLoop",
    "UnsupportedCommand",
    "UnsupportedLoop",
    "load",
]


@dataclass(frozen=True, slots=True)
class RlIr:
    """Lowered RLIR hardware work graph, PE text sizes, task count, and loop structure."""

    schema: RlSchema
    function: str
    chips: int
    graph: Graph
    pe_text: tuple[int, ...]
    tasks: int
    unsupported: tuple[UnsupportedCommand, ...] = ()
    loop_structure: LoopStructure = SingleLoop(1)

    @property
    def loop_trips(self) -> int | None:
        """Trip count for a single static outer loop, or `None` when unsupported."""
        match self.loop_structure:
            case SingleLoop(trips=trips):
                return trips
            case UnsupportedLoop():
                return None

    def require_complete(self) -> Result[RlIr, tuple[str, ...]]:
        """Verifies all commands projected to physical work and loop structure is unambiguous."""
        reasons = (
            *(
                f"{self.function}: unsupported command {u.origin or u.kind!r} "
                f"({u.reason}, {u.cycles} cycles)"
                for u in self.unsupported
            ),
            *(
                (f"{self.function}: {self.loop_structure.reason}",)
                if isinstance(self.loop_structure, UnsupportedLoop)
                else ()
            ),
        )
        return Err(reasons) if reasons else Ok(self)


def load(path: Path) -> Result[RlIr, ParseError]:
    """Loads compiler `rlir-structure` JSON and projects it onto `ir.work.Graph`."""
    try:
        doc = RawRlDocument.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        return Err(ParseError(path, str(exc)))
    if doc.schema_id is RlSchema.V2 and doc.tasks is not None and doc.tasks < 1:
        return Err(ParseError(path, f"invalid 'tasks' count: {doc.tasks!r}"))
    loops = tuple(
        cmd
        for cmd in doc.commands
        if cmd.context is RlContext.CONTROL and cmd.kind is RlCommandKind.LOOP
    )
    loop_specs = {
        cmd.path: cmd.loop_info for cmd in loops if cmd.path and cmd.loop_info is not None
    }
    missing = tuple(sorted(cmd.path or "<unnamed>" for cmd in loops if cmd.loop_info is None))
    branch_parents = {
        cmd.path.rsplit("/", 1)[0]
        for cmd in doc.commands
        if cmd.context is RlContext.CONTROL and cmd.kind == "branch" and "/" in cmd.path
    }
    loop_structure, outer_path, static_loops = resolve_loops(loop_specs, branch_parents, missing)
    trips = loop_structure.trips if isinstance(loop_structure, SingleLoop) else 1
    raw_projected = tuple((cmd, cmd.project(doc.chips)) for cmd in doc.commands)
    unsupported = tuple(out for _, out in raw_projected if isinstance(out, UnsupportedCommand))
    projected = tuple(
        (cmd, out.scale(path_scale(cmd.path, outer_path, trips, static_loops)))
        for cmd, out in raw_projected
        if out is not None and not isinstance(out, UnsupportedCommand)
    )
    producers: dict[int, str] = {}

    def step_edges(cmd: RawRlCommand, origin: str) -> tuple[Edge, ...]:
        found = tuple(
            Edge(src, origin, "data")
            for tid in cmd.inputs
            if (src := producers.get(tid)) is not None and src != origin
        )
        producers.update(dict.fromkeys(cmd.outputs, origin))
        return found

    items = tuple(item for _, item in projected)
    edges = tuple(edge for cmd, item in projected for edge in step_edges(cmd, item.origin))
    allocs = doc.addresses.allocations() if doc.addresses is not None else ()
    return Ok(
        RlIr(
            schema=doc.schema_id,
            function=doc.function or path.stem,
            chips=doc.chips,
            graph=Graph(items, edges, allocs),
            pe_text=doc.pe_text or (),
            tasks=doc.tasks if doc.tasks is not None else 1,
            unsupported=unsupported,
            loop_structure=loop_structure,
        )
    )
