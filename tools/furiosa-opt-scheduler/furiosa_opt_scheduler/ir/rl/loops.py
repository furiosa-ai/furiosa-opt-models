"""RLIR loop-structure classification, scaling, and unsupported-command diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from pydantic import Field, Strict

from ..schema import InputModel

__all__ = [
    "LoopStructure", "NonNegInt", "RawLoopInfo", "SingleLoop", "StrictBoolField",
    "StrictIntField", "UnsupportedCommand", "UnsupportedLoop", "path_scale", "resolve_loops",
]  # fmt: skip

NonNegInt = Annotated[int, Strict(), Field(ge=0)]
StrictIntField = Annotated[int, Strict()]
StrictBoolField = Annotated[bool, Strict()]


@dataclass(frozen=True, slots=True)
class UnsupportedCommand:
    """Command whose physical work could not be verified, keeping `cycles` as diagnostics only."""

    origin: str
    context: str
    kind: str
    reason: str
    cycles: int


@dataclass(frozen=True, slots=True)
class SingleLoop:
    """Unambiguous rolled outer loop trip count (1 for unrolled programs)."""

    trips: int

    def __post_init__(self) -> None:
        if self.trips < 1:
            raise ValueError(f"trips must be >= 1: {self.trips!r}")


@dataclass(frozen=True, slots=True)
class UnsupportedLoop:
    """Ambiguous or dynamic top-level loop structure refusing uniform scaling."""

    reason: str


LoopStructure = SingleLoop | UnsupportedLoop


class RawLoopInfo(InputModel):
    """Structured loop descriptor emitted directly on `control/loop` commands."""

    limit: NonNegInt
    dynamic: StrictBoolField


def resolve_loops(
    loop_specs: dict[str, RawLoopInfo],
    branch_parents: set[str],
    missing: tuple[str, ...] = (),
) -> tuple[LoopStructure, str | None, dict[str, int]]:
    """Classifies top-level loops fail-closed from typed `RawLoopInfo` metadata."""
    if missing:
        return (UnsupportedLoop(f"missing typed loop_info at: {', '.join(missing)}"), None, {})
    bad = sorted(lp for lp, info in loop_specs.items() if not info.dynamic and info.limit < 1)
    if bad:
        return (UnsupportedLoop(f"non-positive static loop limit at: {', '.join(bad)}"), None, {})
    static = {
        lp: info.limit
        for lp, info in loop_specs.items()
        if not info.dynamic and lp not in branch_parents
    }
    top_static = sorted(lp for lp in static if lp.count("/") == 1)
    top_dyn = sorted(
        lp
        for lp, info in loop_specs.items()
        if lp.count("/") == 1 and (info.dynamic or lp in branch_parents)
    )
    if len(top_static) > 1:
        msg = f"multiple independent top-level static loops: {', '.join(top_static)}"
        return (UnsupportedLoop(msg), None, {})
    if len(top_static) == 1:
        return (SingleLoop(static[top_static[0]]), top_static[0], static)
    if top_dyn:
        msg = f"dynamic top-level loop(s) without static trip count: {', '.join(top_dyn)}"
        return (UnsupportedLoop(msg), None, {})
    return (SingleLoop(1), None, static)


def path_scale(
    cmd_path: str, outer_path: str | None, loop_trips: int, static_loops: dict[str, int]
) -> float:
    """Computes the per-outer-trip multiplier for `cmd_path` from static enclosing loops."""
    if (
        outer_path is not None
        and loop_trips > 1
        and cmd_path
        and not cmd_path.startswith(f"{outer_path}/")
    ):
        return 1.0 / loop_trips
    if "/" not in cmd_path:
        return 1.0
    parts = cmd_path.split("/")
    mult = 1
    for idx in range(2, len(parts)):
        pref = "/".join(parts[:idx])
        if pref != outer_path and pref in static_loops:
            mult *= static_loops[pref]
    return float(mult)
