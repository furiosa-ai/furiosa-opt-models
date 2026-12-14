"""Loop-nest analysis, hoist eligibility, and tile scaling."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from ...ir.schedule import Each, OpRole, Run, Step
from ...ir.schedule import layout as ly
from .model import Envelope

__all__ = [
    "HoistKind",
    "RunSite",
    "collect_sites",
    "is_load",
    "is_store",
    "max_extent",
    "scaled_dm",
    "tile_candidates",
    "tile_scale",
    "trips_for",
]


class HoistKind(StrEnum):
    """Hoist eligibility of one `Run` relative to its enclosing loop nest."""

    NONE, INVARIANT, CARRY_IN, CARRY_OUT = "none", "invariant", "carry_in", "carry_out"


@dataclass(frozen=True, slots=True)
class RunSite:
    """One `Run` annotated with its enclosing `Each` nest and hoist eligibility."""

    run: Run
    enclosing: tuple[Each, ...]
    tiled_id: int | None
    hoist_kind: HoistKind
    loop_end_bind: str | None
    outer_layers: int = 1
    prev_end_bind: str | None = None
    loop_start_bind: str | None = None

    @property
    def is_dma(self) -> bool:
        return self.run.dma is not None and self.run.tu is None


@dataclass(frozen=True, slots=True)
class WalkFrame:
    """Loop-nest traversal context threaded downward through `collect_sites`."""

    enclosing: tuple[Each, ...] = ()
    tiled_id: int | None = None
    end_bind: str | None = None
    outer_layers: int = 1
    carry_pair: tuple[str, str] | None = None
    prev_end: str | None = None
    start_bind: str | None = None


def collect_sites(
    steps: tuple[Step, ...],
    counts: tuple[tuple[str, str, int | None], ...] = (),
    layouts: Mapping[str, ly.Tensor] | None = None,
) -> tuple[list[RunSite], bool, tuple[Each, ...]]:
    """Collects `RunSite` records, loop presence, and tiled `Each` nodes in tree order."""
    sites, tiled, has_loop = list[RunSite](), list[Each](), False
    c_bounds = {k: max(1, b) for ax, nm, b in counts if b is not None for k in (ax, nm)}
    ly_map: Mapping[str, ly.Tensor] = layouts or {}

    def classify_hoist(step: Run, inner: Each | None, pair: tuple[str, str] | None) -> HoistKind:
        if pair is not None and step.bind == pair[0]:
            return HoistKind.CARRY_IN
        if pair is not None and step.bind == pair[1]:
            return HoistKind.CARRY_OUT
        if (
            inner is not None
            and not step.operands
            and inner.axis not in {ax for ax, _ in step.axes}
        ):
            return HoistKind.INVARIANT
        return HoistKind.NONE

    def direct_carry_pair(each: Each) -> tuple[str, str] | None:
        cin, cout = None, None
        for step in each.body:
            if not isinstance(step, Run):
                continue
            ops = step.operands
            if is_load(step, ly_map) and len(ops) == 1 and ops[0].name == each.carry:
                cin = cin or step.bind
            elif (
                is_store(step, ly_map) and step.bind == each.result
                and len(ops) == 2 and ops[1].name == each.carry
            ):  # fmt: skip
                cout = cout or step.bind
        return (cin, cout) if cin is not None and cout is not None else None

    def edge_run_bind(body: tuple[Step, ...], *, last: bool) -> str | None:
        for step in reversed(body) if last else body:
            if isinstance(step, Run):
                return step.bind
            if isinstance(step, Each):
                return (step.result if last else None) or edge_run_bind(step.body, last=last)
        return None

    def walk(body: tuple[Step, ...], fr: WalkFrame) -> None:
        nonlocal has_loop
        last_end = fr.prev_end
        for step in body:
            match step:
                case Run():
                    inner = tiled[fr.tiled_id] if fr.tiled_id is not None else None
                    hk = classify_hoist(step, inner, fr.carry_pair)
                    sites.append(
                        RunSite(
                            step, fr.enclosing, fr.tiled_id, hk, fr.end_bind,
                            fr.outer_layers, fr.prev_end, fr.start_bind,
                        )
                    )  # fmt: skip
                case Each():
                    has_loop = True
                    if step.tile is not None and step.tile > 0:
                        tiled.append(step)
                        nxt_end = step.result or edge_run_bind(step.body, last=True)
                        nxt_start = edge_run_bind(step.body, last=False) if last_end else None
                        enc = fr.enclosing
                        outer = enc[-1] if enc and enc[-1].tile is None else None
                        nxt_pair = (
                            direct_carry_pair(step)
                            if outer is not None
                            and (step.init or step.carry) == outer.carry
                            and outer.result == step.bind
                            else None
                        )
                        nxt_fr = WalkFrame(
                            (*fr.enclosing, step), len(tiled) - 1, nxt_end,
                            fr.outer_layers, nxt_pair, last_end, nxt_start,
                        )  # fmt: skip
                        last_end = nxt_end
                    else:
                        nxt_layers = c_bounds.get(step.count, c_bounds.get(step.axis, 2))
                        nxt_pair = direct_carry_pair(step)
                        end_b = step.result or edge_run_bind(step.body, last=True)
                        nxt_fr = WalkFrame(
                            (*fr.enclosing, step), fr.tiled_id, end_b if nxt_pair else fr.end_bind,
                            nxt_layers, nxt_pair or fr.carry_pair, fr.prev_end, fr.start_bind,
                        )  # fmt: skip
                    walk(step.body, nxt_fr)
                case _:
                    walk(step.then_body, fr)

    walk(steps, WalkFrame())
    return sites, has_loop, tuple(tiled)


def is_load(run: Run, layouts: Mapping[str, ly.Tensor]) -> bool:
    """Returns `True` if `run` is an `Hbm -> Dm` activation transfer."""
    return run.role == OpRole.LOAD or (
        run.role == OpRole.COMPUTE and run.dma is not None and run.tu is None
        and len(run.operands) == 1 and isinstance(layouts.get(run.operands[0].name), ly.HbmTensor)
        and isinstance(layouts.get(run.output), ly.DmTensor)
    )  # fmt: skip


def is_store(run: Run, layouts: Mapping[str, ly.Tensor]) -> bool:
    """Returns `True` if `run` is a `Dm -> Hbm` activation transfer."""
    return run.role == OpRole.STORE or (
        run.role == OpRole.COMPUTE and run.dma is not None and run.tu is None
        and bool(run.operands) and isinstance(layouts.get(run.operands[0].name), ly.DmTensor)
        and isinstance(layouts.get(run.output), ly.HbmTensor)
    )  # fmt: skip


def resolve_extent(each: Each, ext: Mapping[str, int], tiled_count: int) -> int:
    """Resolves runtime extent for `each` from shape extents, matching count or axis name."""
    if each.count in ext or each.axis in ext:
        return ext.get(each.count, ext.get(each.axis, 1))
    if each.tile is not None and tiled_count > 0 and len(ext) == 1:
        return next(iter(ext.values()))
    return each.tile if each.tile and each.tile > 0 else 1


def max_extent(
    each: Each,
    envelope: Envelope,
    tiled_count: int,
    bounds: Mapping[str, int] | None = None,
) -> int:
    """Returns the largest runtime extent for `each` across `envelope` or declared counts."""
    if envelope.axes:
        hi = {entry.axis: max(1, entry.span.stop - 1) for entry in envelope.axes}
        if (
            each.count in hi
            or each.axis in hi
            or (each.tile is not None and tiled_count > 0 and len(hi) == 1)
        ):
            return max(1, resolve_extent(each, hi, tiled_count))
    if bounds and (each.count in bounds or each.axis in bounds):
        return max(1, bounds.get(each.count, bounds.get(each.axis, 1)))
    return each.tile if each.tile and each.tile > 0 else 1


def tile_candidates(each: Each, envelope: Envelope, tiled_count: int) -> tuple[int, ...]:
    """Derives legal tile widths, keeping `(each.tile,)` unless body ops parameterize `{tile}`."""
    if each.tile is None or each.tile <= 0:
        return (1,)

    def runs_in(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r
            for s in steps
            for r in (
                (s,) if isinstance(s, Run)
                else runs_in(s.body) if isinstance(s, Each)
                else (*runs_in(s.then_body), *runs_in(s.else_body))
            )
        ]  # fmt: skip

    dep = [r for r in runs_in(each.body) if r.operands or each.axis in {ax for ax, _ in r.axes}]
    if not dep or not all("<" not in r.op and any("{tile}" in a for a in r.type_args) for r in dep):
        return (each.tile,)
    hi = max_extent(each, envelope, tiled_count)
    cands = tuple(each.tile * k for k in (1, 2, 4) if k == 1 or each.tile * (k // 2) < hi)
    return cands or (each.tile,)


def trips_for(each: Each, ext: Mapping[str, int], tile: int, tiled_count: int) -> int:
    """Computes ceil-divided trip count for `each` at `ext` with tile width `tile`."""
    width = max(1, tile)
    return max(1, (resolve_extent(each, ext, tiled_count) + width - 1) // width)


def tile_scale(base_tile: int, tile: int, hoistable: bool) -> int:
    """Returns integer DM/work widening ratio `tile // base_tile` for non-hoistable tiles."""
    return 1 if (hoistable or base_tile <= 0 or tile <= base_tile) else tile // base_tile


def scaled_dm(layout: ly.Tensor | None, ext: Mapping[str, int], scale: int, fallback: int) -> int:
    """Computes DM footprint of a tensor scaled by integer tile widening ratio `scale`."""
    return (layout.total_size(ext) if layout is not None else fallback) * scale
