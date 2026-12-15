"""Loop-nest analysis, hoist eligibility, and tile scaling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from ...ir.schedule import Each, Index, IteratorKind, OpRole, Run, Step, is_dma_method
from ...ir.schedule import layout as ly
from .tiling import (
    TileStep,
    max_extent,
    period_shape,
    prune_branches,
    resolve_extent,
    scaled_dm,
    tile_candidates,
    tile_scale,
    trips_for,
)

__all__ = [
    "HoistKind", "RunSite", "TileStep", "can_outer_shift", "carry_edges", "collect_sites",
    "is_load", "is_store", "max_extent", "period_shape", "prune_branches", "resolve_extent",
    "scaled_dm", "tile_candidates", "tile_scale", "trips_for",
]  # fmt: skip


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
        return is_dma_method(self.run.method)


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

    def classify_hoist(
        step: Run, inner: Each | None, enc: tuple[Each, ...], pair: tuple[str, str] | None
    ) -> HoistKind:
        if pair is not None and step.bind == pair[0]:
            return HoistKind.CARRY_IN
        if pair is not None and step.bind == pair[1]:
            return HoistKind.CARRY_OUT
        if inner is None or step.operands or inner.axis in {ax for ax, _ in step.axes}:
            return HoistKind.NONE
        inner_pos = enc.index(inner) if inner in enc else len(enc)
        deeper_vars = {e.var for e in enc[inner_pos + 1 :]}
        if inner.tile == 1:
            deeper_vars.add(inner.var)
        if any(isinstance(c, Index) and c.var in deeper_vars for c in step.position):
            return HoistKind.NONE
        return HoistKind.INVARIANT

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
                    hk = classify_hoist(step, inner, fr.enclosing, fr.carry_pair)
                    sites.append(
                        RunSite(
                            step, fr.enclosing, fr.tiled_id, hk, fr.end_bind,
                            fr.outer_layers, last_end, fr.start_bind,
                        )
                    )  # fmt: skip
                    if fr.tiled_id is None and last_end is not None:
                        last_end = step.bind
                case Each():
                    has_loop = True
                    if step.tile is not None and step.tile > 0:
                        tiled.append(step)
                        nxt_end = step.result or edge_run_bind(step.body, last=True)
                        nxt_start = edge_run_bind(step.body, last=False) if last_end else None
                        enc = fr.enclosing
                        outer = enc[0] if len(enc) == 1 and enc[0].tile is None else None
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
                    walk(step.else_body, fr)

    walk(steps, WalkFrame())
    return sites, has_loop, tuple(tiled)


def is_load(run: Run, layouts: Mapping[str, ly.Tensor]) -> bool:
    """Returns `True` if `run` is an `Hbm -> Dm` activation transfer."""
    return run.role == OpRole.LOAD or (
        run.role == OpRole.COMPUTE and is_dma_method(run.method)
        and len(run.operands) == 1 and isinstance(layouts.get(run.operands[0].name), ly.HbmTensor)
        and isinstance(layouts.get(run.output), ly.DmTensor)
    )  # fmt: skip


def is_store(run: Run, layouts: Mapping[str, ly.Tensor]) -> bool:
    """Returns `True` if `run` is a `Dm -> Hbm` activation transfer."""
    return run.role == OpRole.STORE or (
        run.role == OpRole.COMPUTE and is_dma_method(run.method)
        and bool(run.operands) and isinstance(layouts.get(run.operands[0].name), ly.DmTensor)
        and isinstance(layouts.get(run.output), ly.HbmTensor)
    )  # fmt: skip


def carry_edges(sites: Sequence[RunSite], by_bind: Mapping[str, int]) -> list[tuple[int, int]]:
    """Collects loop-carried `(result_op, carry_reader_op)` pairs with recurrence distance 1."""
    aliases = {
        e.bind: e.result
        for st in sites
        for e in st.enclosing
        if e.bind and e.result and e.bind != e.result
    }
    loops_by_id: dict[int, Each] = {id(e): e for st in sites for e in st.enclosing}
    edges: list[tuple[int, int]] = []
    for each in loops_by_id.values():
        if not each.has_carry or not each.result:
            continue
        cur, seen_a = each.result, set[str]()
        while cur not in by_bind and cur in aliases and cur not in seen_a:
            seen_a.add(cur)
            cur = aliases[cur]
        src = by_bind.get(cur)
        if src is None:
            continue
        carry_toks = frozenset(
            tok
            for tok in each.carry.replace("(", " ").replace(")", " ").replace(",", " ").split()
            if tok and tok != "_"
        )
        for dst, st in enumerate(sites):
            if dst == src or each not in st.enclosing:
                continue
            if not any(o.name in carry_toks for o in st.run.operands):
                continue
            if each.tile is not None and (each.axis, IteratorKind.PARALLEL) in st.run.axes:
                continue
            edges.append((src, dst))
    return edges


def can_outer_shift(site: RunSite, one_trip: bool, hoisted: bool, inner_shift: bool) -> bool:
    """Returns `True` iff `site` is eligible for outer-loop `shift = 1` modulo pipelining."""
    run, enc = site.run, site.enclosing
    is_carry = site.hoist_kind in (HoistKind.CARRY_IN, HoistKind.CARRY_OUT)
    if inner_shift or not enc or (is_carry and hoisted):
        return False
    direct_outer = (not hoisted and len(enc) == 1 and enc[0].tile is None) or (
        (hoisted or one_trip) and len(enc) == 2 and enc[1].tile is not None
    )
    if not run.operands and direct_outer:
        return True
    outer = enc[0]
    multi = site.outer_layers >= 2 if outer.tile is None else not one_trip
    elided_mid = len(enc) == 2 and outer.tile is None and enc[1].tile is not None and one_trip
    atomic_sub = (len(enc) == 2 and outer.tile is None and enc[1].tile is None) or (
        len(enc) == 3 and outer.tile is None and enc[1].tile is not None and one_trip
    )
    end_res = len(enc) == 3 and outer.result == enc[1].bind and enc[2].bind == site.loop_end_bind
    is_res = outer.result is not None and (
        run.bind == outer.result
        or run.output == outer.result
        or (elided_mid and outer.result == enc[-1].bind and run.bind == site.loop_end_bind)
        or (atomic_sub and (enc[-1].bind == outer.result or end_res))
    )
    return multi and (len(enc) == 1 or elided_mid or atomic_sub) and not is_res
