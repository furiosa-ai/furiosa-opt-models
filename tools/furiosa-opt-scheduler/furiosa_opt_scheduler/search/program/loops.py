"""Loop-nest analysis, hoist eligibility, and tile scaling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from ...ir.schedule import Each, Index, IteratorKind, Run, Step, is_dma_method
from ...ir.schedule import layout as ly
from ...ir.schedule.names import collect_locals, unpack_names
from .assignment import is_load, is_store
from .tiling import (
    TileLimits,
    TileStep,
    branch_count_error,
    is_axis_invariant,
    max_extent,
    period_shape,
    prune_branches,
    prune_vrf_tiles,
    resolve_extent,
    scaled_dm,
    tile_candidates,
    tile_scale,
    trips_for,
)  # fmt: skip

__all__ = [
    "HoistKind", "RunSite", "TileLimits", "TileStep", "branch_count_error", "can_outer_shift",
    "carry_edges", "collect_sites", "is_axis_invariant", "is_load", "is_store", "max_extent",
    "period_shape", "prune_branches", "prune_vrf_tiles", "resolve_extent", "scaled_dm",
    "tile_candidates", "tile_scale", "trips_for",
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
    enclosing_ids: tuple[int, ...] = ()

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
    enclosing_ids: tuple[int, ...] = ()
    inner_locals: frozenset[str] = frozenset()


def collect_sites(
    steps: tuple[Step, ...], counts: tuple[tuple[str, str, int | None], ...] = (),
    layouts: Mapping[str, ly.Tensor] | None = None,
) -> tuple[list[RunSite], bool, tuple[Each, ...]]:  # fmt: skip
    """Collects `RunSite` records, loop presence, and tiled `Each` nodes in tree order."""
    sites, tiled, has_loop, next_lid = list[RunSite](), list[Each](), False, 0
    c_bounds = {k: max(1, b) for ax, nm, b in counts if b is not None for k in (ax, nm)}
    ly_map: Mapping[str, ly.Tensor] = layouts or {}

    def classify_hoist(step: Run, inner: Each | None, fr: WalkFrame) -> HoistKind:
        if fr.carry_pair is not None and step.bind in fr.carry_pair:
            return HoistKind.CARRY_IN if step.bind == fr.carry_pair[0] else HoistKind.CARRY_OUT
        if inner is None:
            return HoistKind.NONE
        blk = {inner.axis, *(e.axis for e in fr.enclosing if f"{e.axis}Sub" == inner.axis)}
        if (
            bool(blk & {ax for ax, _ in step.axes}) or is_store(step, ly_map)
            or any(o.name in fr.inner_locals for o in step.operands)
        ):  # fmt: skip
            return HoistKind.NONE
        enc = fr.enclosing
        deeper = {e.var for e in enc[enc.index(inner) + 1 :]} if inner in enc else set[str]()
        if inner.tile == 1 or step.operands:
            deeper.add(inner.var)
        hit = any(isinstance(c, Index) and c.var in deeper for c in step.position)
        return HoistKind.NONE if hit else HoistKind.INVARIANT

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

    def walk(body: tuple[Step, ...], fr: WalkFrame, bound: frozenset[str] = frozenset()) -> None:
        nonlocal has_loop, next_lid
        last_end, cur_b = fr.prev_end, set(bound)
        for step in body:
            match step:
                case Run():
                    inner = tiled[fr.tiled_id] if fr.tiled_id is not None else None
                    hk = classify_hoist(step, inner, fr)
                    sites.append(
                        RunSite(
                            step, fr.enclosing, fr.tiled_id, hk, fr.end_bind,
                            fr.outer_layers, last_end, fr.start_bind, fr.enclosing_ids,
                        )
                    )  # fmt: skip
                    ext_only = not any(o.name in cur_b for o in step.operands)
                    if fr.tiled_id is None and last_end is not None and not ext_only:
                        last_end = step.bind
                    cur_b.update(step.lhs_names())
                case Each():
                    has_loop, lid, next_lid = True, next_lid, next_lid + 1
                    nxt_ids, nxt_enc = (*fr.enclosing_ids, lid), (*fr.enclosing, step)
                    c_names = frozenset(unpack_names(step.carry))
                    if step.tile is not None and step.tile > 0:
                        tiled.append(step)
                        res_tok = step.result if (step.result and "(" not in step.result) else None
                        nxt_end = res_tok or edge_run_bind(step.body, last=True)
                        nxt_start = edge_run_bind(step.body, last=False) if last_end else None
                        enc = fr.enclosing
                        outer = enc[0] if len(enc) == 1 and enc[0].tile is None else None
                        nxt_pair = (
                            direct_carry_pair(step)
                            if last_end is None and outer is not None
                            and (step.init or step.carry) == outer.carry
                            and outer.result == step.bind else None
                        )  # fmt: skip
                        nxt_fr = WalkFrame(
                            nxt_enc, len(tiled) - 1, nxt_end, fr.outer_layers, nxt_pair, last_end,
                            nxt_start, nxt_ids, collect_locals(step.body) | c_names,
                        )  # fmt: skip
                        last_end = nxt_end
                    else:
                        nxt_layers = c_bounds.get(step.count, c_bounds.get(step.axis, 2))
                        nxt_pair = direct_carry_pair(step)
                        end_b = step.result or edge_run_bind(step.body, last=True)
                        nxt_fr = WalkFrame(
                            nxt_enc, fr.tiled_id, end_b if nxt_pair else fr.end_bind, nxt_layers,
                            nxt_pair or fr.carry_pair, fr.prev_end, fr.start_bind, nxt_ids,
                            fr.inner_locals | c_names,
                        )  # fmt: skip
                    walk(step.body, nxt_fr, frozenset(cur_b) | c_names)
                    if step.bind:
                        cur_b.update(unpack_names(step.bind))
                case _:
                    walk(step.then_body, fr, frozenset(cur_b))
                    walk(step.else_body, fr, frozenset(cur_b))

    walk(steps, WalkFrame())
    return sites, has_loop, tuple(tiled)


def carry_edges(sites: Sequence[RunSite], by_bind: Mapping[str, int]) -> list[tuple[int, int]]:
    """Collects loop-carried `(result_op, carry_reader_op)` pairs with recurrence distance 1."""
    aliases = {
        e.bind: e.result
        for st in sites for e in st.enclosing
        if e.bind and e.result and e.bind != e.result
    }  # fmt: skip
    loops_by_id: dict[int, Each] = {
        lid: e for st in sites for lid, e in zip(st.enclosing_ids, st.enclosing, strict=True)
    }
    edges: list[tuple[int, int]] = []
    for lid, each in loops_by_id.items():
        if not each.has_carry or not each.result:
            continue
        cur, seen_a = each.result, set[str]()
        while cur not in by_bind and cur in aliases and cur not in seen_a:
            seen_a.add(cur)
            cur = aliases[cur]
        if (src := by_bind.get(cur)) is None:
            continue
        toks = each.carry.replace("(", " ").replace(")", " ").replace(",", " ").split()
        carry_toks = frozenset(tok for tok in toks if tok and tok != "_")
        for dst, st in enumerate(sites):
            if (
                dst != src and lid in st.enclosing_ids
                and any(o.name in carry_toks for o in st.run.operands)
                and not (each.tile and (each.axis, IteratorKind.PARALLEL) in st.run.axes)
            ):  # fmt: skip
                edges.append((src, dst))
    return edges


def can_outer_shift(site: RunSite, one_trip: bool, hoisted: bool, inner_shift: bool) -> bool:
    """Returns `True` iff `site` is eligible for outer-loop `shift = 1` modulo pipelining."""
    run, enc = site.run, site.enclosing
    is_carry = site.hoist_kind in (HoistKind.CARRY_IN, HoistKind.CARRY_OUT)
    if inner_shift or not enc or (is_carry and hoisted):
        return False
    mid_u = (
        (hoisted or one_trip) and len(enc) == 3 and enc[0].tile is None and enc[1].tile is None
        and enc[2].tile is not None and site.outer_layers >= 2 and run.bind != enc[1].result
        and any(isinstance(c, Index) and c.var == enc[1].var for c in run.position)
    )  # fmt: skip
    direct_outer = (
        (not hoisted and len(enc) == 1 and enc[0].tile is None)
        or ((hoisted or one_trip) and len(enc) == 2 and enc[1].tile is not None) or mid_u
    )  # fmt: skip
    if not run.operands and direct_outer:
        return True
    outer = enc[0]
    multi = site.outer_layers >= 2 if outer.tile is None else not one_trip
    elided_mid = len(enc) == 2 and outer.tile is None and enc[1].tile is not None and one_trip
    atomic_sub = outer.tile is None and (
        (len(enc) == 2 and enc[1].tile is None)
        or (len(enc) == 3 and enc[1].tile is not None and one_trip)
    )
    end_res = len(enc) == 3 and outer.result == enc[1].bind and enc[2].bind == site.loop_end_bind
    is_res = outer.result is not None and (
        run.bind == outer.result or run.output == outer.result
        or (elided_mid and outer.result == enc[-1].bind and run.bind == site.loop_end_bind)
        or (atomic_sub and (enc[-1].bind == outer.result or end_res))
    )  # fmt: skip
    return multi and (len(enc) == 1 or elided_mid or atomic_sub) and not is_res
