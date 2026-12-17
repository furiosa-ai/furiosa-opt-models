"""Iteration-split, elision, space-layout, and piecewise rewrite lowering helpers."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping as PyMapping

from ...machine import Machine
from ...result import Err, Ok, Result
from ..mapping import Broadcast, Mapping, Modulo, Pair, Stride, Symbol, UnaryMapping
from . import layout as ly
from . import rules as rl
from .format import strip_pipeline_suffix
from .lower import elide_steps, sub_packed, zip_tuple_map
from .terms import CountDecl, CountLe
from .tile import resolve_tile_axis
from .tree import Branch, Each, Run, ScheduleIr, Step

__all__ = [
    "case_split", "elide_each", "hbm_layout", "map_blocks",
    "slice_factor", "split_axis", "sub_tile",
]  # fmt: skip


def map_blocks(
    steps: tuple[Step, ...], on_seq: Callable[[tuple[Step, ...]], tuple[Step, ...] | None]
) -> tuple[Step, ...]:
    """Applies `on_seq` to the first matching block in `steps`."""
    if (hit := on_seq(steps)) is not None:
        return hit
    return tuple(
        s.model_copy(update={"body": map_blocks(s.body, on_seq)}) if isinstance(s, Each)
        else s.model_copy(update={
            "then_body": map_blocks(s.then_body, on_seq),
            "else_body": map_blocks(s.else_body, on_seq),
        }) if isinstance(s, Branch) else s for s in steps
    )  # fmt: skip


def mark_synth(steps: tuple[Step, ...], tensor: str) -> tuple[Step, ...]:
    """Marks `synthesized_dst=True` on every `Run` producing `tensor`."""
    return tuple(
        s.model_copy(update={"synthesized_dst": True})
        if isinstance(s, Run) and strip_pipeline_suffix(s.output) == tensor
        else s.model_copy(update={"body": mark_synth(s.body, tensor)}) if isinstance(s, Each)
        else s.model_copy(update={
            "then_body": mark_synth(s.then_body, tensor),
            "else_body": mark_synth(s.else_body, tensor),
        }) if isinstance(s, Branch) else s for s in steps
    )  # fmt: skip


def elide_each(
    ir: ScheduleIr, rule: rl.Elide, bounds: PyMapping[str, int] | None = None
) -> Result[ScheduleIr, rl.Violation]:
    """Elides a 1-trip `Each(axis)` with elementwise multi-tuple carry and exit substitution."""
    bmap = {k: c.bound for c in ir.counts if c.bound is not None for k in (c.name, c.axis)}
    layouts = {t.name: t for t in ir.tensors}
    err, done, seen, dropped = list[rl.Violation](), [False], [0], set[str]()

    def walk(seq: tuple[Step, ...]) -> tuple[tuple[Step, ...], dict[str, str]]:
        out, ren = list[Step](), dict[str, str]()
        for s in seq:
            if ren:
                s = elide_steps((s,), "", 0, ren)[0]
            if not done[0] and isinstance(s, Each) and s.axis == rule.axis:
                cur_idx, seen[0] = seen[0], seen[0] + 1
                if rule.index is None or cur_idx == rule.index:
                    b = (
                        bounds[s.axis] if bounds and s.axis in bounds
                        else bmap.get(s.count, bmap.get(s.axis))
                    )  # fmt: skip
                    t = s.tile
                    tr = (
                        ((b + t - 1) // t if t and t > 0 else b) + s.trip_offset
                        if b is not None else -1
                    )  # fmt: skip
                    if tr != 1:
                        err.append(rl.Violation("Elide", f"axis {rule.axis!r} trips={tr} != 1"))
                        out.append(s)
                        continue
                    eff_i = s.init if s.init is not None else s.carry
                    subs = zip_tuple_map(s.carry, eff_i) if s.has_carry else {}
                    t_spec = (t, resolve_tile_axis(s, layouts)) if t else None
                    out.extend(elide_steps(s.body, s.var, t or 0, subs, t_spec))
                    if exit_ren := zip_tuple_map(s.bind, s.result):
                        ren.update(exit_ren)
                        dropped.update(exit_ren)
                    done[0] = True
                    continue
            if isinstance(s, Each):
                nb, cren = walk(s.body)
                out.append(s.model_copy(update={
                    "body": nb, "result": sub_packed(s.result, cren) if cren else s.result,
                }))  # fmt: skip
            elif isinstance(s, Branch):
                tb, eb = walk(s.then_body)[0], walk(s.else_body)[0]
                out.append(s.model_copy(update={"then_body": tb, "else_body": eb}))
            else:
                out.append(s)
        return tuple(out), ren

    body, _ = walk(ir.body)
    if err or not done[0]:
        return Err(err[0] if err else rl.Violation("Elide", f"no Each {rule.axis!r}"))
    ts = tuple(t for t in ir.tensors if t.name not in dropped) if dropped else ir.tensors
    return Ok(ir.model_copy(update={"tensors": ts, "body": body}))


def split_axis(ir: ScheduleIr, rule: rl.SplitAxis) -> Result[ScheduleIr, rl.Violation]:
    """Splits an untiled axis into tiled `Each(axis, tile=factor, count=inner)`."""
    if rule.factor < 1 or not rule.inner:
        return Err(rl.Violation("SplitAxis", f"invalid split ({rule.factor}, {rule.inner!r})"))
    done = [False]

    def on_seq(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
        for i, s in enumerate(seq):
            if not done[0] and isinstance(s, Each) and s.axis == rule.axis and s.tile is None:
                done[0] = True
                upd = s.model_copy(update={"tile": rule.factor, "count": rule.inner})
                return (*seq[:i], upd, *seq[i + 1 :])
        return None

    if not (body := map_blocks(ir.body, on_seq)) or not done[0]:
        return Err(rl.Violation("SplitAxis", f"no untiled Each for axis {rule.axis!r}"))
    cnts = (
        ir.counts if any(c.name == rule.inner for c in ir.counts)
        else (*ir.counts, CountDecl(rule.axis, rule.inner, None))
    )  # fmt: skip
    return Ok(ir.model_copy(update={"counts": cnts, "body": body}))


def sub_tile(ir: ScheduleIr, rule: rl.SubTile) -> Result[ScheduleIr, rl.Violation]:
    """Sub-tiles a tiled `Each(axis, tile=T)` by `factor` (`T % factor == 0`, `factor < T`)."""
    if rule.factor < 1:
        return Err(rl.Violation("SubTile", f"non-positive factor {rule.factor}"))
    err, done = list[rl.Violation](), [False]

    def on_seq(seq: tuple[Step, ...]) -> tuple[Step, ...] | None:
        for i, s in enumerate(seq):
            if not done[0] and isinstance(s, Each) and s.axis == rule.axis and s.tile is not None:
                if rule.factor >= s.tile or s.tile % rule.factor != 0:
                    err.append(rl.Violation("SubTile", f"{rule.factor} does not divide {s.tile}"))
                    return seq
                inner = Each(
                    axis=f"{s.axis}Sub", tile=rule.factor, count=f"{s.count}_sub",
                    var=f"{s.var}_sub", carry=s.carry, init=s.carry, result=s.result, body=s.body,
                )  # fmt: skip
                done[0] = True
                return (*seq[:i], s.model_copy(update={"body": (inner,)}), *seq[i + 1 :])
        return None

    body = map_blocks(ir.body, on_seq)
    if err or not done[0]:
        return Err(err[0] if err else rl.Violation("SubTile", f"no tiled Each {rule.axis!r}"))
    return Ok(ir.model_copy(update={"body": body}))


def slice_factor(
    ir: ScheduleIr, rule: rl.SliceFactor, target: Machine | None,
    bounds: PyMapping[str, int] | None = None,
) -> Result[ScheduleIr, rl.Violation]:  # fmt: skip
    """Updates slice partitioning factor of one on-chip tensor, checking hardware limits."""
    if rule.factor < 1 or (rule.factor & (rule.factor - 1)) != 0:
        return Err(rl.Violation("SliceFactor", f"non-power-of-two factor {rule.factor}"))

    def find_ext(n: Mapping, ax: str) -> tuple[int, int]:
        if isinstance(n, Symbol) and n.symbol == ax:
            return (bounds.get(ax, n.size) if bounds and n.size == 0 else n.size), n.size
        if isinstance(n, Pair):
            return max((find_ext(n.left, ax), find_ext(n.right, ax)), key=lambda x: x[0])
        return find_ext(n.inner, ax) if isinstance(n, UnaryMapping) else (0, 0)

    def split_el(n: Mapping, ax: str, f: int) -> tuple[Mapping, bool]:
        if isinstance(n, Symbol) and n.symbol == ax:
            return Stride(inner=n, stride=f), True
        if isinstance(n, Pair):
            lt, hl = split_el(n.left, ax, f)
            if hl:
                return Pair(left=lt, right=n.right), True
            rt, hr = split_el(n.right, ax, f)
            return Pair(left=n.left, right=rt), hr
        if isinstance(n, Stride | Modulo) and (res := split_el(n.inner, ax, f))[1]:
            mk: Mapping = (
                Stride(inner=res[0], stride=n.stride)
                if isinstance(n, Stride)
                else Modulo(inner=res[0], modulo=n.modulo)
            )
            return mk, True
        return n, False

    found, changed, out = False, False, list[ly.Tensor]()
    cl_lim = target.chip.cluster.pes * target.chip.cluster.pe.slices if target else 0
    for t in ir.tensors:
        if t.name != rule.tensor:
            out.append(t)
            continue
        if not isinstance(t, ly.DmTensor | ly.TrfTensor | ly.VrfTensor):
            return Err(rl.Violation("SliceFactor", f"{rule.tensor!r} has no slice mapping"))
        found, nt = True, t.model_copy(update={"slice": Broadcast(size=rule.factor)})
        sc_ax = next(iter(sorted(t.element.axes())), None) if rule.factor > 1 else None
        ext, s_sz = find_ext(t.element, sc_ax) if sc_ax is not None else (0, 0)
        if sc_ax and ext > 0 and ext % rule.factor == 0:
            new_el, hit = split_el(t.element, sc_ax, rule.factor)
            if hit:
                scat = Modulo(inner=Symbol(symbol=sc_ax, size=s_sz), modulo=rule.factor)
                triv = isinstance(t.slice, Broadcast) and t.slice.size == 1
                sl_m: Mapping = scat if triv else Pair(left=scat, right=t.slice)
                nt = t.model_copy(update={"slice": sl_m, "element": new_el})
        if cl_lim and nt.slice.allocated(bounds) > cl_lim:
            return Err(rl.Violation("SliceFactor", f"{rule.tensor!r} exceeds cluster slices"))
        if (bad := rl.check_capacity(nt, "SliceFactor", target, bounds)) is not None:
            return Err(bad)
        changed, _ = changed or nt != t, out.append(nt)
    if not found:
        return Err(rl.Violation("SliceFactor", f"unknown tensor {rule.tensor!r}"))
    bd = mark_synth(ir.body, rule.tensor) if changed else ir.body
    return Ok(ir.model_copy(update={"tensors": tuple(out), "body": bd}))


def hbm_layout(ir: ScheduleIr, rule: rl.HbmLayout) -> Result[ScheduleIr, rl.Violation]:
    """Updates HBM stride layout of one `HbmTensor`."""
    if rule.stride < 1:
        return Err(rl.Violation("HbmLayout", f"non-positive stride {rule.stride}"))
    found, out = False, list[ly.Tensor]()
    for t in ir.tensors:
        if t.name != rule.tensor:
            out.append(t)
        elif not isinstance(t, ly.HbmTensor):
            return Err(rl.Violation("HbmLayout", f"{rule.tensor!r} is not an HbmTensor"))
        else:
            found, el = True, Stride(inner=t.element, stride=rule.stride)
            out.append(t.model_copy(update={"element": el}))
    if not found:
        return Err(rl.Violation("HbmLayout", f"unknown tensor {rule.tensor!r}"))
    upd = {"tensors": tuple(out), "body": mark_synth(ir.body, rule.tensor)}
    return Ok(ir.model_copy(update=upd))


def case_split(ir: ScheduleIr, rule: rl.CaseSplit) -> Result[ScheduleIr, rl.Violation]:
    """Splits `ir.body` into a hardware-justified `Branch(axis <= threshold)` piecewise schedule."""
    if rule.threshold < 0 or not any(c.axis == rule.axis for c in ir.counts):
        msg = f"negative threshold {rule.threshold}" if rule.threshold < 0 else f"bad {rule.axis!r}"
        return Err(rl.Violation("CaseSplit", msg))
    gd = CountLe(axis=rule.axis, threshold=rule.threshold)
    br = Branch(
        axis=rule.axis, threshold=rule.threshold, reason=rule.reason,
        then_body=ir.body, else_body=ir.body, guard=gd,
    )  # fmt: skip
    return Ok(ir.model_copy(update={"body": (br,)}))
