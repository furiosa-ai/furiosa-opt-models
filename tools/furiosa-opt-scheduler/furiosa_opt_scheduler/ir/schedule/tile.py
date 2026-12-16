"""Single source of truth for resolving an `Each` loop's tiled tensor-mapping axis symbol."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from typing import TYPE_CHECKING

from .. import mapping as mp
from .terms import Index

if TYPE_CHECKING:
    from ...machine.chip import Chip
    from .layout import Tensor
    from .tree import Each, Run, Step

__all__ = [
    "format_op_str",
    "resolve_tile_axis",
    "rewrite_tile",
    "rewrite_tile_steps",
    "run_lhs_args",
    "tile_axis_keys",
    "tile_tensor_error",
]


def rewrite_tile_steps(
    steps: tuple[Step, ...],
    ax: str,
    fac: int,
    layouts: PyMapping[str, Tensor],
    index: int | None = None,
) -> tuple[tuple[Step, ...], tuple[int, str, frozenset[str] | None] | None]:
    """Rewrites `Each(axis=ax)` tile width and inner `Run` type args to `fac`."""
    from .tree import Branch, Run
    from .tree import Each as EachNode

    found, seen, touched = list[tuple[int, str]](), [0], set[str]()

    def walk(seq: tuple[Step, ...], base: int | None, t_ax: str | None) -> tuple[Step, ...]:
        def one(s: Step) -> Step:
            if isinstance(s, EachNode) and s.axis == ax and s.tile is not None:
                cur_idx = seen[0]
                seen[0] += 1
                if index is None or cur_idx == index:
                    sym = resolve_tile_axis(s, layouts)
                    found.append((s.tile, sym))
                    return s.model_copy(update={"tile": fac, "body": walk(s.body, s.tile, sym)})
                return s.model_copy(update={"body": walk(s.body, base, t_ax)})
            if isinstance(s, EachNode):
                return s.model_copy(update={"body": walk(s.body, base, t_ax)})
            if isinstance(s, Run) and base is not None:
                for nm in (*s.all_outputs(), s.bind, *(o.name for o in s.operands)):
                    touched.update((nm, f"{nm}_scales", f"{nm}_scale"))
                op = rewrite_tile(s.op, fac, base, t_ax)
                ta = tuple(rewrite_tile(a, fac, base, t_ax) for a in s.type_args)
                return s.model_copy(update={"op": op, "type_args": ta})
            if isinstance(s, Branch):
                return s.model_copy(
                    update={
                        "then_body": walk(s.then_body, base, t_ax),
                        "else_body": walk(s.else_body, base, t_ax),
                    }
                )
            return s

        return tuple(one(s) for s in seq)

    body = walk(steps, None, None)
    if not found:
        return body, None
    scope = frozenset(touched) if index is not None else None
    return body, (found[0][0], found[0][1], scope)


def run_lhs_args(run: Run) -> tuple[tuple[str, ...], str]:
    """Computes `(lhs_names, formatted_args)` for `run`."""
    if run.call in ("write_at", "write2_at") and run.operands:
        lhs: tuple[str, ...] = ()
    elif len(run.outputs) <= 1:
        lhs = (nm,) if (nm := run.outputs[0] if run.outputs else run.bind) else ()
    else:
        o0, o1 = run.outputs[0], run.outputs[1]
        is_sc = len(run.outputs) == 2 and any(
            o0.endswith(x) and o1 == f"{o0.removesuffix(x)}_scales{x}"
            for x in ("", "_init", "_next", "_last")
        )
        lhs = (o0,) if is_sc else run.outputs
    mv = frozenset(run.move_operands)
    ops = tuple(o.name if o.name in mv else f"&{o.name}" for o in run.operands)
    ps = (*ops, f'Leaf::<"{run.leaf}">') if run.leaf is not None else ops
    args = "()" if not ps else ps[0] if len(ps) == 1 else f"({', '.join(ps)})"
    return lhs, args


def format_op_str(
    op: str, type_args: tuple[str, ...], tile: int | None,
    base_tile: int | None = None, tile_axis: str | None = None,
) -> tuple[str, str]:  # fmt: skip
    """Formats `(op_type, ctor_expr)` with optional tile substitution."""
    cur = rewrite_tile(op, tile, base_tile, tile_axis) if tile else op
    if "<" in cur:
        head, tail = cur.split("<", 1)
        return cur, f"{head}::<{tail}::new()"
    args = [rewrite_tile(a, tile, base_tile, tile_axis) if tile else a for a in type_args]
    op_s = f"{cur}<{', '.join(args)}>" if args else cur
    ctor_s = f"{cur}::<{', '.join(args)}>::new()" if args else f"{cur}::new()"
    return op_s, ctor_s


def rewrite_tile(
    text: str, tile: int, base_tile: int | None = None, tile_axis: str | None = None
) -> str:
    """Rewrites `{tile}` and suffixed `tile_axis` tokens from `base_tile` to `tile`."""
    out, suf = text.replace("{tile}", str(tile)), str(base_tile) if base_tile else ""
    if (
        not base_tile
        or base_tile == tile
        or not tile_axis
        or not tile_axis.endswith(suf)
        or len(tile_axis) <= len(suf)
    ):
        return out
    repl, parts, pos = f"{tile_axis[: -len(suf)]}{tile}", list[str](), 0
    while (hit := out.find(tile_axis, pos)) >= 0:
        end = hit + len(tile_axis)
        ok_l = hit == 0 or not (out[hit - 1].isalnum() or out[hit - 1] == "_")
        ok_r = end == len(out) or not (out[end].isalnum() or out[end] == "_")
        parts.append(out[pos:hit] + repl if ok_l and ok_r else out[pos:end])
        pos = end
    return "".join((*parts, out[pos:]))


def resolve_tile_axis(each: Each, layouts: PyMapping[str, Tensor] | None) -> str:
    """Resolves the tensor-mapping axis symbol tiled by `each` without name-prefix heuristics."""
    from .tree import Each as EachNode
    from .tree import Run

    if each.tile_axis:
        return each.tile_axis
    if each.tile is None or each.tile <= 0 or not layouts:
        return each.axis

    def collect_runs(steps: tuple[Step, ...]) -> list[Run]:
        out: list[Run] = []
        for s in steps:
            if isinstance(s, Run):
                out.append(s)
            elif isinstance(s, EachNode):
                out.extend(collect_runs(s.body))
            else:
                out.extend(collect_runs((*s.then_body, *s.else_body)))
        return out

    runs = collect_runs(each.body)
    inv_syms: set[str] = set()
    dep_syms: dict[str, int] = {}
    for r in runs:
        t = layouts.get(r.output) or layouts.get(r.bind)
        if t is None:
            continue
        is_dep = each.axis in {ax for ax, _ in r.axes} or (
            bool(r.operands) and any(isinstance(p, Index) and p.var == each.var for p in r.position)
        )
        if not is_dep and not r.operands and each.axis not in t.axes():
            inv_syms.update(t.axes())
        elif is_dep:
            chip_axes = t.chip.axes()
            for sym, sz in t.axis_sizes().items():
                if sym not in chip_axes:
                    dep_syms[sym] = max(dep_syms.get(sym, 0), sz)
    if each.axis in dep_syms:
        return each.axis
    cand = sorted(sym for sym, sz in dep_syms.items() if sz == each.tile and sym not in inv_syms)
    if not cand:
        rem = [sym for sym in dep_syms if sym not in inv_syms]
        return rem[0] if len(rem) == 1 else each.axis
    if len(cand) == 1:
        return cand[0]
    low = each.axis.lower()
    return next((c for c in cand if low in c.lower()), cand[0])


def tile_axis_keys(each: Each, layouts: PyMapping[str, Tensor] | None = None) -> frozenset[str]:
    """Returns lowercase axis keys (logical axis, count name, resolved tile axis) for `each`."""
    sym = resolve_tile_axis(each, layouts)
    return frozenset({each.axis.lower(), each.count.lower(), sym.lower()})


def tile_tensor_error(
    tensor: Tensor,
    tile_ax: str,
    chip: Chip,
    bounds: PyMapping[str, int] | None = None,
    *,
    trf_half: bool = False,
) -> str | None:
    """Checks mapping divisibility, padding bounds, 64B flit alignment, and SRAM limits."""
    from .layout import DmTensor, TrfTensor, VrfTensor

    def valid_map(node: mp.Mapping) -> bool:
        match node:
            case mp.Pair(left=l, right=r):
                return valid_map(l) and valid_map(r)
            case mp.Stride(inner=inn, stride=k) if tile_ax in inn.axes():
                sz = inn.allocated(bounds)
                return valid_map(inn) and sz >= k and sz % k == 0
            case mp.Modulo(inner=inn, modulo=k) if tile_ax in inn.axes():
                sz = inn.allocated(bounds)
                return valid_map(inn) and sz >= k and sz % k == 0
            case mp.Padding(inner=inn, padding=p) if tile_ax in inn.axes():
                return valid_map(inn) and inn.allocated(bounds) <= p
            case mp.UnaryMapping(inner=inn):
                return valid_map(inn)
            case _:
                return True

    if any(not valid_map(m) for _, m in tensor.fields()):
        return f"{tensor.name} violates Stride/Modulo/Padding on {tile_ax}"
    sram, flit = chip.cluster.pe.sram, chip.cluster.pe.instruction_size
    cl_slices = chip.cluster.pes * chip.cluster.pe.slices
    if isinstance(tensor, DmTensor | TrfTensor | VrfTensor):
        if tensor.cluster.allocated(bounds) > chip.clusters:
            return f"{tensor.name} clusters > {chip.clusters}"
        if tensor.slice.allocated(bounds) > cl_slices:
            return f"{tensor.name} slices > {cl_slices}"
    if isinstance(tensor, TrfTensor):
        cap = sram.trf // 2 if trf_half else sram.trf
        if tensor.slice_size(bounds) > cap:
            return f"{tensor.name} TRF {tensor.slice_size(bounds)} > {cap}"
        if tensor.scalar.byte_size(tensor.element.allocated(bounds)) % flit != 0:
            return f"{tensor.name} TRF element not {flit}B flit-aligned"
    elif isinstance(tensor, VrfTensor):
        sz = tensor.slice_size(bounds)
        if sz <= 0 or sz > sram.vrf_usable or sz % flit != 0:
            return f"{tensor.name} VRF {sz} invalid"
    elif isinstance(tensor, DmTensor):
        sz = tensor.slice_size(bounds)
        if sz > sram.dm or tensor.per_chip_size(bounds) > chip.dm:
            return f"{tensor.name} DM exceeds chip capacity"
        if tensor.name.endswith(("_scale", "_scales")) and (sz <= 0 or sz % flit != 0):
            return f"{tensor.name} scale {sz} not {flit}B flit-aligned"
    return None
