"""Generic runtime-axis HBM spill and load rematerialization for `Fission` rewrites."""

from __future__ import annotations

from ....result import Err, Ok, Result
from ...mapping import Broadcast, Mapping, Padding, Pair, Stride, Symbol
from ..ir import (
    Carry,
    Dm,
    Empty,
    Fold,
    Hbm,
    Idx,
    Loop,
    Op,
    Opaque,
    OpId,
    Scaled,
    ScheduleIr,
    Stmt,
    TensorParam,
    Val,
    ValId,
    ValueType,
    Violation,
)
from ..method import TdmaMethod
from .common import IdPool, collect_defs, collect_ops, collect_uses, subst_vals

__all__ = [
    "apply_spill_fission",
    "infer_cap_axis",
    "remat_hbm_load",
    "resolve_tile_sym",
    "spill_hbm_type",
]


def spill_hbm_type(
    vt: ValueType, tile_sym: str, cap_sym: str, cap_size: int
) -> ValueType | None:
    """Builds a runtime-capacity `Hbm` (or `Scaled<Hbm, Hbm>`) spill buffer type for `vt`."""
    if isinstance(vt, Scaled):
        d_hbm = spill_hbm_type(vt.data, tile_sym, cap_sym, cap_size)
        s_hbm = spill_hbm_type(vt.scale, tile_sym, cap_sym, cap_size)
        if isinstance(d_hbm, Hbm) and isinstance(s_hbm, Hbm):
            return vt.model_copy(update={"data": d_hbm, "scale": s_hbm})
        return None
    if not isinstance(vt, Dm) or tile_sym not in vt.axes():
        return None

    def collect_atoms(node: Mapping, *, drop_bcast: bool = False) -> list[Mapping]:
        if isinstance(node, Pair):
            return [
                *collect_atoms(node.left, drop_bcast=drop_bcast),
                *collect_atoms(node.right, drop_bcast=drop_bcast),
            ]
        if tile_sym in node.axes():
            return []
        if isinstance(node, Padding) and isinstance(node.inner, Broadcast) and node.inner.size == 1:
            return []
        if isinstance(node, Broadcast) and (drop_bcast or node.size == 1):
            return []
        return [node]

    cap_sym_node = Symbol(symbol=cap_sym, size=cap_size)
    el = vt.element
    tile_sz = vt.axis_sizes().get(tile_sym, 0)
    if (
        isinstance(el, Pair)
        and tile_sym in el.left.axes()
        and tile_sym not in el.right.axes()
        and tile_sz > 0
        and cap_size % tile_sz == 0
        and vt.slice_size() % 256 == 0
    ):
        def live_atoms(node: Mapping) -> list[Mapping]:
            if isinstance(node, Pair):
                return [*live_atoms(node.left), *live_atoms(node.right)]
            if isinstance(node, Padding):
                return live_atoms(node.inner)
            if isinstance(node, Broadcast):
                return []
            return [node]

        inner_atoms = [*live_atoms(vt.cluster), *live_atoms(vt.slice)]
        tail: Mapping = el
        for item in reversed(inner_atoms):
            tail = Pair(left=item, right=tail)
        return Hbm(
            scalar=vt.scalar,
            chip=vt.chip,
            element=Pair(left=Stride(inner=cap_sym_node, stride=tile_sz), right=tail),
        )
    if not (
        collect_atoms(vt.cluster, drop_bcast=True)
        or collect_atoms(vt.slice, drop_bcast=True)
        or collect_atoms(vt.element, drop_bcast=True)
    ):
        return Hbm(
            scalar=vt.scalar,
            chip=vt.chip,
            element=Pair(left=cap_sym_node, right=Broadcast(size=1)),
        )
    atoms = [*collect_atoms(vt.cluster), *collect_atoms(vt.slice), *collect_atoms(vt.element)]
    inner = atoms[-1]
    for item in reversed(atoms[:-1]):
        inner = Pair(left=item, right=inner)
    return Hbm(scalar=vt.scalar, chip=vt.chip, element=Pair(left=cap_sym_node, right=inner))


def remat_hbm_load(ir: ScheduleIr, p1: tuple[Stmt, ...], st: Fold, vid: ValId) -> Op | None:
    """Returns `vid`'s pure HBM tile-load producer in `p1` when safe to rematerialize."""
    d1 = collect_defs(p1)
    for item in p1:
        if (
            isinstance(item, Op)
            and item.is_transfer
            and isinstance(item.method, TdmaMethod)
            and not item.aliases
            and item.outs == (vid,)
            and len(item.args) == 2
            and isinstance(item.args[0], Val)
            and isinstance(item.args[1], Idx)
            and isinstance(item.args[1].index, Loop)
            and item.args[1].index.var == st.var
            and item.args[1].index.off == 0
            and (src := item.args[0].val) not in d1
        ):
            svt = ir.values.get(src)
            if isinstance(svt, Hbm) or (
                isinstance(svt, Scaled)
                and isinstance(svt.data, Hbm)
                and isinstance(svt.scale, Hbm)
            ):
                return item
    return None


def infer_cap_axis(ir: ScheduleIr, st: Fold) -> tuple[str, int] | None:
    """Infers `(cap_sym, cap_size)` from existing tiled `Hbm` operands of `st`."""
    if st.tile is None or st.tile <= 0:
        return None
    fallback: tuple[str, int] | None = None
    for op in collect_ops(st.body):
        uses_var = any(
            isinstance(a, Idx)
            and isinstance(a.index, Loop)
            and a.index.var == st.var
            and a.index.off == 0
            for a in op.args
        )
        for a in op.args:
            if not isinstance(a, Val) or (vt := ir.values.get(a.val)) is None:
                continue
            ht = vt.data if isinstance(vt, Scaled) else vt
            if (
                isinstance(ht, Hbm)
                and isinstance(ht.element, Pair)
                and isinstance(ht.element.left, Symbol)
                and ht.element.left.size > 0
                and ht.element.left.size % st.tile == 0
            ):
                cand = (ht.element.left.symbol, ht.element.left.size)
                if uses_var:
                    return cand
                if fallback is None:
                    fallback = cand
    return fallback


def resolve_tile_sym(ir: ScheduleIr, st: Fold) -> str:
    """Resolves the tile axis symbol name bound by tiled `Fold` `st`."""
    if st.tile is None:
        return st.axis
    vids = (
        collect_defs(st.body)
        | collect_uses(st.body)
        | {v for c in st.carries for v in (c.init, c.param, c.result, c.out)}
    )
    sizes: dict[str, int] = {}
    for vid in vids:
        vt = ir.values[vid]
        if not isinstance(vt, Hbm | Opaque):
            for sym, sz in vt.axis_sizes().items():
                sizes[sym] = max(sizes.get(sym, 0), sz)
    if st.axis in sizes:
        return st.axis
    cands = sorted(sym for sym, sz in sizes.items() if sz == st.tile)
    if not cands:
        return st.axis
    low = st.axis.lower()
    return next((c for c in cands if low in c.lower()), cands[0])


def apply_spill_fission(
    ir: ScheduleIr, st: Fold, cut: int, pool: IdPool
) -> Result[tuple[Stmt, ...], Violation]:
    """Splits tiled `Fold` `st` at `cut` by rematerializing HBM loads and spilling `Dm` to HBM."""
    if st.tile is None:
        return Err(Violation("Fission", "cross-cut local dependency on untiled Fold"))
    has_shifted = any(
        isinstance(a, Idx)
        and isinstance(a.index, Loop)
        and a.index.var == st.var
        and a.index.off != 0
        for op in collect_ops(st.body)
        for a in op.args
    )
    if has_shifted:
        return Err(Violation("Fission", "shifted index blocks spill fission"))

    p1, p2 = st.body[:cut], st.body[cut:]
    d1, u1 = collect_defs(p1), collect_uses(p1)
    d2, u2 = collect_defs(p2), collect_uses(p2)
    c1, c2 = list[Carry](), list[Carry]()
    for c in st.carries:
        in1 = c.param in u1 or c.result in d1
        in2 = c.param in u2 or c.result in d2
        if in1 and in2:
            return Err(Violation("Fission", f"carry ValId {c.param} crosses cut"))
        (c1 if in1 else c2).append(c)

    cap = infer_cap_axis(ir, st)
    tile_sym = resolve_tile_sym(ir, st)
    empties, p1_suffix, p2_prefix = list[Stmt](), list[Stmt](), list[Stmt]()
    subs, elide_p2 = dict[ValId, ValId](), set[OpId]()
    p2_ops = collect_ops(p2)
    loop_idx = Idx(index=Loop(var=st.var))

    for vid in sorted(d1 & u2):
        if (src_op := remat_hbm_load(ir, p1, st, vid)) is not None:
            v_remat = pool.fresh_val(ir.values[vid])
            p2_prefix.append(
                src_op.model_copy(
                    update={
                        "id": pool.fresh_op(),
                        "outs": (v_remat,),
                        "origin": src_op.origin if src_op.origin is not None else src_op.id,
                    }
                )
            )
            subs[vid] = v_remat
            continue
        if cap is None:
            return Err(Violation("Fission", f"no runtime HBM capacity axis to spill ValId {vid}"))
        hbm_vt = spill_hbm_type(ir.values[vid], tile_sym, cap[0], cap[1])
        if hbm_vt is None:
            return Err(Violation("Fission", f"cannot spill ValId {vid} to HBM"))
        v_init, v_param = pool.fresh_val(hbm_vt), pool.fresh_val(hbm_vt)
        v_res, v_out = pool.fresh_val(hbm_vt), pool.fresh_val(hbm_vt)
        empties.append(Empty(out=v_init))
        c1.append(Carry(init=v_init, param=v_param, result=v_res, out=v_out))
        p1_suffix.append(
            Op(
                id=pool.fresh_op(),
                op="Transfer",
                params=(TensorParam(tensor=hbm_vt),),
                method=TdmaMethod(),
                args=(Val(val=v_param), loop_idx, Val(val=vid)),
                outs=(v_res,),
                aliases=((0, 0),),
            )
        )
        v_uses = [o for o in p2_ops if any(isinstance(a, Val) and a.val == vid for a in o.args)]
        fused = (
            v_uses[0]
            if len(v_uses) == 1
            and v_uses[0] in p2
            and v_uses[0].is_transfer
            and isinstance(v_uses[0].method, TdmaMethod)
            and not v_uses[0].aliases
            and len(v_uses[0].args) == 1
            and len(v_uses[0].outs) == 1
            and isinstance(ir.values[v_uses[0].outs[0]], Dm)
            else None
        )
        load_vt = ir.values[fused.outs[0]] if fused is not None else ir.values[vid]
        v_load = fused.outs[0] if fused is not None else pool.fresh_val(load_vt)
        if fused is not None:
            elide_p2.add(fused.id)
        else:
            subs[vid] = v_load
        p2_prefix.append(
            Op(
                id=pool.fresh_op(),
                op="Transfer",
                params=(TensorParam(tensor=load_vt),),
                method=TdmaMethod(),
                args=(Val(val=v_out), loop_idx),
                outs=(v_load,),
                aliases=(),
            )
        )

    p2_rem = tuple(s for s in p2 if not (isinstance(s, Op) and s.id in elide_p2))
    fold1 = st.model_copy(update={"carries": tuple(c1), "body": (*p1, *p1_suffix)})
    fold2 = st.model_copy(
        update={"carries": tuple(c2), "body": (*p2_prefix, *subst_vals(p2_rem, subs))}
    )
    return Ok((*empties, fold1, fold2))
