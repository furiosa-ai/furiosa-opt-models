"""Independent selected-only `Program` reconstruction and bidirectional binding for `certify`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ..cost.events import Shape, fold_trips
from ..cost.transfer_synth import synth_op_items, synth_transfer_items
from ..ir import mapping as mp
from ..ir import work
from ..ir.schedule import ir as sc
from ..ir.schedule import rewrite as rw
from ..ir.schedule.algebra import iter_folds
from ..ir.schedule.method import (
    ClusterSwapMethod,
    DirectMethod,
    ExecMethod,
    HbmMulticastMethod,
    PdmaMethod,
    SwitchMethod,
    TdmaMethod,
)
from ..ir.schedule.rewrite.clone import check_capacity
from ..ir.schedule.rewrite.common import collect_ops
from ..ir.visa.ir import VisaIr
from ..machine import Compiler, Duration, Machine
from ..result import Err, Ok, Result
from .certificate import Violations, envelope_bounds
from .program.constraints import CapContext, build_capacities, resolve_consumers
from .program.law import ObjectiveMetric, ShiftScope, resource_limits
from .program.model import (
    BlockPath,
    EdgeDomain,
    EdgeId,
    EdgeKey,
    MethodVars,
    Objective,
    OpKey,
    Parameters,
    Program,
    SegmentSpec,
    SequenceVars,
    ShapeCost,
    TensorVars,
    Variables,
)
from .program.precedence import build_couplings, build_precedences
from .program.price import TilePriceCtx, physical_floor, price_edge, price_op
from .program.records import TransferKind, TransferPlan
from .program.solution import Solution
from .space.operand import (
    LayoutChoice,
    is_hbm_vt,
    is_rf_vt,
    normalize_layout_mode,
    op_loop_bounds,
    resolve_indexed_vt,
    scale_work,
    slice_pe,
)
from .space.proof import Envelope
from .space.route_match import packet_elems, switch_route, trf_switch_config
from .space.sequence import collect_folds, hoistable_ops, outer_hoist_shifts, shift_caps

__all__ = [
    "CertifyCtx",
    "Reconstructed",
    "check_replay_binding",
    "reconstruct_selected_program",
    "verify_transfer_geometry",
]


@dataclass(frozen=True, slots=True)
class CertifyCtx:
    """Trusted certification context passed from `certify` into selected reconstruction."""

    envelope: Envelope
    machine: Machine
    compiler: Compiler
    targets: tuple[Duration, ...]
    derivation: tuple[rw.Rewrite, ...]
    metric: ObjectiveMetric = ObjectiveMetric.STEADY_STATE_PERIOD
    layers: int = 1
    scale: int = 1000


@dataclass(frozen=True, slots=True)
class Reconstructed:
    """Selected-only `Program`, physical `EdgeId -> OpId` bijection, and elided fold set."""

    program: Program
    ins_map: PyMapping[int, sc.OpId]
    elided_folds: frozenset[int]


def verify_replayed_route(
    op: sc.Op,
    sched: sc.ScheduleIr,
    machine: Machine,
    bounds: PyMapping[str, int] | None = None,
) -> sc.Violation | None:
    """Re-derives route and op legality directly from `op`'s replayed endpoints (no cache)."""
    val_args = tuple(a for a in op.args if isinstance(a, sc.Val))
    if op.op == sc.OpName.NORMALIZE and any(isinstance(p, sc.AxisParam) for p in op.params):
        if len(val_args) != 2:
            return sc.Violation("CertifyBind", f"{op.tag} Normalize requires 2 Val args")
        in_x = sched.values.get(val_args[0].val)
        in_g = sched.values.get(val_args[1].val)
        mode = (
            normalize_layout_mode(op, in_x, in_g) if in_x is not None and in_g is not None else None
        )
        if mode is None:
            return sc.Violation("CertifyBind", f"{op.tag} Normalize violates Width invariant")
        if not isinstance(op.method, DirectMethod):
            return sc.Violation("CertifyBind", f"{op.tag} Normalize requires DirectMethod")
        if op.method.tu.value == "Sub" and mode == "inter_sub":
            return sc.Violation(
                "CertifyBind", f"{op.tag} Normalize Direct<Sub> requires intra or full-cluster"
            )
        return None
    if op.op == sc.OpName.SWIGLU:
        if not isinstance(op.method, DirectMethod):
            return sc.Violation("CertifyBind", f"{op.tag} SwiGlu requires DirectMethod")
        return None
    if not op.is_transfer or not op.outs:
        return None
    dst_raw = sched.values.get(op.outs[0])
    src_vts = tuple(sched.values[a.val] for a in val_args if a.val in sched.values)
    if dst_raw is not None:
        if (is_hbm_vt(dst_raw) and any(is_rf_vt(s) for s in src_vts)) or (
            is_rf_vt(dst_raw) and any(is_hbm_vt(s) for s in src_vts)
        ):
            return sc.Violation(
                "CertifyBind", f"{op.tag} {op.method.kind} illegal between Hbm and RF"
            )
        if isinstance(op.method, DirectMethod) and (
            is_hbm_vt(dst_raw) or any(is_hbm_vt(s) for s in src_vts)
        ):
            return sc.Violation("CertifyBind", f"{op.tag} DirectMethod illegal on Hbm endpoint")
        if isinstance(op.method, TdmaMethod) and (
            is_rf_vt(dst_raw) or any(is_rf_vt(s) for s in src_vts)
        ):
            return sc.Violation("CertifyBind", f"{op.tag} TdmaMethod illegal on RF endpoint")
    if not isinstance(op.method, SwitchMethod) or dst_raw is None:
        return None
    if len(val_args) != 1:
        return sc.Violation("CertifyBind", f"{op.tag} SwitchMethod requires exactly 1 Val arg")
    sw_method = op.method
    src_orig = sched.values.get(val_args[0].val)
    if src_orig is None:
        return None
    idx_args = tuple(a for a in op.args if isinstance(a, sc.Idx))
    loop_b = op_loop_bounds(sched, op.id, bounds) if idx_args else None
    src_raw = resolve_indexed_vt(src_orig, dst_raw, idx_args, loop_b, bounds)
    if src_raw is None:
        return sc.Violation("CertifyBind", f"{op.tag} indexed Switch projection out of domain")
    pes = machine.chip.cluster.pes
    cl_sl = pes * machine.chip.cluster.pe.slices
    pkt = machine.chip.cluster.switch.packet_bytes
    if isinstance(dst_raw, sc.Trf) or (
        isinstance(dst_raw, sc.Scaled) and isinstance(dst_raw.data, sc.Trf)
    ):
        eff = {**src_raw.axis_sizes(), **dst_raw.axis_sizes()}
        hit = trf_switch_config(src_raw, dst_raw, eff, machine)
        if hit is None or hit[0] != sw_method.switch:
            return sc.Violation("CertifyBind", f"{op.tag} replayed TRF Switch route invalid")
        return None

    def check_dm_pair(s_dm: sc.Dm, d_dm: sc.Dm | sc.Vrf, *, match_cfg: bool) -> sc.Violation | None:
        eff = {**s_dm.axis_sizes(), **d_dm.axis_sizes()}
        cl_ok = s_dm.cluster == d_dm.cluster or (
            isinstance(d_dm, sc.Vrf)
            and isinstance(s_dm.cluster, mp.Broadcast)
            and s_dm.cluster.size >= d_dm.cluster.allocated(eff)
        )
        if (
            not cl_ok
            or s_dm.scalar != d_dm.scalar
            or s_dm.slice_size(eff) % pkt != 0
            or d_dm.slice_size(eff) % pkt != 0
        ):
            return sc.Violation("CertifyBind", f"{op.tag} replayed DM Switch packet mismatch")
        fr = switch_route(
            (s_dm.slice, d_dm.slice),
            (s_dm.element, d_dm.element),
            eff,
            (pes, cl_sl),
            packet_elems(s_dm.scalar, machine),
        )
        if fr is None or (match_cfg and fr[0] != sw_method.switch):
            return sc.Violation("CertifyBind", f"{op.tag} replayed DM Switch route invalid")
        return None

    if isinstance(src_raw, sc.Scaled) and isinstance(dst_raw, sc.Dm | sc.Vrf):
        if isinstance(src_raw.scale, sc.Dm):
            return check_dm_pair(src_raw.scale, dst_raw, match_cfg=True)
        return None
    if isinstance(src_raw, sc.Scaled) and isinstance(dst_raw, sc.Scaled):
        if src_raw.format != dst_raw.format:
            return sc.Violation("CertifyBind", f"{op.tag} scaled format mismatch")
        if (
            isinstance(src_raw.data, sc.Dm)
            and isinstance(dst_raw.data, sc.Dm | sc.Vrf)
            and (err_d := check_dm_pair(src_raw.data, dst_raw.data, match_cfg=True)) is not None
        ):
            return err_d
        if (
            isinstance(src_raw.scale, sc.Dm)
            and isinstance(dst_raw.scale, sc.Dm | sc.Vrf)
            and (err_s := check_dm_pair(src_raw.scale, dst_raw.scale, match_cfg=False)) is not None
        ):
            return err_s
        return None
    if isinstance(src_raw, sc.Dm) and isinstance(dst_raw, sc.Dm | sc.Vrf):
        return check_dm_pair(src_raw, dst_raw, match_cfg=True)
    return None


def verify_transfer_geometry(
    src_vt: sc.ValueType,
    dst_vt: sc.ValueType,
    method: ExecMethod,
    shape: Shape,
    machine: Machine,
) -> sc.Violation | None:
    """Rejects unproved or illegal transfer geometry before pricing."""
    if src_vt == dst_vt:
        return sc.Violation("CertifyBind", "redundant no-op InsertTransfer with identical layout")
    if isinstance(src_vt, sc.Opaque) or isinstance(dst_vt, sc.Opaque):
        return None
    if (is_hbm_vt(src_vt) and is_rf_vt(dst_vt)) or (is_rf_vt(src_vt) and is_hbm_vt(dst_vt)):
        msg = f"{method.kind} illegal between Hbm and RF ({src_vt.kind}->{dst_vt.kind})"
        return sc.Violation("CertifyBind", msg)
    if isinstance(method, DirectMethod) and (
        is_hbm_vt(src_vt) or is_hbm_vt(dst_vt) or not (is_rf_vt(src_vt) or is_rf_vt(dst_vt))
    ):
        return sc.Violation("CertifyBind", f"DirectMethod illegal for {src_vt.kind}->{dst_vt.kind}")
    if isinstance(method, HbmMulticastMethod) and not (is_hbm_vt(src_vt) and not is_hbm_vt(dst_vt)):
        return sc.Violation("CertifyBind", "HbmMulticastMethod requires Hbm source")
    if isinstance(method, TdmaMethod) and (is_rf_vt(src_vt) or is_rf_vt(dst_vt)):
        return sc.Violation("CertifyBind", "TdmaMethod illegal on RF endpoint")
    eff = {**src_vt.axis_sizes(), **dst_vt.axis_sizes(), **dict(shape.axes)}
    if isinstance(src_vt, sc.Dm) and isinstance(dst_vt, sc.Dm):
        s_sz = src_vt.per_chip_size(eff)
        d_sz = dst_vt.per_chip_size(eff)
        if s_sz != d_sz:
            msg = f"DM transfer size mismatch {s_sz}B != {d_sz}B"
            return sc.Violation("CertifyBind", msg)
    items = synth_transfer_items(src_vt, dst_vt, method, "ins", (dict(shape.axes), machine))
    if not items:
        return sc.Violation("CertifyBind", f"zero work items for {src_vt.kind}->{dst_vt.kind}")
    return None


def reconstruct_selected_program(
    nest_sched: sc.ScheduleIr,
    pre_sched: sc.ScheduleIr,
    solution: Solution,
    visa: VisaIr,
    ctx: CertifyCtx,
) -> Result[Reconstructed, Violations]:
    """Rebuilds selected-only `Program` strictly from replay with exact key-set and 1:1 checks."""
    leaf_env, machine, compiler, targets, deriv = (
        ctx.envelope,
        ctx.machine,
        ctx.compiler,
        ctx.targets,
        ctx.derivation,
    )
    bounds = envelope_bounds(leaf_env)
    shapes: tuple[Shape, ...] = leaf_env.corners()
    shape_dicts = tuple(dict(sh.axes) for sh in shapes)
    ops = collect_ops(nest_sched.body)
    op_ids = tuple(op.id for op in ops)
    orig_set = frozenset(op_ids)
    exp_op_ids = {int(o) for o in op_ids}
    pre_ops = {op.id: op for op in collect_ops(pre_sched.body)}
    folds = collect_folds(nest_sched)
    raw_folds = tuple(iter_folds(nest_sched.body))
    fold_by_id = {f.fold_id: f for f in folds}
    raw_fold_by_id = {f.fold_id: rf for f, rf in zip(folds, raw_folds, strict=True)}
    exp_fold_ids = {f.fold_id for f in folds}

    removed_ops = frozenset(st.op_id for st in deriv if isinstance(st, rw.RemoveTransfer))
    relayout_vals = frozenset(st.val for st in deriv if isinstance(st, rw.Relayout))
    relayout_src_vals = frozenset(
        st.val for st in deriv if isinstance(st, rw.Relayout) and st.source is not None
    )
    routed_ops = frozenset(st.op_id for st in deriv if isinstance(st, rw.Route))
    ins_cons_ops = frozenset(
        cid for st in deriv if isinstance(st, rw.InsertTransfer) for cid in st.consumers
    )
    exp_non_elided = {int(o) for o in op_ids if o not in removed_ops}

    # 0) Strict exact key-set validation BEFORE any normalization or domain construction.
    if set(solution.sequence.tiles) != exp_fold_ids:
        return Err(Violations.one("CertifyBind", "solution tiles key set mismatch"))
    if set(solution.sequence.hoists) != exp_op_ids:
        return Err(Violations.one("CertifyBind", "solution hoists key set mismatch"))
    if set(solution.sequence.shifts) != exp_op_ids:
        return Err(Violations.one("CertifyBind", "solution shifts key set mismatch"))
    if set(solution.tensor.layouts) != exp_op_ids:
        return Err(Violations.one("CertifyBind", "solution tensor.layouts key set mismatch"))
    if set(solution.method.methods) != exp_op_ids:
        return Err(Violations.one("CertifyBind", "solution method.methods key set mismatch"))
    if set(solution.tensor.selected_layouts) != exp_non_elided:
        return Err(Violations.one("CertifyBind", "solution selected_layouts key set mismatch"))
    if set(solution.method.selected_methods) != exp_op_ids:
        return Err(Violations.one("CertifyBind", "solution selected_methods key set mismatch"))
    valid_out_vids = {int(v) for op in ops if op.id not in removed_ops for v in op.outs}
    if not (set(solution.tensor.selected_out_layouts) <= valid_out_vids):
        return Err(Violations.one("CertifyBind", "solution selected_out_layouts has extra keys"))
    for op in ops:
        if op.id not in removed_ops and len(op.outs) > 1:
            for ov in op.outs:
                if int(ov) not in solution.tensor.selected_out_layouts:
                    msg = f"{op.tag} multi-output v{ov} missing from selected_out_layouts"
                    return Err(Violations.one("CertifyBind", msg))

    # Replay Tile and Elide steps logically over nest_sched folds to validate tiles and elisions.
    exp_tiles: dict[int, int] = {f.fold_id: (f.tile if f.tile is not None else 1) for f in folds}
    live_tiled = [f for f in folds if f.tile is not None]
    elided_folds: set[int] = set()
    for step in deriv:
        if isinstance(step, rw.Tile) and not step.span and step.index is not None:
            matches = [f for f in live_tiled if f.axis == step.axis]
            if 0 <= step.index < len(matches):
                exp_tiles[matches[step.index].fold_id] = step.factor
        elif isinstance(step, rw.Elide) and step.index is not None:
            matches = [f for f in live_tiled if f.axis == step.axis]
            if 0 <= step.index < len(matches):
                hit = matches[step.index]
                elided_folds.add(hit.fold_id)
                live_tiled.remove(hit)

    fold_domains: dict[int, tuple[int, ...]] = {}
    for f in folds:
        chosen = solution.sequence.tiles[f.fold_id]
        if chosen != exp_tiles[f.fold_id]:
            msg = f"fold {f.fold_id} tile {chosen} != replayed tile {exp_tiles[f.fold_id]}"
            return Err(Violations.one("CertifyBind", msg))
        fold_domains[f.fold_id] = (chosen,)

    fold_of: dict[sc.OpId, int | None] = {op.id: None for op in ops}
    direct_fold: dict[sc.OpId, int | None] = {op.id: None for op in ops}
    for f in folds:
        for oid in f.direct_op_ids:
            fold_of[oid] = f.fold_id
            direct_fold[oid] = f.fold_id

    fold_enclosing: dict[int, tuple[int, ...]] = {}
    for f in folds:
        chain: list[int] = [f.fold_id]
        par = f.parent
        while par is not None:
            chain.append(par)
            par = fold_by_id[par].parent
        chain.reverse()
        fold_enclosing[f.fold_id] = tuple(chain)

    segments_list: list[SegmentSpec] = []
    f_iter = iter(folds)

    def scan_segs(
        stmts: tuple[sc.Stmt, ...], path: BlockPath, scope: str, cur_fid: int | None
    ) -> None:
        direct_ops = tuple(int(st.id) for st in stmts if isinstance(st, sc.Op))
        if direct_ops:
            segments_list.append(SegmentSpec(path, scope, direct_ops, cur_fid))
        for i, st in enumerate(stmts):
            if isinstance(st, sc.Fold):
                fi = next(f_iter)
                scan_segs(st.body, (*path, (i, 0)), st.axis, fi.fold_id)
            elif isinstance(st, sc.Branch):
                scan_segs(st.then_body, (*path, (i, 0)), "", cur_fid)
                scan_segs(st.else_body, (*path, (i, 1)), "", cur_fid)

    scan_segs(nest_sched.body, (), "", None)
    segments = tuple(segments_list)

    def eval_fold_trips(
        fid: int, tile_ov: int | None, ext: dict[str, int], loop_vals: dict[str, int], s_idx: int
    ) -> int:
        rf = raw_fold_by_id[fid]
        if rf.tile is not None and tile_ov is not None and tile_ov != rf.tile:
            rf = rf.model_copy(update={"tile": tile_ov})
        return fold_trips(rf, ext, loop_vals, nest_sched, shapes[s_idx].launch)

    fold_min_trips: dict[tuple[int, int], int] = {}
    for f in folds:
        fid = f.fold_id
        for t in fold_domains[fid]:
            vals: list[int] = []
            for si, sh_d in enumerate(shape_dicts):
                ext = dict(sh_d)
                ext[f.axis] = min(ext.get(f.axis, t), leaf_env.min_extent(f.axis, t))
                vals.append(eval_fold_trips(fid, t if f.tile is not None else None, ext, {}, si))
            fold_min_trips[(fid, t)] = min(vals, default=0)

    hoistable = hoistable_ops(nest_sched)
    sh_caps = shift_caps(nest_sched, visa, leaf_env)
    hoist_shift = outer_hoist_shifts(nest_sched, sh_caps, hoistable)
    inner_shift = frozenset(
        oid for oid, cap in sh_caps.items()
        if cap > 0 and oid not in hoist_shift
        and (fid := fold_of[oid]) is not None and fold_by_id[fid].tile is not None
    )  # fmt: skip
    deferred = frozenset(
        op.id
        for op in ops
        if op.args and all(not isinstance(a, sc.Val) or a.val in nest_sched.inputs for a in op.args)
    )

    layouts: dict[sc.OpId, tuple[LayoutChoice, ...]] = {}
    methods: dict[sc.OpId, tuple[ExecMethod, ...]] = {}

    def unrescale_val(vt: sc.ValueType, vid: sc.ValId, oid: sc.OpId | None) -> sc.ValueType:
        cur = vt
        for fid, info in fold_by_id.items():
            chosen = fold_domains[fid][0]
            in_fold = (oid is not None and oid in info.op_ids) or vid in info.val_ids
            if (
                in_fold
                and info.tile is not None
                and info.tile != chosen
                and info.tile_sym
                and not isinstance(cur, sc.Hbm | sc.Opaque)
                and cur.axis_sizes().get(info.tile_sym) == chosen
            ):
                cur = cur.rescale(info.tile_sym, chosen, info.tile)
        return cur

    shape0 = shapes[-1]
    for op in ops:
        if op.id in removed_ops:
            if op.id in pre_ops:
                return Err(
                    Violations.one("CertifyBind", f"elided {op.tag} still present in replay")
                )
            out_vt = nest_sched.values[op.outs[0]] if op.outs else sc.Opaque(rust_type="()")
            layouts[op.id] = (LayoutChoice({}, out_vt, elided=True),)
            methods[op.id] = (op.method,)
            continue
        p_op = pre_ops.get(op.id)
        if p_op is None:
            return Err(Violations.one("CertifyBind", f"non-elided {op.tag} missing in replay"))
        if (r_err := verify_replayed_route(p_op, pre_sched, machine, bounds)) is not None:
            return Err(Violations((r_err,)))
        orig_vals = [a.val for a in op.args if isinstance(a, sc.Val)]
        pre_vals = [a.val for a in p_op.args if isinstance(a, sc.Val)]
        op_touched = (
            op.id in routed_ops
            or op.id in ins_cons_ops
            or any(v in relayout_vals for v in (*op.outs, *orig_vals))
            or p_op.method != op.method
        )
        orig_in = {v: nest_sched.values[v] for v in orig_vals if v in nest_sched.values}
        orig_out = nest_sched.values[op.outs[0]] if op.outs else sc.Opaque(rust_type="()")
        if not op_touched:
            in_map = dict(orig_in)
            out_vt = orig_out
            out_map = {v: nest_sched.values[v] for v in op.outs if v in nest_sched.values}
        else:
            in_map = {}
            for ov, pv in zip(orig_vals, pre_vals, strict=False):
                if pv in pre_sched.values:
                    in_map[ov] = (
                        orig_in[ov]
                        if ov not in relayout_vals and ov == pv and ov in orig_in
                        else unrescale_val(pre_sched.values[pv], ov, op.id)
                    )
            out_vt = (
                orig_out
                if op.outs and op.outs[0] not in relayout_vals
                else unrescale_val(pre_sched.values[p_op.outs[0]], op.outs[0], op.id)
                if p_op.outs
                else sc.Opaque(rust_type="()")
            )
            out_map = {
                ov: (
                    nest_sched.values[ov]
                    if ov not in relayout_vals and ov in nest_sched.values
                    else unrescale_val(pre_sched.values[pv], ov, op.id)
                )
                for ov, pv in zip(op.outs, p_op.outs, strict=False)
                if pv in pre_sched.values
            }
        ow = visa.work_for(op.id, op.origin)
        link_only_method = (
            in_map == orig_in
            and out_vt == orig_out
            and isinstance(p_op.method, TdmaMethod | PdmaMethod)
            and ow is not None
            and any(isinstance(it, work.Link) for it in ow.items)
        )
        changed = (
            op_touched
            and op.is_transfer
            and not link_only_method
            and (in_map != orig_in or out_vt != orig_out or p_op.method != op.method)
        )
        ext0 = {**dict(shape0.axes), **(ow.axes if ow is not None else {})}
        syn_raw = (
            synth_op_items(op, in_map, out_vt, p_op.method, (ext0, machine)) if changed else ()
        )
        syn_work = syn_raw if syn_raw else None
        if syn_work is None and out_vt != orig_out and ow is not None:
            o_d = orig_out.data if isinstance(orig_out, sc.Scaled) else orig_out
            n_d = out_vt.data if isinstance(out_vt, sc.Scaled) else out_vt
            if isinstance(o_d, sc.Dm | sc.Trf | sc.Vrf) and isinstance(
                n_d, sc.Dm | sc.Trf | sc.Vrf
            ):
                pe_sl = machine.chip.cluster.pe.slices
                o_eff = {**o_d.axis_sizes(), **ext0}
                n_eff = {**n_d.axis_sizes(), **ext0}
                o_sl, _ = slice_pe(o_d, o_eff, pe_sl, logical=True)
                n_sl, _ = slice_pe(n_d, n_eff, pe_sl, logical=True)
                a_sl, ape = slice_pe(n_d, n_eff, pe_sl)
                o_sb, n_sb = o_d.slice_size(o_eff), n_d.slice_size(n_eff)
                if n_sl > o_sl > 0 and n_sl % o_sl == 0 and o_sb > n_sb > 0 and o_sb % n_sb == 0:
                    k_f = min(n_sl // o_sl, o_sb // n_sb)
                    syn_work = tuple(scale_work(it, k_f, a_sl, ape) for it in ow.items)
                elif n_sb > o_sb > 0 and n_sb % o_sb == 0:
                    syn_work = tuple(it.scale(n_sb // o_sb) for it in ow.items)
        layouts[op.id] = (LayoutChoice(in_map, out_vt, work=syn_work, out_layouts=out_map),)
        methods[op.id] = (p_op.method,)

    # Complete 1:1 occurrence/use bijection over graph inputs, original ops, and inserted transfers.
    ins_ops = [op for op in collect_ops(pre_sched.body) if op.id not in orig_set]
    pre_prod = {v: op.id for op in pre_ops.values() for v in op.outs}
    nest_prod = {v: op.id for op in ops for v in op.outs}
    removed_src: dict[sc.ValId, sc.ValId] = {}
    for op in ops:
        if op.id in removed_ops and op.outs and op.args and isinstance(op.args[0], sc.Val):
            removed_src[op.outs[0]] = op.args[0].val
    for fid_e in elided_folds:
        for carry in raw_fold_by_id[fid_e].carries:
            removed_src[carry.param] = carry.init
            removed_src[carry.out] = carry.result

    def resolve_removed(vid: sc.ValId) -> sc.ValId:
        cur, seen_r = vid, set[sc.ValId]()
        while cur in removed_src and cur not in seen_r:
            seen_r.add(cur)
            cur = removed_src[cur]
        return cur

    ins_by_out: dict[sc.ValId, sc.Op] = {}
    ins_meta: dict[sc.OpId, tuple[sc.OpId | None, sc.ValId, sc.Op]] = {}
    for ins in ins_ops:
        if not ins.is_transfer or len(ins.outs) != 1:
            return Err(Violations.one("CertifyBind", f"extra non-transfer {ins.tag} in replay"))
        if (r_err := verify_replayed_route(ins, pre_sched, machine, bounds)) is not None:
            return Err(Violations((r_err,)))
        src_vals = [a.val for a in ins.args if isinstance(a, sc.Val)]
        if len(src_vals) != 1:
            return Err(Violations.one("CertifyBind", f"inserted {ins.tag} must have 1 source Val"))
        src_v = src_vals[0]
        src_vt = pre_sched.values.get(src_v)
        dst_vt = pre_sched.values.get(ins.outs[0])
        if src_vt is None or dst_vt is None:
            return Err(Violations.one("CertifyBind", f"inserted {ins.tag} missing value types"))
        if (cap_err := check_capacity(dst_vt, "CertifyBind", machine, bounds)) is not None:
            return Err(Violations((cap_err,)))
        g_err = verify_transfer_geometry(src_vt, dst_vt, ins.method, shape0, machine)
        if g_err is not None:
            return Err(Violations((g_err,)))
        raw_u = pre_prod.get(src_v) or nest_prod.get(src_v)
        if raw_u is not None and raw_u in orig_set:
            u_id: sc.OpId | None = raw_u
        elif src_v in nest_sched.inputs or src_v in pre_sched.values:
            if raw_u is not None and raw_u not in orig_set:
                return Err(Violations.one("CertifyBind", f"inserted {ins.tag} chained transfer"))
            u_id = None
        else:
            return Err(Violations.one("CertifyBind", f"inserted {ins.tag} unknown producer"))
        ins_by_out[ins.outs[0]] = ins
        ins_meta[ins.id] = (u_id, src_v, ins)

    ins_consumers: dict[sc.OpId, list[sc.OpId]] = {ins.id: [] for ins in ins_ops}
    for op in ops:
        if op.id in removed_ops:
            continue
        p_op = pre_ops[op.id]
        orig_vals = [a.val for a in op.args if isinstance(a, sc.Val)]
        pre_vals = [a.val for a in p_op.args if isinstance(a, sc.Val)]
        rewired = any(v in relayout_src_vals for v in op.outs)
        if not rewired and len(orig_vals) != len(pre_vals):
            return Err(Violations.one("CertifyBind", f"{op.tag} arg count changed in replay"))
        for ov, pv in zip(orig_vals, pre_vals, strict=False):
            ov_root = resolve_removed(ov)
            if pv in (ov_root, ov):
                continue
            if (ins_hit := ins_by_out.get(pv)) is not None:
                _, ins_src, _ = ins_meta[ins_hit.id]
                if ins_src not in (ov_root, ov) and not rewired:
                    msg = f"{op.tag} arg v{pv} transfer source v{ins_src} != v{ov_root}"
                    return Err(Violations.one("CertifyBind", msg))
                if op.id not in ins_consumers[ins_hit.id]:
                    ins_consumers[ins_hit.id].append(op.id)
                continue
            if rewired:
                continue
            return Err(Violations.one("CertifyBind", f"{op.tag} unmapped arg slot v{ov}->v{pv}"))

    for ins in ins_ops:
        if not ins_consumers[ins.id]:
            return Err(Violations.one("CertifyBind", f"inserted {ins.tag} has zero consumers"))

    sol_eids = sorted(solution.tensor.edges)
    if set(solution.tensor.selected_edge_methods) != set(sol_eids):
        return Err(Violations.one("CertifyBind", "selected_edge_methods key set mismatch"))
    if set(solution.sequence.edge_ranks) != set(sol_eids):
        return Err(Violations.one("CertifyBind", "edge_ranks key set mismatch"))
    if set(solution.sequence.edge_shifts) != set(sol_eids):
        return Err(Violations.one("CertifyBind", "edge_shifts key set mismatch"))
    if len(ins_ops) != len(sol_eids):
        msg = f"replayed physical transfers ({len(ins_ops)}) != Solution edges ({len(sol_eids)})"
        return Err(Violations.one("CertifyBind", msg))

    def edge_scope(u: sc.OpId | None, w: sc.OpId) -> ShiftScope:
        if u is None:
            return ShiftScope.NONE
        u_in, w_in = u in inner_shift, w in inner_shift
        if u_in and not w_in:
            return ShiftScope.PRODUCER if fold_of[u] == fold_of[w] else ShiftScope.CONSUMER
        if u_in and w_in and fold_of[u] != fold_of[w]:
            return ShiftScope.NONE
        if w_in and not u_in and (fold_of[u] != fold_of[w] or sh_caps.get(u, 0) > 0):
            return ShiftScope.PRODUCER
        return ShiftScope.BOTH

    # Pair physical inserted ops deterministically by InsertTransfer appearance in deriv.
    ins_by_id = {ins.id: ins for ins in ins_ops}
    deriv_ins_vals = [st.val for st in deriv if isinstance(st, rw.InsertTransfer)]
    ordered_ins: list[sc.Op] = []
    seen_ins: set[sc.OpId] = set()
    for dv in deriv_ins_vals:
        if (hit := ins_by_out.get(dv)) is not None and hit.id not in seen_ins:
            ordered_ins.append(hit)
            seen_ins.add(hit.id)
    for ins in ins_ops:
        if ins.id not in seen_ins:
            ordered_ins.append(ins_by_id[ins.id])

    edge_domains: list[EdgeDomain] = []
    edge_ins_op: dict[EdgeId, sc.Op] = {}
    ins_map: dict[int, sc.OpId] = {}
    for eid_int, ins in zip(sol_eids, ordered_ins, strict=True):
        eid = EdgeId(eid_int)
        u_id, src_v, _ = ins_meta[ins.id]
        cons_ids = tuple(ins_consumers[ins.id])
        scopes = {edge_scope(u_id, c) for c in cons_ids}
        if len(scopes) > 1:
            msg = f"shared {ins.tag} consumers span incompatible shift scopes"
            return Err(Violations.one("CertifyBind", msg))
        w_id = cons_ids[-1]
        src_vt = unrescale_val(pre_sched.values[src_v], src_v, u_id)
        dst_vt = unrescale_val(pre_sched.values[ins.outs[0]], ins.outs[0], w_id)
        items = synth_transfer_items(
            src_vt, dst_vt, ins.method, ins.tag, (dict(shape0.axes), machine)
        )
        match ins.method:
            case SwitchMethod(tu=tu, switch=cfg):
                plan = TransferPlan(TransferKind.SWITCH, cfg, items, unit=tu)
            case DirectMethod(tu=tu):
                plan = TransferPlan(TransferKind.DIRECT, None, items, unit=tu)
            case HbmMulticastMethod():
                plan = TransferPlan(TransferKind.HBM_MULTICAST, None, items)
            case ClusterSwapMethod():
                plan = TransferPlan(TransferKind.CLUSTER_SWAP, None, items)
            case PdmaMethod():
                plan = TransferPlan(TransferKind.INTER_CHIP, None, items)
            case _:
                plan = TransferPlan(TransferKind.DMA_COPY, None, items)
        ed = EdgeDomain(
            eid,
            u_id,
            w_id,
            src_v,
            {(0, 0): (plan,)},
            0,
            edge_scope(u_id, w_id),
            cons_ids,
            war=u_id is not None and not is_hbm_vt(dst_vt),
        )
        edge_domains.append(ed)
        edge_ins_op[eid] = ins
        ins_map[eid_int] = ins.id

    seq_vars = SequenceVars(
        fold_domains,
        hoistable,
        sh_caps,
        fold_of,
        inner_shift,
        deferred,
        segments=segments,
        fold_enclosing=fold_enclosing,
        fold_min_trips=fold_min_trips,
    )
    variables = Variables(
        op_ids, seq_vars, TensorVars(layouts, tuple(edge_domains)), MethodVars(methods)
    )

    def domain_trips(chain: tuple[int, ...], s_idx: int) -> int:
        if not chain:
            return 1
        ext = dict(shape_dicts[s_idx])

        def walk_chain(idx: int, loop_vals: dict[str, int]) -> int:
            fid = chain[idx]
            rf = raw_fold_by_id[fid]
            t_ov = fold_domains[fid][0]
            tr = eval_fold_trips(fid, t_ov if rf.tile is not None else None, ext, loop_vals, s_idx)
            if tr <= 0:
                return 0
            if idx + 1 >= len(chain):
                return tr
            nxt_rf = raw_fold_by_id[chain[idx + 1]]
            dep = any(
                isinstance(b, sc.Loop) and b.var == rf.var for b in (nxt_rf.start, nxt_rf.end)
            )
            if not dep:
                return tr * walk_chain(idx + 1, loop_vals)
            return sum(walk_chain(idx + 1, {**loop_vals, rf.var: step}) for step in range(tr))

        return walk_chain(0, {})

    op_costs: dict[sc.OpId, dict[OpKey, tuple[ShapeCost, ...]]] = {}
    for op in ops:
        fid = fold_of[op.id]
        t_val = fold_domains[fid][0] if fid is not None else 0
        info = fold_by_id[fid] if fid is not None else None
        base_t = (info.tile or 0) if info is not None else 0
        t_sym = info.tile_sym if info is not None else ""
        ho = solution.sequence.hoists[int(op.id)]
        dfid = direct_fold[op.id]
        op_chain = fold_enclosing[dfid] if dfid is not None else ()
        if ho and op_chain:
            op_chain = op_chain[:-1]
        lc, meth = layouts[op.id][0], methods[op.id][0]
        row = tuple(
            price_op(
                op,
                lc,
                meth,
                visa,
                TilePriceCtx(
                    t_val, base_t, t_sym, domain_trips(op_chain, si), sh, machine, compiler
                ),
            )
            for si, sh in enumerate(shapes)
        )
        op_costs[op.id] = {(t_val, 0, 0, ho): row}

    edge_costs: dict[EdgeId, dict[EdgeKey, tuple[ShapeCost, ...]]] = {}
    for ed in edge_domains:
        ins = edge_ins_op[ed.id]
        if ed.producer is None:
            fid = None
            t_val, base_t, t_sym = 0, 0, ""
            ed_chain: tuple[int, ...] = ()
        else:
            p_fid = fold_of[ed.producer]
            fid = p_fid if p_fid is not None else fold_of[ed.consumer]
            t_val = fold_domains[fid][0] if fid is not None else 0
            info = fold_by_id[fid] if fid is not None else None
            base_t = (info.tile or 0) if info is not None else 0
            t_sym = info.tile_sym if info is not None else ""
            df_u, df_w = direct_fold[ed.producer], direct_fold[ed.consumer]
            cu = fold_enclosing[df_u] if df_u is not None else ()
            cw = fold_enclosing[df_w] if df_w is not None else ()
            ed_chain = cu if len(cu) >= len(cw) else cw
        dst_vt = unrescale_val(pre_sched.values[ins.outs[0]], ins.outs[0], ed.consumer)
        plan = ed.plans[(0, 0)][0]
        row = tuple(
            price_edge(
                plan,
                dst_vt,
                TilePriceCtx(
                    t_val, base_t, t_sym, domain_trips(ed_chain, si), sh, machine, compiler
                ),
            )
            for si, sh in enumerate(shapes)
        )
        edge_costs[ed.id] = {(t_val, 0, 0, 0): row}

    smax = max(sh_caps.values(), default=0)
    horizons = tuple(
        max(
            1,
            (
                sum(
                    max((r[s].duration_ticks for r in op_costs[o].values()), default=0)
                    for o in op_ids
                )
                + sum(
                    max((r[s].duration_ticks for r in t.values()), default=0)
                    for t in edge_costs.values()
                )
            )
            * (smax + 2)
            + 10,
        )
        for s in range(len(shapes))
    )
    limits = resource_limits(machine, compiler)
    parameters = Parameters(shapes, op_costs, edge_costs, horizons, limits)
    precs = build_precedences(nest_sched, ops, variables, machine.chip.cluster.pe.sram.trf)

    consumers_map: dict[int, list[int]] = {int(oid): [] for oid in op_ids}
    for w_op in ops:
        for a in w_op.args:
            if (
                isinstance(a, sc.Val)
                and (u_id_c := nest_prod.get(a.val)) is not None
                and u_id_c != w_op.id
                and int(w_op.id) not in consumers_map[int(u_id_c)]
            ):
                consumers_map[int(u_id_c)].append(int(w_op.id))
    t_sets = tuple(
        frozenset(int(o) for o in f.op_ids)
        for f in folds
        if f.tile is not None and f.fold_id not in elided_folds
    )
    cons_tup = resolve_consumers(consumers_map, frozenset(int(o) for o in removed_ops), t_sets)
    op_by_id = {o.id: o for o in ops}
    ext_vrf = frozenset(
        int(oid) for f in folds if f.tile is not None for oid in f.direct_op_ids
        if any(isinstance(nest_sched.values[v], sc.Vrf) for v in op_by_id[oid].outs)
        and not any(isinstance(a, sc.Val) and a.val in f.def_ids for a in op_by_id[oid].args)
    )  # fmt: skip
    caps = build_capacities(
        variables, parameters, CapContext(cons_tup, visa.static, machine, compiler, ext_vrf)
    )
    coups = build_couplings(nest_sched, ops, hoistable, hoist_shift)
    tgts = targets or tuple(physical_floor(nest_sched, visa, sh, machine) for sh in shapes)
    obj = Objective(ctx.metric, tgts, ctx.layers, ctx.scale)
    prog = Program(variables, parameters, (*precs, *caps, *coups), obj)
    return Ok(Reconstructed(prog, ins_map, frozenset(elided_folds)))


def check_replay_binding(
    rec: Reconstructed,
    solution: Solution,
    deriv: tuple[rw.Rewrite, ...],
    pre_sched: sc.ScheduleIr,
    leaf_sched: sc.ScheduleIr,
) -> Result[None, Violations]:
    """Bidirectional 1:1 binding of layouts, methods, hoists, shifts, inserted ops, and ranks."""
    program, ins_map, elided_folds = rec.program, rec.ins_map, rec.elided_folds
    vars_p = program.variables
    seq_v, ten_v = vars_p.sequence, vars_p.tensor
    pre_ops = {op.id: op for op in collect_ops(pre_sched.body)}
    leaf_ops = {op.id: op for op in collect_ops(leaf_sched.body)}
    orig_ids = frozenset(vars_p.op_ids)
    ins_oid_to_eid = {oid: eid for eid, oid in ins_map.items()}
    elided_ids: set[int] = set()

    # 1) Original op presence, ALL outputs layout, and exact method binding.
    pre_folds = collect_folds(pre_sched)
    pre_fold_by_id = {f.fold_id: f for f in pre_folds}

    def rescale_expected(exp_vt: sc.ValueType, act_vt: sc.ValueType | None) -> sc.ValueType:
        rescaled = exp_vt
        if act_vt is None or isinstance(rescaled, sc.Hbm | sc.Opaque):
            return rescaled
        for fid_t, chosen_t in solution.sequence.tiles.items():
            fi = pre_fold_by_id.get(fid_t)
            sym_cands = (
                (fi.tile_sym,)
                if fi is not None and fi.tile_sym
                else tuple(
                    k
                    for k, v in rescaled.axis_sizes().items()
                    if not isinstance(act_vt, sc.Hbm | sc.Opaque)
                    and act_vt.axis_sizes().get(k) == chosen_t
                    and v != chosen_t
                )
            )
            for sym in sym_cands:
                base_sz = rescaled.axis_sizes().get(sym)
                if (
                    base_sz is not None
                    and base_sz != chosen_t
                    and not isinstance(act_vt, sc.Hbm | sc.Opaque)
                    and act_vt.axis_sizes().get(sym) == chosen_t
                ):
                    rescaled = rescaled.rescale(sym, base_sz, chosen_t)
        return rescaled

    for oid in vars_p.op_ids:
        oi = int(oid)
        lu = solution.tensor.layouts[oi]
        lc = ten_v.layouts[oid][lu]
        exp_m = solution.method.selected_methods[oi]
        if lc.elided:
            elided_ids.add(oi)
            if oid in pre_ops or oid in leaf_ops:
                return Err(
                    Violations.one("CertifyBind", f"elided {sc.op_tag(oid)} still in replay")
                )
            continue
        p_op = pre_ops.get(oid)
        if p_op is None:
            return Err(
                Violations.one("CertifyBind", f"non-elided {sc.op_tag(oid)} missing in replay")
            )
        for cur in (p_op, leaf_ops.get(oid)):
            if cur is not None and cur.method != exp_m:
                msg = f"{cur.tag} method {cur.method} contradicts Solution {exp_m}"
                return Err(Violations.one("CertifyBind", msg))
        if p_op.outs:
            exp_vt = solution.tensor.selected_layouts[oi]
            act_vt = pre_sched.values.get(p_op.outs[0])
            rescaled = rescale_expected(exp_vt, act_vt)
            if act_vt != rescaled and act_vt != exp_vt:
                msg = f"{sc.op_tag(oid)} layout {act_vt} contradicts Solution {rescaled}"
                return Err(Violations.one("CertifyBind", msg))
            for ov in p_op.outs:
                if int(ov) in solution.tensor.selected_out_layouts:
                    exp_o = solution.tensor.selected_out_layouts[int(ov)]
                    act_o = pre_sched.values.get(ov)
                    resc_o = rescale_expected(exp_o, act_o)
                    if act_o != resc_o and act_o != exp_o:
                        msg = f"{sc.op_tag(oid)} out v{ov} layout {act_o} != Solution {resc_o}"
                        return Err(Violations.one("CertifyBind", msg))

    # 2) Bidirectional Hoist binding using EXACT elided fold IDs (no blanket axis waiver).
    replayed_hoists = {int(st.op_id) for st in deriv if isinstance(st, rw.Hoist)}
    for oid in vars_p.op_ids:
        oi = int(oid)
        if oi in elided_ids:
            continue
        exp_h = solution.sequence.hoists[oi]
        if oi in replayed_hoists and not exp_h:
            return Err(Violations.one("CertifyBind", f"unexpected Hoist on {sc.op_tag(oid)}"))
        if exp_h and oi not in replayed_hoists:
            fid = seq_v.fold_of.get(oid)
            if fid is None or fid not in elided_folds:
                return Err(Violations.one("CertifyBind", f"missing Hoist on {sc.op_tag(oid)}"))

    # 3) Bidirectional Shift binding on BOTH original ops AND inserted transfers.
    replayed_shifts: dict[int, int] = {}
    replayed_ins: dict[int, int] = {}
    for step in deriv:
        if isinstance(step, rw.Shift):
            for oid, dist in step.shifts:
                if oid in orig_ids:
                    replayed_shifts[int(oid)] = replayed_shifts.get(int(oid), 0) + dist
                elif oid in ins_oid_to_eid:
                    eid = ins_oid_to_eid[oid]
                    replayed_ins[eid] = replayed_ins.get(eid, 0) + dist
                else:
                    return Err(Violations.one("CertifyBind", f"Shift {sc.op_tag(oid)} unknown op"))

    for oid in vars_p.op_ids:
        oi = int(oid)
        if oi in elided_ids:
            continue
        exp_sh = solution.sequence.shifts[oi]
        got_sh = replayed_shifts.get(oi, 0)
        if got_sh != exp_sh:
            msg = f"Shift on {sc.op_tag(oid)} replay {got_sh} != Solution {exp_sh}"
            return Err(Violations.one("CertifyBind", msg))

    for eid in ins_map:
        exp_esh = solution.sequence.edge_shifts[eid]
        got_esh = replayed_ins.get(eid, 0)
        if got_esh != exp_esh:
            msg = f"Shift on inserted edge:{eid} replay {got_esh} != Solution {exp_esh}"
            return Err(Violations.one("CertifyBind", msg))

    # 4) Bidirectional inserted-edge method check.
    for ed in ten_v.edges:
        eid = int(ed.id)
        exp_em = solution.tensor.selected_edge_methods[eid]
        pidx = solution.tensor.edges[eid]
        lu = 0 if ed.producer is None else solution.tensor.layouts[int(ed.producer)]
        lw = solution.tensor.layouts[int(ed.consumer)]
        plans = ed.plans.get((lu, lw), ())
        if not plans or pidx >= len(plans) or plans[pidx].to_method() != exp_em:
            return Err(Violations.one("CertifyBind", f"edge:{eid} method contradicts Solution"))
        ins_op = pre_ops[ins_map[eid]]
        if ins_op.method != exp_em:
            return Err(Violations.one("CertifyBind", f"edge:{eid} replayed method mismatch"))

    # 5) Exact block-path & unified 1D indexed occurrence stream binding in `leaf_sched`.
    # Match pre_sched and leaf_sched block trees in lockstep (Shift preserves Fold/Branch tree).
    leaf_ops_by_pre_block: dict[BlockPath, tuple[sc.OpId, ...]] = {}
    pre_block_of_op: dict[sc.OpId, BlockPath] = {}

    def match_trees(
        pre_stmts: tuple[sc.Stmt, ...], leaf_stmts: tuple[sc.Stmt, ...], pre_path: BlockPath
    ) -> sc.Violation | None:
        direct_pre = [st.id for st in pre_stmts if isinstance(st, sc.Op)]
        direct_leaf = tuple(
            st.id for st in leaf_stmts if isinstance(st, sc.Op) and st.id in pre_ops
        )
        if set(direct_pre) != set(direct_leaf):
            return sc.Violation(
                "CertifyBind", f"block {pre_path} op set mismatch between pre and leaf replay"
            )
        leaf_ops_by_pre_block[pre_path] = direct_leaf
        for oid_b in direct_pre:
            pre_block_of_op[oid_b] = pre_path
        pre_ctrl = [
            (i, st) for i, st in enumerate(pre_stmts) if isinstance(st, sc.Fold | sc.Branch)
        ]
        leaf_ctrl = [
            st
            for st in leaf_stmts
            if isinstance(st, sc.Fold | sc.Branch)
            and (not collect_ops((st,)) or any(o.id in pre_ops for o in collect_ops((st,))))
        ]
        if len(pre_ctrl) != len(leaf_ctrl):
            return sc.Violation("CertifyBind", f"control structure mismatch at {pre_path}")
        for (pi, ps), ls in zip(pre_ctrl, leaf_ctrl, strict=True):
            if isinstance(ps, sc.Fold) and isinstance(ls, sc.Fold) and ps.axis == ls.axis:
                if (err := match_trees(ps.body, ls.body, (*pre_path, (pi, 0)))) is not None:
                    return err
            elif isinstance(ps, sc.Branch) and isinstance(ls, sc.Branch):
                if (
                    err := match_trees(ps.then_body, ls.then_body, (*pre_path, (pi, 0)))
                ) is not None:
                    return err
                if (
                    err := match_trees(ps.else_body, ls.else_body, (*pre_path, (pi, 1)))
                ) is not None:
                    return err
            else:
                return sc.Violation("CertifyBind", f"control kind mismatch at {pre_path}")
        return None

    if (m_err := match_trees(pre_sched.body, leaf_sched.body, ())) is not None:
        return Err(Violations((m_err,)))

    default_segs: list[SegmentSpec] = (
        [SegmentSpec((), "", tuple(int(o) for o in vars_p.op_ids), None)] if vars_p.op_ids else []
    )
    raw_segs: list[SegmentSpec] = list(seq_v.segments) if seq_v.segments else default_segs
    if any(ed.producer is None for ed in ten_v.edges) and not any(sg.path == () for sg in raw_segs):
        raw_segs.insert(0, SegmentSpec((), "", (), None))
    top_seg = next((i for i, sg in enumerate(raw_segs) if sg.path == ()), 0)
    seg_of: dict[int, int] = {o: i for i, sg in enumerate(raw_segs) for o in sg.op_ids}
    seg_edges: dict[int, list[int]] = {i: [] for i in range(len(raw_segs))}
    for ed in ten_v.edges:
        es = top_seg if ed.producer is None else seg_of.get(int(ed.producer), top_seg)
        seg_edges[es].append(int(ed.id))

    if set(solution.sequence.ranks) != {sg.path for sg in raw_segs}:
        return Err(Violations.one("CertifyBind", "ranks segment paths do not match Program"))

    for seg_i, sg in enumerate(raw_segs):
        perm = solution.sequence.ranks[sg.path]
        s_eids = seg_edges[seg_i]
        total_n = len(perm) + len(s_eids)
        stream: list[tuple[sc.OpId, bool] | None] = [None] * total_n
        for eid in s_eids:
            pos = solution.sequence.edge_ranks[eid]
            ed = next(e for e in ten_v.edges if int(e.id) == eid)
            ho_e = False if ed.producer is None else solution.sequence.hoists[int(ed.producer)]
            stream[pos] = (ins_map[eid], ho_e)
        free_slots = [idx for idx, slot in enumerate(stream) if slot is None]
        for slot, oi in zip(free_slots, perm, strict=True):
            if oi not in elided_ids:
                stream[slot] = (sc.OpId(oi), solution.sequence.hoists[oi])

        for ho_flag in (False, True):
            expected_ops = tuple(
                oid_s
                for entry in stream
                if entry is not None and entry[1] is ho_flag
                for oid_s in (entry[0],)
            )
            if not expected_ops:
                continue
            target_paths = {
                pre_block_of_op[oid_s] for oid_s in expected_ops if oid_s in pre_block_of_op
            }
            if len(target_paths) != 1 and (
                sg.path != () or any(oid_s in orig_ids for oid_s in expected_ops)
            ):
                msg = f"segment {sg.path} (hoist={ho_flag}) split across {sorted(target_paths)}"
                return Err(Violations.one("CertifyBind", msg))
            for blk_path in sorted(target_paths):
                actual_blk = leaf_ops_by_pre_block[blk_path]
                blk_exp = tuple(
                    oid_s for oid_s in expected_ops if pre_block_of_op.get(oid_s) == blk_path
                )
                exp_set = frozenset(blk_exp)
                actual_sub = tuple(oid_b for oid_b in actual_blk if oid_b in exp_set)
                if actual_sub != blk_exp:
                    msg = f"block {blk_path} order {actual_sub} != Solution rank {blk_exp}"
                    return Err(Violations.one("CertifyBind", msg))
    return Ok(None)
