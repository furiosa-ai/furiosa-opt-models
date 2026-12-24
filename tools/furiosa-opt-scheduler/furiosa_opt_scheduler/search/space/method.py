"""Axis 3 (`Method`) monadic space: intersect supported `ExecMethod`s with realized ports."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...ir import mapping as mp
from ...ir import work
from ...ir.schedule import ir as sc
from ...ir.schedule import method as mt
from ...ir.schedule.ir import Dm, Idx, Op, OpName, Scaled, ScaleFormat, ScheduleIr, Trf, Val, Vrf
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ...space import Space
from . import legality as leg
from . import operand as opd
from . import route_match as rm
from .proof import Proof, dedup_space, filter_space, of_space, pure_space

__all__ = ["legal_methods"]


def legal_methods(
    op: Op,
    layout: opd.LayoutChoice,
    visa: VisaIr,
    mach: Machine,
    scope: tuple[ScheduleIr, PyMapping[str, int]] | None = None,
) -> Space[mt.ExecMethod, Proof]:
    if layout.elided:
        return pure_space(op.method)
    ow = visa.ops.get(op.id)
    items = layout.work if layout.work is not None else (ow.items if ow is not None else ())
    has_dpe = op.is_contract or any(isinstance(it, work.Dpe) for it in items)
    out_l = layout.out_layout
    main_u, sub_u = work.ComputeUnit.MAIN, work.ComputeUnit.SUB

    def route_dm(s: Dm, d: Dm | Vrf) -> mt.SwitchConfig | None:
        eff = {**s.axis_sizes(), **d.axis_sizes()}
        cl_ok = s.cluster == d.cluster or (
            isinstance(d, Vrf)
            and isinstance(s.cluster, mp.Broadcast)
            and s.cluster.size >= d.cluster.allocated(eff)
        )
        return leg.switch_transfer_legal(s, d, mach, eff) if cl_ok else None

    if has_dpe:
        if isinstance(op.method, mt.SwitchMethod):
            return pure_space(mt.SwitchMethod(tu=main_u, switch=op.method.switch))
        vs = tuple(layout.in_layouts.values())
        a_dm = next((v.data for v in vs if isinstance(v, Scaled) and isinstance(v.data, Dm)), None)
        w_tr = next((v.data for v in vs if isinstance(v, Scaled) and isinstance(v.data, Trf)), None)
        if (
            a_dm
            and w_tr
            and a_dm.slice != w_tr.slice
            and (
                sw := rm.switch_weight_config(
                    a_dm, w_tr, {**a_dm.axis_sizes(), **w_tr.axis_sizes()}, mach
                )
            )
        ):
            return pure_space(mt.SwitchMethod(tu=main_u, switch=sw))
        return pure_space(mt.DirectMethod(tu=main_u))
    if layout.source is not None and isinstance(out_l, Vrf):
        st = layout.in_layouts.get(layout.source)
        if (
            any(isinstance(i, work.Switch) for i in items)
            and isinstance(st, Scaled)
            and isinstance(st.scale, Dm)
        ):
            return (
                pure_space(mt.SwitchMethod(tu=sub_u, switch=sw))
                if (sw := route_dm(st.scale, out_l)) is not None
                else Space.of((), Proof(reasons=(f"{op.tag}:no_scale_switch",)))
            )
        return pure_space(mt.DirectMethod(tu=sub_u))
    if op.is_transfer:
        in_vts = tuple(layout.in_layouts.values())
        if (opd.is_hbm_vt(out_l) and any(opd.is_rf_vt(v) for v in in_vts)) or (
            opd.is_rf_vt(out_l) and any(opd.is_hbm_vt(v) for v in in_vts)
        ):
            return Space.of((), Proof(reasons=(f"{op.tag}:hbm_rf_transfer_unsupported",)))
        if isinstance(op.method, mt.DirectMethod) and (
            opd.is_hbm_vt(out_l) or any(opd.is_hbm_vt(v) for v in in_vts)
        ):
            return Space.of((), Proof(reasons=(f"{op.tag}:direct_hbm_unsupported",)))
        if isinstance(op.method, mt.TdmaMethod) and (
            opd.is_rf_vt(out_l) or any(opd.is_rf_vt(v) for v in in_vts)
        ):
            return Space.of((), Proof(reasons=(f"{op.tag}:tdma_rf_unsupported",)))
    val_args = tuple(a for a in op.args if isinstance(a, Val))
    idx_args = tuple(a for a in op.args if isinstance(a, Idx))
    n_idx = len(idx_args)
    if op.is_transfer and isinstance(op.method, mt.SwitchMethod) and len(val_args) != 1:
        return Space.of((), Proof(reasons=(f"{op.tag}:switch_requires_single_val",)))
    sv_raw = (
        layout.in_layouts.get(val_args[0].val) if op.is_transfer and len(val_args) == 1 else None
    )
    ir, bounds = scope if scope is not None else (None, None)
    loop_b = opd.op_loop_bounds(ir, op.id, bounds) if ir is not None and idx_args else None
    if sv_raw is not None:
        sv = opd.resolve_indexed_vt(sv_raw, out_l, idx_args, loop_b, bounds)
        if sv is None:
            return Space.of((), Proof(reasons=(f"{op.tag}:indexed_domain_out_of_bounds",)))
    else:
        sv = None
    if op.op == OpName.NORMALIZE and any(isinstance(p, sc.AxisParam) for p in op.params):
        if len(val_args) != 2:
            return Space.of((), Proof(reasons=(f"{op.tag}:normalize_requires_two_vals",)))
        in_x = layout.in_layouts.get(val_args[0].val)
        in_g = layout.in_layouts.get(val_args[1].val)
        norm_mode = (
            opd.normalize_layout_mode(op, in_x, in_g)
            if in_x is not None and in_g is not None
            else None
        )
        if norm_mode is None:
            return Space.of((), Proof(reasons=(f"{op.tag}:illegal_normalize_layout",)))
        if norm_mode in ("intra", "inter_full"):
            return of_space((mt.DirectMethod(tu=main_u), mt.DirectMethod(tu=sub_u)))
        return pure_space(mt.DirectMethod(tu=main_u))
    if sv is not None and opd.is_trf_vt(out_l):
        eff_trf = {**sv.axis_sizes(), **out_l.axis_sizes()}
        if (hit := rm.trf_switch_config(sv, out_l, eff_trf, mach)) is not None:
            return pure_space(mt.SwitchMethod(tu=sub_u, switch=hit[0]))
        if isinstance(op.method, mt.SwitchMethod):
            return Space.of((), Proof(reasons=(f"{op.tag}:illegal_switch_route",)))
        if isinstance(op.method, mt.TdmaMethod):
            return Space.of((), Proof(reasons=(f"{op.tag}:tdma_to_rf_unsupported",)))
        if isinstance(op.method, mt.DirectMethod):
            s_d = sv.data if isinstance(sv, Scaled) else sv
            d_d = out_l.data if isinstance(out_l, Scaled) else out_l
            if (
                isinstance(s_d, Dm)
                and isinstance(d_d, Trf)
                and s_d.slice.allocated(eff_trf) != d_d.slice.allocated(eff_trf)
            ):
                return Space.of((), Proof(reasons=(f"{op.tag}:direct_slice_mismatch",)))
    if sv is not None and isinstance(out_l, Vrf) and isinstance(op.method, mt.TdmaMethod):
        return Space.of((), Proof(reasons=(f"{op.tag}:tdma_to_vrf_unsupported",)))
    dual = (
        op.is_transfer
        and not any(isinstance(v, Scaled) for v in layout.in_layouts.values())
        and isinstance(out_l, Dm | Trf)
    )
    is_quantize = (
        op.is_transfer
        and sv is not None
        and isinstance(sv, Dm)
        and isinstance(out_l, Scaled)
        and opd.scaled_dm(out_l) is not None
        and out_l.format in (ScaleFormat.FP8_BLOCK, ScaleFormat.FP8_CHANNEL)
    )
    cands: list[mt.ExecMethod] = [op.method]
    if isinstance(op.method, mt.SwitchMethod):
        sw = op.method.switch
        if (
            sv is not None
            and isinstance(out_l, Dm | Vrf)
            and (
                s_dm := sv
                if isinstance(sv, Dm)
                else (sv.scale if isinstance(sv, Scaled) and isinstance(sv.scale, Dm) else None)
            )
        ):
            if (sw_r := route_dm(s_dm, out_l)) is None:
                return Space.of((), Proof(reasons=(f"{op.tag}:illegal_switch_route",)))
            sw = sw_r
            cands[:] = [mt.SwitchMethod(tu=op.method.tu, switch=sw_r)]
        elif (
            sv is not None
            and isinstance(sv, Scaled)
            and isinstance(out_l, Scaled)
            and isinstance(sv.data, Dm)
            and isinstance(sv.scale, Dm)
            and isinstance(out_l.data, Dm)
            and isinstance(out_l.scale, Dm)
        ):
            if (sw_d := route_dm(sv.data, out_l.data)) is None or route_dm(
                sv.scale, out_l.scale
            ) is None:
                return Space.of((), Proof(reasons=(f"{op.tag}:illegal_scaled_switch_route",)))
            sw = sw_d
            order = (sub_u, main_u) if op.method.tu is sub_u else (main_u, sub_u)
            cands[:] = [mt.SwitchMethod(tu=u, switch=sw_d) for u in order]
        if dual:
            order = (sub_u, main_u) if op.method.tu is sub_u else (main_u, sub_u)
            cands = [mt.SwitchMethod(tu=u, switch=sw) for u in order]
    elif isinstance(op.method, mt.DirectMethod):
        pure_tu = (
            isinstance(out_l, Dm | Vrf)
            and bool(items)
            and all(isinstance(i, work.Ve | work.Te | work.Sram) for i in items)
        )
        if (
            dual
            or is_quantize
            or pure_tu
            or (op.op in (OpName.ADD, OpName.SWIGLU, "Max") and isinstance(out_l, Dm))
        ) and not any(isinstance(i, work.Hbm | work.Link) for i in items):
            cands = [mt.DirectMethod(tu=main_u), mt.DirectMethod(tu=sub_u)]
    elif isinstance(op.method, mt.ClusterSwapMethod | mt.HbmMulticastMethod):
        cands = [op.method]
        if isinstance(op.method, mt.ClusterSwapMethod) and sv is not None and opd.is_hbm_vt(sv):
            cands.append(mt.HbmMulticastMethod())
        elif (
            isinstance(op.method, mt.HbmMulticastMethod)
            and sv is not None
            and not opd.is_hbm_vt(sv)
        ):
            cands.append(mt.ClusterSwapMethod())
    elif (
        op.is_transfer
        and isinstance(op.method, mt.TdmaMethod | mt.PdmaMethod)
        and mach.chips > 1
        and any(isinstance(i, work.Link) for i in items)
    ):
        cands = [mt.TdmaMethod(), mt.PdmaMethod()]
    elif isinstance(op.method, mt.TdmaMethod) and sv is not None and n_idx == 0:
        sp, dp, sw_c = opd.dm_parts(sv), opd.dm_parts(out_l), None
        if sp is not None and dp is not None and type(sv) is type(out_l):
            if sp[1] is None and dp[1] is None:
                pkt_el = rm.packet_elems(sp[0].scalar, mach)
                if sp[0].element.allocated() == pkt_el and dp[0].element.allocated() == pkt_el:
                    sw_c = None
                else:
                    sw_c = route_dm(sp[0], dp[0])
            elif (
                sp[1] is not None
                and dp[1] is not None
                and isinstance(sv, Scaled)
                and isinstance(out_l, Scaled)
                and sv.format == out_l.format
                and (c_d := route_dm(sp[0], dp[0])) is not None
                and route_dm(sp[1], dp[1]) is not None
            ):
                sw_c = c_d
        if sw_c is not None:
            cands.extend(mt.SwitchMethod(tu=u, switch=sw_c) for u in (sub_u, main_u))
        if sp is not None and dp is not None and sp[0].cluster != dp[0].cluster:
            cands.append(mt.HbmMulticastMethod())
    return dedup_space(
        filter_space(
            of_space(cands),
            lambda m: (
                not (
                    has_dpe
                    and isinstance(m, mt.DirectMethod | mt.SwitchMethod)
                    and m.tu is not main_u
                )
            ),
            lambda m: f"{op.tag}:illegal_method:{m.kind}",
        ),
        lambda m: m.model_dump_json(),
    )
