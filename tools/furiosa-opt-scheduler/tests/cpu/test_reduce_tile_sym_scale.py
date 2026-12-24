"""Unit tests for generic reduce-axis `Tile` auto-discovery and symmetric VRF-scale rewire."""

from __future__ import annotations

from dataclasses import replace

from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.ir.work import ComputeUnit
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine
from furiosa_opt_scheduler.optimization import csp
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.certificate import (
    Bounded,
    Certificate,
    LeafProof,
    Optimal,
    RegionSolved,
    RegretBound,
)
from furiosa_opt_scheduler.search.certify import certify
from furiosa_opt_scheduler.search.program import build_program
from furiosa_opt_scheduler.search.program.law import ppn_subunits
from furiosa_opt_scheduler.search.program.price import output_ppn
from furiosa_opt_scheduler.search.solver.derivation import lower_derivation
from furiosa_opt_scheduler.search.solver.nest import solve_region
from furiosa_opt_scheduler.search.space.binding import role_choices, scale_rewire_choices
from furiosa_opt_scheduler.search.space.operand import find_scale_pairs
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.reduce_tile import discover_reduce_tiles
from furiosa_opt_scheduler.search.space.sequence import loop_nests
from furiosa_opt_scheduler.search.space.transfer import transfer_alternatives


def build_trf_blocked_span_fixture() -> tuple[sc.ScheduleIr, VisaIr]:
    """Generic 2-GEMM block whose `Mid=12288` weights occupy `96 KiB/slice` (> `trf // 2`)."""
    b1, b2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    s_row = mp.Symbol(symbol="RowTile", size=64)
    s_hid = mp.Symbol(symbol="Hid", size=4096)
    s_mid = mp.Symbol(symbol="Mid", size=12288)
    s_og = mp.Symbol(symbol="Groups", size=8)

    hid_sl = mp.Stride(inner=s_hid, stride=128)
    hid_el = mp.Modulo(inner=s_hid, modulo=128)
    hid_sc = mp.Stride(inner=hid_el, stride=128)
    act_sl = mp.Pair(left=s_og, right=hid_sl)
    w1_cl = mp.Stride(inner=s_mid, stride=6144)
    w1_sl_l = mp.Stride(inner=mp.Modulo(inner=s_mid, modulo=6144), stride=768)
    w1_sl = mp.Pair(left=w1_sl_l, right=hid_sl)
    w1_el = mp.Pair(left=mp.Modulo(inner=s_mid, modulo=768), right=hid_el)
    w1_sc = mp.Pair(left=mp.Modulo(inner=s_mid, modulo=768), right=hid_sc)

    mid_sl = mp.Stride(inner=mp.Modulo(inner=s_mid, modulo=768), stride=384)
    mid_el = mp.Modulo(inner=s_mid, modulo=384)
    mid_sc = mp.Stride(inner=mid_el, stride=128)
    w2_sl = mp.Pair(left=mp.Stride(inner=s_hid, stride=256), right=mp.Pair(left=s_og, right=mid_sl))
    w2_el = mp.Pair(left=mp.Modulo(inner=s_hid, modulo=256), right=mid_el)
    w2_sc = mp.Pair(left=mp.Modulo(inner=s_hid, modulo=256), right=mid_sc)

    mid_out_sl = mp.Pair(left=s_og, right=mp.Pair(left=mid_sl, right=mp.Broadcast(size=16)))
    mid_out_el = mp.Pair(left=s_row, right=mp.Modulo(inner=s_mid, modulo=384))
    out_sl = mp.Stride(inner=s_hid, stride=16)
    out_el = mp.Pair(left=s_row, right=mp.Modulo(inner=s_hid, modulo=16))

    act_trf = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3, chip=b1, cluster=b2, slice=act_sl,
            lane=mp.Modulo(inner=s_row, modulo=8),
            element=mp.Pair(left=mp.Stride(inner=s_row, stride=8), right=hid_el),
        ),
        scale=sc.Vrf(
            scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=act_sl,
            element=mp.Pair(left=hid_sc, right=s_row),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )  # fmt: skip
    w1_dm = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=b1, cluster=w1_cl, slice=w1_sl, element=w1_el),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=b1, cluster=w1_cl, slice=w1_sl, element=w1_sc),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    w1_vrf = sc.Vrf(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=act_sl, element=w1_sc)
    mid_dm = sc.Dm(scalar=mp.Scalar.BF16, chip=b1, cluster=b2, slice=mid_out_sl, element=mid_out_el)
    mid_trf = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3, chip=b1, cluster=b2, slice=w2_sl,
            lane=mp.Modulo(inner=s_row, modulo=8),
            element=mp.Pair(left=mp.Stride(inner=s_row, stride=8), right=mid_el),
        ),
        scale=sc.Vrf(
            scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=w2_sl,
            element=mp.Pair(left=mid_sc, right=s_row),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )  # fmt: skip
    w2_dm = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=b1, cluster=b2, slice=w2_sl, element=w2_el),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=w2_sl, element=w2_sc),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    w2_vrf = sc.Vrf(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=w2_sl, element=w2_sc)
    out_dm = sc.Dm(scalar=mp.Scalar.BF16, chip=b1, cluster=b2, slice=out_sl, element=out_el)

    small_el = mp.Pair(left=mp.Modulo(inner=s_hid, modulo=128), right=hid_el)
    small_sc = mp.Pair(left=mp.Modulo(inner=s_hid, modulo=128), right=hid_sc)
    small_w = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=b1, cluster=b2, slice=act_sl, element=small_el),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=act_sl, element=small_sc),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    small_vrf = sc.Vrf(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=act_sl, element=small_sc)
    small_out = sc.Dm(scalar=mp.Scalar.BF16, chip=b1, cluster=b2, slice=out_sl, element=out_el)

    sub_m = mt.DirectMethod(tu=ComputeUnit.SUB)
    main_m = mt.DirectMethod(tu=ComputeUnit.MAIN)
    v, o = sc.ValId, sc.OpId
    values: dict[sc.ValId, sc.ValueType] = {
        v(0): act_trf, v(1): w1_dm, v(2): w2_dm, v(3): small_w,
        v(4): small_vrf, v(5): small_out, v(6): w1_vrf, v(7): mid_dm,
        v(8): mid_trf, v(9): w2_vrf, v(10): out_dm, v(11): out_dm,
    }  # fmt: skip
    body: tuple[sc.Stmt, ...] = (
        sc.Op(id=o(0), op=sc.OpName.TRANSFER, method=sub_m, args=(sc.Val(val=v(3)),), outs=(v(4),)),
        sc.Op(
            id=o(1),
            op=sc.OpName.CONTRACT,
            method=main_m,
            args=(sc.Val(val=v(0)), sc.Val(val=v(3)), sc.Val(val=v(4))),
            outs=(v(5),),
        ),
        sc.Op(id=o(2), op=sc.OpName.TRANSFER, method=sub_m, args=(sc.Val(val=v(1)),), outs=(v(6),)),
        sc.Op(
            id=o(3),
            op=sc.OpName.CONTRACT,
            method=main_m,
            args=(sc.Val(val=v(0)), sc.Val(val=v(1)), sc.Val(val=v(6))),
            outs=(v(7),),
        ),
        sc.Op(id=o(4), op=sc.OpName.TRANSFER, method=sub_m, args=(sc.Val(val=v(7)),), outs=(v(8),)),
        sc.Op(id=o(5), op=sc.OpName.TRANSFER, method=sub_m, args=(sc.Val(val=v(2)),), outs=(v(9),)),
        sc.Op(
            id=o(6),
            op=sc.OpName.CONTRACT,
            method=main_m,
            args=(sc.Val(val=v(8)), sc.Val(val=v(2)), sc.Val(val=v(9))),
            outs=(v(10),),
        ),
        sc.Op(
            id=o(7),
            op=sc.OpName.ADD,
            method=main_m,
            args=(sc.Val(val=v(5)), sc.Val(val=v(10))),
            outs=(v(11),),
        ),
    )
    sched = sc.ScheduleIr(
        family="synthetic", chips=1, inputs=(v(0), v(1), v(2), v(3)), outputs=(v(11),),
        values=values, body=body,
    )  # fmt: skip
    dpe_w = OpWork(items=(work.Dpe("op:3", 64 * 4096 * 12288, mp.Scalar.F8E4M3, ComputeUnit.MAIN),))
    visa = VisaIr("synthetic", 1, {o(1): dpe_w, o(3): dpe_w, o(6): dpe_w})
    assert isinstance(sched.check(), Ok)
    return sched, visa


def build_sym_scale_fixture() -> tuple[sc.ScheduleIr, VisaIr]:
    """Generic Act-in-TRF 3-arg `Contract` with paired `Transfer<Vrf>` inside `Fold(Row, 128)`."""
    b1, b2, b8 = mp.Broadcast(size=1), mp.Broadcast(size=2), mp.Broadcast(size=8)
    s_row = mp.Symbol(symbol="RowTile", size=128)
    s_hid = mp.Symbol(symbol="Hid", size=4096)
    s_out = mp.Symbol(symbol="Out", size=4096)
    s_og = mp.Symbol(symbol="Groups", size=8)

    hid_sl = mp.Stride(inner=s_hid, stride=128)
    hid_el = mp.Modulo(inner=s_hid, modulo=128)
    hid_sc = mp.Stride(inner=hid_el, stride=128)
    src_sl = mp.Pair(left=hid_sl, right=mp.Padding(inner=b1, padding=8))
    bcast_sl = mp.Pair(left=b8, right=hid_sl)
    act_sl = mp.Pair(left=s_og, right=hid_sl)
    w_cl = mp.Stride(inner=s_out, stride=2048)
    w_sl_l = mp.Stride(inner=mp.Modulo(inner=s_out, modulo=2048), stride=256)
    w_sl = mp.Pair(left=w_sl_l, right=hid_sl)
    w_el = mp.Pair(left=mp.Modulo(inner=s_out, modulo=256), right=hid_el)
    w_sc = mp.Pair(left=mp.Modulo(inner=s_out, modulo=256), right=hid_sc)
    act_el = mp.Pair(
        left=mp.Modulo(inner=s_row, modulo=8),
        right=mp.Pair(left=mp.Stride(inner=s_row, stride=8), right=hid_el),
    )
    act_sc = mp.Pair(left=hid_sc, right=s_row)

    act_bf16 = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=b1,
        cluster=b2,
        slice=src_sl,
        element=mp.Pair(left=s_row, right=hid_el),
    )
    act_src = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=b1, cluster=b2, slice=src_sl, element=act_el),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=src_sl, element=act_sc),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    act_dm = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=b1, cluster=b2, slice=bcast_sl, element=act_el),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=bcast_sl, element=act_sc),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    act_trf = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3,
            chip=b1,
            cluster=b2,
            slice=act_sl,
            lane=mp.Modulo(inner=s_row, modulo=8),
            element=mp.Pair(left=mp.Stride(inner=s_row, stride=8), right=hid_el),
        ),
        scale=sc.Vrf(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=act_sl, element=act_sc),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    wt_dm = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=b1, cluster=w_cl, slice=w_sl, element=w_el),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=b1, cluster=w_cl, slice=w_sl, element=w_sc),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    wt_vrf = sc.Vrf(scalar=mp.Scalar.F32, chip=b1, cluster=b2, slice=act_sl, element=w_sc)
    out_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=b1,
        cluster=w_cl,
        slice=mp.Stride(inner=mp.Modulo(inner=s_out, modulo=2048), stride=8),
        element=mp.Pair(left=s_row, right=mp.Modulo(inner=s_out, modulo=8)),
    )
    out_hbm = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=b1,
        element=mp.Pair(left=mp.Symbol(symbol="Row", size=256), right=s_out),
    )

    sub_m, main_m, tdma_m = (
        mt.DirectMethod(tu=ComputeUnit.SUB),
        mt.DirectMethod(tu=ComputeUnit.MAIN),
        mt.TdmaMethod(),
    )
    v, o = sc.ValId, sc.OpId
    values: dict[sc.ValId, sc.ValueType] = {
        v(0): act_bf16, v(1): wt_dm, v(2): out_hbm, v(3): out_hbm,
        v(4): act_dm, v(5): act_trf, v(6): wt_vrf, v(7): out_dm,
        v(8): out_hbm, v(9): out_hbm, v(10): act_src,
    }  # fmt: skip
    loop_body: tuple[sc.Stmt, ...] = (
        sc.Op(
            id=o(5), op=sc.OpName.TRANSFER, method=sub_m, args=(sc.Val(val=v(0)),), outs=(v(10),)
        ),
        sc.Op(
            id=o(0), op=sc.OpName.TRANSFER, method=tdma_m, args=(sc.Val(val=v(10)),), outs=(v(4),)
        ),
        sc.Op(id=o(1), op=sc.OpName.TRANSFER, method=sub_m, args=(sc.Val(val=v(4)),), outs=(v(5),)),
        sc.Op(id=o(2), op=sc.OpName.TRANSFER, method=sub_m, args=(sc.Val(val=v(1)),), outs=(v(6),)),
        sc.Op(
            id=o(3),
            op=sc.OpName.CONTRACT,
            method=main_m,
            args=(sc.Val(val=v(5)), sc.Val(val=v(1)), sc.Val(val=v(6))),
            outs=(v(7),),
        ),
        sc.Op(
            id=o(4),
            op=sc.OpName.TRANSFER,
            method=tdma_m,
            args=(sc.Val(val=v(3)), sc.Idx(index=sc.Loop(var="t")), sc.Val(val=v(7))),
            outs=(v(8),),
            aliases=((0, 0),),
        ),
    )
    fold = sc.Fold(
        axis="Row",
        tile=128,
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        var="t",
        carries=(sc.Carry(init=v(2), param=v(3), result=v(8), out=v(9)),),
        body=loop_body,
    )
    sched = sc.ScheduleIr(
        family="synthetic",
        chips=1,
        inputs=(v(0), v(1), v(2)),
        outputs=(v(9),),
        values=values,
        body=(fold,),
    )
    s5 = work.Ve("op:5", 128 * 4096, 8, ComputeUnit.SUB)
    s0 = work.Sram("op:0", 65536, 8, False, 512)
    s1 = work.Sram("op:1", 65536, 8, False, 512, slice_bytes=16384, unit=ComputeUnit.SUB)
    s2 = work.Sram("op:2", 524288, 8, False, 512, slice_bytes=1024, unit=ComputeUnit.SUB)
    d3 = work.Dpe("op:3", 128 * 4096 * 4096, mp.Scalar.F8E4M3, ComputeUnit.MAIN)
    h4 = work.Hbm("op:4", 1048576, 256, work.HbmDirection.WRITE, work.Engine.TDMA)
    visa = VisaIr(
        "synthetic",
        1,
        {
            o(5): OpWork(items=(s5,)),
            o(0): OpWork(items=(s0,)),
            o(1): OpWork(items=(s1,)),
            o(2): OpWork(items=(s2,)),
            o(3): OpWork(items=(d3,)),
            o(4): OpWork(items=(h4,)),
        },
    )
    assert isinstance(sched.check(), Ok)
    return sched, visa


def test_reduce_tile_discovers_trf_blocked_span() -> None:
    """Auto-discovers the legal reduce-axis `Tile` span bringing `96 KiB` weights `<= 32 KiB`."""
    sched, visa = build_trf_blocked_span_fixture()
    machine = Machine()

    props = discover_reduce_tiles(sched, visa, machine)
    assert len(props) == 1
    prop = props[0]
    assert prop.axis == "Mid"
    assert prop.factor == 4096
    assert prop.span == (sc.OpId(2), sc.OpId(3), sc.OpId(4), sc.OpId(5), sc.OpId(6))
    assert prop.oversized_vals == (sc.ValId(1), sc.ValId(2))
    assert prop.max_chunk_bytes == machine.chip.cluster.pe.sram.trf // 2

    nests = loop_nests(sched, visa, machine).items
    assert any(
        len(d.steps) == 1
        and isinstance(r := d.steps[0], rw.Tile)
        and r.axis == "Mid"
        and r.factor == 4096
        and r.span == prop.span
        for d in nests
    )

    env = Envelope((AxisRange("RowTile", range(64, 65)),))
    res = solve_region(sched, visa, env, machine, Duration(3_000_000))
    assert isinstance(res, RegionSolved)
    leaf = LeafProof(env, res.derivation, res.solution, res.corner_targets)
    cert = Certificate(leaf, res.dual_lower, res.primal_upper, res.pruned)
    rb = RegretBound(res.dual_lower, res.primal_upper)
    outcome = (
        Optimal(res.schedule, res.primal_upper, cert)
        if res.optimal
        else Bounded(res.schedule, rb, cert)
    )
    assert isinstance(certify(outcome, sched, visa, env, machine), Ok)


def test_relayout_source_rewire_enforces_dominance_and_ssa() -> None:
    """`Relayout(..., source=...)` rewires 1-value `Transfer` iff `source` dominates it."""
    sched, _ = build_sym_scale_fixture()
    machine = Machine()
    v5 = sched.values[sc.ValId(5)]
    assert isinstance(v5, sc.Scaled) and isinstance(v5.scale, sc.Vrf)

    ok_res = rw.apply(sched, rw.Relayout(sc.ValId(6), v5.scale, source=sc.ValId(5)), machine)
    assert isinstance(ok_res, Ok)
    assert isinstance(ok_res.value.check(), Ok)
    sc_op = next(op for op in collect_ops(ok_res.value.body) if op.id == sc.OpId(2))
    assert sc_op.args == (sc.Val(val=sc.ValId(5)),)

    bad_res = rw.apply(sched, rw.Relayout(sc.ValId(6), v5.scale, source=sc.ValId(7)), machine)
    assert isinstance(bad_res, Err)
    assert bad_res.error.rule == "Relayout"


def test_sym_scale_direct_and_switch_lock_and_lower() -> None:
    """Symmetric VRF-scale rewire locks `(sc_op, Contract)` and lowers Direct and Switch cleanly."""
    sched, visa = build_sym_scale_fixture()
    machine = Machine()
    shape = Shape((("Row", 256), ("RowTile", 128)))
    ops_by_id = {op.id: op for op in collect_ops(sched.body)}

    pairs = find_scale_pairs(sched)
    assert len(pairs) == 1
    assert pairs[0].scale_op == sc.OpId(2)
    assert pairs[0].contract_op == sc.OpId(3)

    c_choices = role_choices(ops_by_id[sc.OpId(3)], sched, visa, shape, machine)
    s_choices = scale_rewire_choices(ops_by_id[sc.OpId(2)], sched, visa, shape, machine)
    assert len(c_choices) >= 2
    assert len(s_choices) == len(c_choices)
    for cc in c_choices:
        assert not any(getattr(it, "unit", None) is ComputeUnit.SUB for it in (cc.work or ()))
    for sc_c in s_choices:
        assert sc_c.source == sc.ValId(5)
        assert isinstance(sc_c.out_layout, sc.Vrf)
        assert sc_c.work is not None
        assert all(getattr(it, "unit", None) is ComputeUnit.SUB for it in sc_c.work)

    env = Envelope((AxisRange("Row", range(256, 257)),))
    prog = build_program(sched, visa, env, machine)
    assert all(not key[3] for key in prog.parameters.op_costs[sc.OpId(2)] if key[1] > 0)

    def has_fetch_sw(items: tuple[work.Item, ...] | None) -> bool:
        return any(
            isinstance(it, work.Switch) or (isinstance(it, work.Dpe) and it.fetch is not None)
            for it in (items or ())
        )

    c_layouts = prog.variables.tensor.layouts[sc.OpId(3)]
    wt_direct_lu = next(
        i
        for i, lc in enumerate(c_layouts)
        if i > 0
        and isinstance(wt := lc.in_layouts.get(sc.ValId(1)), sc.Scaled)
        and isinstance(wt.data, sc.Trf)
        and not has_fetch_sw(lc.work)
    )
    wt_switch_lu = next(
        i
        for i, lc in enumerate(c_layouts)
        if i > 0
        and isinstance(wt := lc.in_layouts.get(sc.ValId(1)), sc.Scaled)
        and isinstance(wt.data, sc.Trf)
        and has_fetch_sw(lc.work)
    )

    for target_lu, expect_kind in ((wt_direct_lu, "Direct"), (wt_switch_lu, "Switch")):
        new_costs = dict(prog.parameters.op_costs)
        new_costs[sc.OpId(3)] = {
            k: v for k, v in new_costs[sc.OpId(3)].items() if k[1] == target_lu and k[0] == 128
        }
        forced = replace(prog, parameters=replace(prog.parameters, op_costs=new_costs))
        sol_res = csp.solve_program(forced, budget=3.0)
        assert isinstance(sol_res, csp.Optimal | csp.Bounded)
        assert not sol_res.solution.sequence.hoists.get(2, False)

        deriv_res = lower_derivation(sched, forced, sol_res.solution, machine, {"Row": 256})
        assert isinstance(deriv_res, Ok)
        final_sched = deriv_res.value.value
        assert isinstance(final_sched.check(), Ok)
        final_ops = collect_ops(final_sched.body)
        prod_by = {v: op for op in final_ops for v in op.outs}
        cop = next(op for op in final_ops if op.id == sc.OpId(3))
        vargs = [a.val for a in cop.args if isinstance(a, sc.Val)]
        assert len(vargs) == 3
        assert cop.method.kind == expect_kind
        sc_op = prod_by[vargs[2]]
        assert sc_op.method.kind == expect_kind
        assert isinstance(sc_op.method, mt.DirectMethod | mt.SwitchMethod)
        assert sc_op.method.tu is ComputeUnit.SUB
        assert [a.val for a in sc_op.args if isinstance(a, sc.Val)] == [vargs[0]]
        assert "Contract::<" in emit_rust(final_sched)


def test_scaled_ppn_dma_tail_and_certify_combined() -> None:
    """`Scaled` separate `data`+`scale` PPN, 8 B DM DMA tail law, and `certify()` compose."""
    sched, visa = build_sym_scale_fixture()
    machine = Machine()
    shape = Shape((("Row", 256), ("RowTile", 128)))
    v4 = sched.values[sc.ValId(4)]
    assert isinstance(v4, sc.Scaled) and isinstance(v4.data, sc.Dm) and isinstance(v4.scale, sc.Dm)

    comp = Compiler()
    ppn_b, ppn_u = comp.ppn_bytes(machine), comp.dm_ppn_subunits
    eff = {**v4.axis_sizes(), **dict(shape.axes)}
    expected_ppn = ppn_subunits(v4.data.per_chip_size(eff), ppn_b, ppn_u) + ppn_subunits(
        v4.scale.per_chip_size(eff), ppn_b, ppn_u
    )
    assert output_ppn(v4, eff, ppn_b, ppn_u) == expected_ppn

    # 4 B f32 interleaved tail (Stride(RowTile, 4) vs Symbol(RowTile)) violates 8 B SRAM DMA law.
    b1, b2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    s_row = mp.Symbol(symbol="RowTile", size=128)
    s_col = mp.Symbol(symbol="Col", size=32)
    src_dm = sc.Dm(
        scalar=mp.Scalar.F32,
        chip=b1,
        cluster=b2,
        slice=mp.Pair(left=mp.Broadcast(size=4), right=s_col),
        element=s_row,
    )
    bad_dst = sc.Dm(
        scalar=mp.Scalar.F32,
        chip=b1,
        cluster=b2,
        slice=mp.Pair(left=mp.Modulo(inner=s_row, modulo=4), right=s_col),
        element=mp.Stride(inner=s_row, stride=4),
    )
    assert transfer_alternatives(src_dm, bad_dst, shape, machine).items == ()

    env = Envelope((AxisRange("Row", range(256, 257)),))
    res = solve_region(sched, visa, env, machine, Duration(3_000_000))
    assert isinstance(res, RegionSolved)
    leaf = LeafProof(env, res.derivation, res.solution, res.corner_targets)
    cert = Certificate(leaf, res.dual_lower, res.primal_upper, res.pruned)
    rb = RegretBound(res.dual_lower, res.primal_upper)
    outcome = (
        Optimal(res.schedule, res.primal_upper, cert)
        if res.optimal
        else Bounded(res.schedule, rb, cert)
    )
    assert isinstance(certify(outcome, sched, visa, env, machine), Ok)
