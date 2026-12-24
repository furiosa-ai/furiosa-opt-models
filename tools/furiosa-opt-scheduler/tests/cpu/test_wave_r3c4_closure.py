"""Wave R3-C4a closure tests: Astra Count P0, F1/F3/DF-2, Sub pricing, A29 interleaving."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.visa.control import Input, Launch
from furiosa_opt_scheduler.ir.visa.ir import VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search import Bounded, Optimal, ProvenInfeasible, certify, solve
from furiosa_opt_scheduler.search.certificate import Target
from furiosa_opt_scheduler.search.certify_bind import verify_replayed_route
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope


def test_astra_r3c3_p0_scalar_count_inclusive_upper_bound() -> None:
    """Rejects scalar Count(upper=2, off=0) against Layer2; accepts upper=1 control."""
    mach, comp = Machine(), Compiler.rngd()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    outer = mp.Symbol(symbol="O", size=64)
    a2, b2 = mp.Symbol(symbol="A", size=2), mp.Symbol(symbol="B", size=2)
    lay2 = mp.Symbol(symbol="Layer", size=2)
    p32, q8 = mp.Symbol(symbol="P", size=32), mp.Symbol(symbol="Q", size=8)
    src_sl = mp.Pair(left=outer, right=mp.Pair(left=a2, right=b2))
    dst_sl = mp.Pair(left=outer, right=mp.Pair(left=b2, right=a2))
    sw_cfg = mt.InterTranspose(slice1=2, slice0=2, time0=1)

    def run_count_case(upper: int) -> tuple[object, sc.Violation | None]:
        s_data = sc.Dm(
            scalar=mp.Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=src_sl,
            element=mp.Pair(left=lay2, right=p32),
        )
        s_scale = sc.Dm(
            scalar=mp.Scalar.F32,
            chip=one,
            cluster=cl2,
            slice=src_sl,
            element=mp.Pair(left=lay2, right=q8),
        )
        s_dm = sc.Scaled(data=s_data, scale=s_scale, format=sc.ScaleFormat.FP8_BLOCK)
        d_dm = sc.Scaled(
            data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=dst_sl, element=p32),
            scale=sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=dst_sl, element=q8),
            format=sc.ScaleFormat.FP8_BLOCK,
        )
        cnt_hbm = sc.Hbm(scalar=mp.Scalar.I32, chip=one, element=one)
        op_sw = sc.Op(
            id=sc.OpId(0),
            op=sc.OpName.TRANSFER,
            method=mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=sw_cfg),
            args=(
                sc.Val(val=sc.ValId(0)),
                sc.Idx(
                    index=sc.Count(
                        value=sc.ValId(5),
                        projection=sc.ElementProjection(index=0),
                        upper=upper,
                        off=0,
                    )
                ),
            ),
            outs=(sc.ValId(1),),
        )
        carry = sc.Carry(init=sc.ValId(2), param=sc.ValId(3), result=sc.ValId(1), out=sc.ValId(4))
        fold = sc.Fold(
            var="l",
            axis="Layer",
            tile=None,
            start=sc.Start(axis="Layer"),
            end=sc.End(axis="Layer"),
            carries=(carry,),
            body=(op_sw,),
        )
        ir_sw = sc.ScheduleIr(
            family="sw_count_p0",
            chips=1,
            inputs=(sc.ValId(0), sc.ValId(2), sc.ValId(5)),
            outputs=(sc.ValId(4),),
            values={
                sc.ValId(0): s_dm,
                sc.ValId(1): d_dm,
                sc.ValId(2): d_dm,
                sc.ValId(3): d_dm,
                sc.ValId(4): d_dm,
                sc.ValId(5): cnt_hbm,
            },
            body=(fold,),
        )
        assert isinstance(ir_sw.check(), Ok)
        visa = VisaIr(function="sw_count_p0", chips=1, ops={})
        env = Envelope(
            (AxisRange("Layer", range(2, 3)),),
            launches=(((), Launch((Input(5, (upper,)),))),),
        )
        res = solve(ir_sw, visa, env, Target(mach, comp), Duration(500_000))
        if isinstance(res, Optimal | Bounded):
            assert isinstance(certify(res, ir_sw, visa, env, Target(mach, comp)), Ok)
            routed_op = next(
                st
                for f in res.schedule.body
                if isinstance(f, sc.Fold)
                for st in f.body
                if isinstance(st, sc.Op)
            )
            vr = verify_replayed_route(routed_op, res.schedule, mach, {"Layer": 2})
        else:
            vr = verify_replayed_route(op_sw, ir_sw, mach, {"Layer": 2})
        return res, vr

    # In-domain control: upper=1 -> scalar .end in [0, 1] inside Layer2 {0, 1}
    res_ok, vr_ok = run_count_case(1)
    assert isinstance(res_ok, Optimal | Bounded)
    assert vr_ok is None

    # Out-of-domain reproduction: upper=2 -> scalar .end = 2 outside Layer2 {0, 1}
    res_oob, vr_oob = run_count_case(2)
    assert isinstance(res_oob, ProvenInfeasible)
    assert vr_oob is not None


def test_f3_mapping_alias_dedup_and_f1_chipslice_import_and_df2_scalar_param() -> None:
    """Deduplicates identical mapping aliases, imports ChipSlice on reference, emits ScalarParam."""
    one = mp.Broadcast(size=1)
    dm = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=one, slice=one, element=one)
    ir = sc.ScheduleIr(
        family="dedup_test",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(3),),
        values={
            sc.ValId(0): dm,
            sc.ValId(1): dm,
            sc.ValId(2): dm,
            sc.ValId(3): dm,
        },
        body=(
            sc.Empty(out=sc.ValId(1)),
            sc.Op(
                id=sc.OpId(0),
                op=sc.OpName.ADD,
                params=(sc.ScalarParam(scalar=mp.Scalar.BF16),),
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
                outs=(sc.ValId(2),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op=sc.OpName.ADD,
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(1))),
                outs=(sc.ValId(3),),
            ),
        ),
    )
    assert isinstance(ir.check(), Ok)
    rs = emit_rust(ir)
    # Identical Dm layouts for v1, v2, v3 share one canonical alias in `pub mod mapping`.
    alias_lines = [ln for ln in rs.splitlines() if ln.strip().startswith("pub type ")]
    assert len(alias_lines) == 1, alias_lines
    assert "bf16" in rs
    assert "use crate::ops::method::ChipSlice;" not in rs
    ir_cs = ir.model_copy(
        update={
            "body": (
                sc.Empty(out=sc.ValId(1)),
                sc.Op(
                    id=sc.OpId(0),
                    op=sc.OpName.ADD,
                    params=(sc.AxisParam(axis=mp.Symbol(symbol="ChipSlice", size=2)),),
                    method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                    args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
                    outs=(sc.ValId(2),),
                ),
                sc.Op(
                    id=sc.OpId(1),
                    op=sc.OpName.ADD,
                    method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                    args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(1))),
                    outs=(sc.ValId(3),),
                ),
            )
        }
    )
    rs_cs = emit_rust(ir_cs)
    assert "use crate::ops::prelude::ClusterSwap;" in rs_cs
    assert "use crate::ops::method::ChipSlice;" in rs_cs
    rt = sc.ScheduleIr.model_validate_json(ir.model_dump_json())
    assert rt == ir


def test_sub_ve_overhead_scales_by_sub_ve_scale_at_small_rows() -> None:
    """Sub VE reduction/SFU overhead scales by `sub_ve_scale` so serial Sub is never mispriced."""
    mach, comp = Machine(), Compiler.rngd()
    ve_main = work.Ve(
        "norm",
        32 * 4096,
        1,
        work.ComputeUnit.MAIN,
        dtype=mp.Scalar.BF16,
        slice_ops=256,
        sfu_ops=1,
        reduce_stages=1,
        inter_slice=True,
    )
    ve_sub = work.Ve(
        "norm",
        32 * 4096,
        1,
        work.ComputeUnit.SUB,
        dtype=mp.Scalar.BF16,
        slice_ops=256,
        sfu_ops=1,
        reduce_stages=1,
        inter_slice=True,
    )
    d_main = duration(ve_main, MemoryContention.UNCONTENDED, mach, comp).midpoint.microseconds
    d_sub = duration(ve_sub, MemoryContention.UNCONTENDED, mach, comp).midpoint.microseconds
    assert d_sub / d_main == pytest.approx(comp.sub_ve_scale, rel=1e-9)


def test_reorder_ctrl_slot_places_pure_input_tdma_before_preceding_fold() -> None:
    """`Reorder.ctrl_slot` hoists an independent pure-input Tdma ahead of a preceding Fold."""
    one = mp.Broadcast(size=1)
    hbm = sc.Hbm(scalar=mp.Scalar.BF16, chip=one, element=mp.Symbol(symbol="Layer", size=2))
    dm = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=one, slice=one, element=one)
    inner_op = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(3)), sc.Val(val=sc.ValId(2))),
        outs=(sc.ValId(4),),
    )
    in_carry = sc.Carry(init=sc.ValId(2), param=sc.ValId(3), result=sc.ValId(4), out=sc.ValId(5))
    inner_fold = sc.Fold(
        var="t",
        axis="Row",
        tile=1,
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(in_carry,),
        body=(inner_op,),
    )
    op_a = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="l"))),
        outs=(sc.ValId(2),),
    )
    op_b = sc.Op(
        id=sc.OpId(2),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(1)), sc.Idx(index=sc.Loop(var="l"))),
        outs=(sc.ValId(6),),
    )
    op_c = sc.Op(
        id=sc.OpId(3),
        op=sc.OpName.ADD,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(5)), sc.Val(val=sc.ValId(6))),
        outs=(sc.ValId(7),),
    )
    out_carry = sc.Carry(init=sc.ValId(8), param=sc.ValId(9), result=sc.ValId(7), out=sc.ValId(10))
    outer_fold = sc.Fold(
        var="l",
        axis="Layer",
        tile=None,
        start=sc.Start(axis="Layer"),
        end=sc.End(axis="Layer"),
        carries=(out_carry,),
        body=(op_a, inner_fold, op_b, op_c),
    )
    ir = sc.ScheduleIr(
        family="ctrl_slot_test",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1), sc.ValId(8)),
        outputs=(sc.ValId(10),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): dm,
            sc.ValId(3): dm,
            sc.ValId(4): dm,
            sc.ValId(5): dm,
            sc.ValId(6): dm,
            sc.ValId(7): dm,
            sc.ValId(8): dm,
            sc.ValId(9): dm,
            sc.ValId(10): dm,
        },
        body=(outer_fold,),
    )
    assert isinstance(ir.check(), Ok)
    res = rw.apply(
        ir,
        rw.Reorder("Layer", (sc.OpId(0), sc.OpId(2), sc.OpId(3)), ((sc.OpId(2), 0),)),
        Machine(),
    )
    assert isinstance(res, Ok)
    f0 = res.value.body[0]
    assert isinstance(f0, sc.Fold)
    kinds = [
        type(st).__name__ if not isinstance(st, sc.Op) else f"op:{int(st.id)}" for st in f0.body
    ]
    assert kinds == ["op:0", "op:2", "Fold", "op:3"]
