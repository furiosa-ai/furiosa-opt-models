"""Wave R3-C3 closure tests: Astra P0, L1/L2/L3 compile legality, Direct<Sub>, PagedAttend, A23b."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search import Bounded, Optimal, ProvenInfeasible, certify, solve
from furiosa_opt_scheduler.search.certificate import Target
from furiosa_opt_scheduler.search.certify_bind import verify_replayed_route
from furiosa_opt_scheduler.search.program.build import build_program
from furiosa_opt_scheduler.search.program.law import Precedence, ResourceId, ShiftScope
from furiosa_opt_scheduler.search.program.model import BuildConfig
from furiosa_opt_scheduler.search.program.price import TilePriceCtx, output_memory, price_op
from furiosa_opt_scheduler.search.space import method as method_sp
from furiosa_opt_scheduler.search.space import operand as opd
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.sharding import slice_factor_choices
from furiosa_opt_scheduler.search.space.transfer import transfer_alternatives


def test_astra_p0_indexed_switch_domain_and_scale_mismatch_and_dup_val() -> None:
    """Rejects out-of-domain Loop offset, Layer2/Layer1 scale mismatch, and duplicate Val args."""
    mach, comp = Machine(), Compiler.rngd()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    outer = mp.Symbol(symbol="O", size=64)
    a2, b2 = mp.Symbol(symbol="A", size=2), mp.Symbol(symbol="B", size=2)
    lay2, lay1 = mp.Symbol(symbol="Layer", size=2), mp.Symbol(symbol="Layer", size=1)
    p32, q8 = mp.Symbol(symbol="P", size=32), mp.Symbol(symbol="Q", size=8)
    src_sl = mp.Pair(left=outer, right=mp.Pair(left=a2, right=b2))
    dst_sl = mp.Pair(left=outer, right=mp.Pair(left=b2, right=a2))
    sw_cfg = mt.InterTranspose(slice1=2, slice0=2, time0=1)

    def run_case(
        d_lay: mp.Symbol, s_lay: mp.Symbol, loop_off: int, dup_val: bool = False
    ) -> tuple[object, sc.Violation | None]:
        s_data = sc.Dm(
            scalar=mp.Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=src_sl,
            element=mp.Pair(left=d_lay, right=p32),
        )
        s_scale = sc.Dm(
            scalar=mp.Scalar.F32,
            chip=one,
            cluster=cl2,
            slice=src_sl,
            element=mp.Pair(left=s_lay, right=q8),
        )
        s_dm = sc.Scaled(data=s_data, scale=s_scale, format=sc.ScaleFormat.FP8_BLOCK)
        d_dm = sc.Scaled(
            data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=dst_sl, element=p32),
            scale=sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=dst_sl, element=q8),
            format=sc.ScaleFormat.FP8_BLOCK,
        )
        args: tuple[sc.Arg, ...] = (
            (sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="l")))
            if dup_val
            else (sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="l", off=loop_off)))
        )
        op_sw = sc.Op(
            id=sc.OpId(0),
            op=sc.OpName.TRANSFER,
            method=mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=sw_cfg),
            args=args,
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
            family="sw_idx_p0",
            chips=1,
            inputs=(sc.ValId(0), sc.ValId(2)),
            outputs=(sc.ValId(4),),
            values={
                sc.ValId(0): s_dm,
                sc.ValId(1): d_dm,
                sc.ValId(2): d_dm,
                sc.ValId(3): d_dm,
                sc.ValId(4): d_dm,
            },
            body=(fold,),
        )
        assert isinstance(ir_sw.check(), Ok)
        visa = VisaIr(function="sw_idx_p0", chips=1, ops={})
        env = Envelope((AxisRange("Layer", range(2, 3)),))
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

    # Positive control: Layer2/Layer2, Loop("l", 0)
    res_ok, vr_ok = run_case(lay2, lay2, 0)
    assert isinstance(res_ok, Optimal | Bounded)
    assert vr_ok is None

    # Astra P0 #1: Loop("l", 2) requests [2, 3] from Layer2
    res_oob, vr_oob = run_case(lay2, lay2, 2)
    assert isinstance(res_oob, ProvenInfeasible)
    assert vr_oob is not None

    # Astra P0 #2: Layer2 data with Layer1 scale
    res_mis, vr_mis = run_case(lay2, lay1, 0)
    assert isinstance(res_mis, ProvenInfeasible)
    assert vr_mis is not None

    # Astra P0 #3: duplicate Val arguments on Switch
    res_dup, vr_dup = run_case(lay2, lay2, 0, dup_val=True)
    assert isinstance(res_dup, ProvenInfeasible)
    assert vr_dup is not None


def test_l1_normalize_rejects_three_way_width_split_and_gates_sub_cluster() -> None:
    """Rejects 3-way Head split on Normalize and restricts inter_sub Normalize to Main."""
    mach = Machine()
    one = mp.Broadcast(size=1)
    heads = mp.Symbol(symbol="Heads", size=8)
    head = mp.Symbol(symbol="Head", size=128)
    rt = mp.Symbol(symbol="RowTile", size=128)
    cl = mp.Stride(inner=heads, stride=4)

    # Illegal 3-way non-contiguous Head split (exact E0277 reproduction).
    bad_sl = mp.Pair(
        left=mp.Modulo(inner=mp.Stride(inner=head, stride=8), modulo=2),
        right=mp.Pair(
            left=mp.Modulo(inner=heads, modulo=4),
            right=mp.Padding(inner=mp.Stride(inner=rt, stride=8), padding=32),
        ),
    )
    bad_x = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl,
        slice=bad_sl,
        element=mp.Pair(
            left=mp.Modulo(inner=rt, modulo=8),
            right=mp.Pair(
                left=mp.Stride(inner=head, stride=16),
                right=mp.Modulo(inner=head, modulo=8),
            ),
        ),
    )
    bad_g = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl,
        slice=bad_sl,
        element=mp.Pair(
            left=mp.Stride(inner=head, stride=16),
            right=mp.Modulo(inner=head, modulo=8),
        ),
    )
    op_n = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.NORMALIZE,
        params=(sc.AxisParam(axis=head), sc.IntParam(value=897988541)),
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    assert opd.normalize_layout_mode(op_n, bad_x, bad_g) is None
    bad_ir = sc.ScheduleIr(
        family="bad_norm",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): bad_x, sc.ValId(1): bad_g, sc.ValId(2): bad_x},
        body=(op_n,),
    )
    visa = VisaIr(
        function="bad_norm",
        chips=1,
        ops={
            sc.OpId(0): OpWork((work.Ve("op:0", 65536, 1, work.ComputeUnit.MAIN, slice_ops=512),))
        },
    )
    bad_lc = opd.LayoutChoice(MappingProxyType({sc.ValId(0): bad_x, sc.ValId(1): bad_g}), bad_x)
    assert method_sp.legal_methods(op_n, bad_lc, visa, mach).items == ()
    assert verify_replayed_route(op_n, bad_ir, mach) is not None

    # slice_factor_choices on valid intra-slice Normalize never splits Head!
    good_sl = mp.Pair(
        left=mp.Padding(inner=mp.Broadcast(size=1), padding=2),
        right=mp.Pair(
            left=mp.Modulo(inner=heads, modulo=4),
            right=mp.Padding(inner=mp.Stride(inner=rt, stride=8), padding=32),
        ),
    )
    good_x = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl,
        slice=good_sl,
        element=mp.Pair(left=mp.Modulo(inner=rt, modulo=8), right=head),
    )
    good_g = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=cl, slice=good_sl, element=head)
    good_ir = sc.ScheduleIr(
        family="good_norm",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): good_x, sc.ValId(1): good_g, sc.ValId(2): good_x},
        body=(op_n,),
    )
    sf = slice_factor_choices(op_n, good_ir, visa, Shape((("Row", 1024),)), mach)
    for c in sf:
        cx = c.in_layouts[sc.ValId(0)]
        cg = c.in_layouts[sc.ValId(1)]
        assert opd.normalize_layout_mode(op_n, cx, cg) is not None

    # Sub-cluster inter-slice Normalize allows Main ONLY (rejects Direct<Sub>).
    sub_sl = mp.Pair(left=mp.Modulo(inner=heads, modulo=4), right=mp.Stride(inner=head, stride=16))
    sub_x = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl,
        slice=sub_sl,
        element=mp.Pair(left=rt, right=mp.Modulo(inner=head, modulo=16)),
    )
    sub_g = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl,
        slice=sub_sl,
        element=mp.Modulo(inner=head, modulo=16),
    )
    assert opd.normalize_layout_mode(op_n, sub_x, sub_g) == "inter_sub"
    sub_lc = opd.LayoutChoice(MappingProxyType({sc.ValId(0): sub_x, sc.ValId(1): sub_g}), sub_x)
    assert method_sp.legal_methods(op_n, sub_lc, visa, mach).items == (
        mt.DirectMethod(tu=work.ComputeUnit.MAIN),
    )
    op_n_sub = op_n.model_copy(update={"method": mt.DirectMethod(tu=work.ComputeUnit.SUB)})
    sub_ir = good_ir.model_copy(
        update={
            "values": {sc.ValId(0): sub_x, sc.ValId(1): sub_g, sc.ValId(2): sub_x},
            "body": (op_n_sub,),
        }
    )
    assert verify_replayed_route(op_n_sub, sub_ir, mach) is not None


def test_l2_slice_padded_scratch_ppn_and_fission_weight_sink_and_pre_fold_barrier() -> None:
    """Counts `1 # k` padded scratch in DM_PPN, sinks F2-only loads on Fission, bars pre-Fold."""
    mach, comp = Machine(), Compiler.rngd()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    rt64 = mp.Symbol(symbol="RowTile", size=64)
    inter = mp.Symbol(symbol="Intermediate", size=12288)
    sl_pad = mp.Pair(
        left=mp.Symbol(symbol="OutGroups", size=8),
        right=mp.Pair(
            left=mp.Stride(inner=mp.Modulo(inner=inter, modulo=768), stride=384),
            right=mp.Pair(
                left=mp.Padding(inner=mp.Broadcast(size=1), padding=2),
                right=mp.Stride(inner=mp.Modulo(inner=inter, modulo=128), stride=16),
            ),
        ),
    )
    el_out = mp.Pair(
        left=rt64,
        right=mp.Pair(
            left=mp.Stride(inner=mp.Modulo(inner=inter, modulo=384), stride=128),
            right=mp.Modulo(inner=inter, modulo=16),
        ),
    )
    dm_pad = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=cl2, slice=sl_pad, element=el_out)
    op_swi = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.SWIGLU,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    visa_swi = VisaIr(
        function="swi",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                items=(work.Ve("op:0", 786432, 0, work.ComputeUnit.MAIN, slice_ops=3072),),
                scratch=work.Memory(dm=1_572_864, slice_dm=6_144),
            )
        },
    )
    lc = opd.LayoutChoice(MappingProxyType({sc.ValId(0): dm_pad, sc.ValId(1): dm_pad}), dm_pad)
    cost256 = price_op(
        op_swi,
        lc,
        op_swi.method,
        visa_swi,
        TilePriceCtx(256, 64, "RowTile", 4, Shape((("Row", 1024),)), mach, comp),
    )
    # 6144 * 4 = 24576 B/slice -> 24576 * 512 = 12,582,912 B chip-wide (2 PPN subunits).
    assert cost256.scratch.slice_dm == 24_576
    assert cost256.scratch.dm == 12_582_912

    # Fission sinks pure second-half-only weight op between F1 and F2, and pre-Fold barrier holds.
    hbm_w = sc.Hbm(scalar=mp.Scalar.BF16, chip=one, element=mp.Symbol(symbol="W", size=4096))
    dm_w = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Stride(inner=mp.Symbol(symbol="W", size=4096), stride=16),
        element=mp.Modulo(inner=mp.Symbol(symbol="W", size=4096), modulo=16),
    )
    op_w1 = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(2),),
    )
    op_w2 = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(1)),),
        outs=(sc.ValId(3),),
    )
    op_f1 = sc.Op(
        id=sc.OpId(2),
        op="OpA",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(2)), sc.Idx(index=sc.Loop(var="r"))),
        outs=(sc.ValId(4),),
    )
    op_f2 = sc.Op(
        id=sc.OpId(3),
        op="OpB",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(3)), sc.Idx(index=sc.Loop(var="r"))),
        outs=(sc.ValId(5),),
    )
    ir_fis = sc.ScheduleIr(
        family="fis_sink",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(4), sc.ValId(5)),
        values={
            sc.ValId(0): hbm_w,
            sc.ValId(1): hbm_w,
            sc.ValId(2): dm_w,
            sc.ValId(3): dm_w,
            sc.ValId(4): dm_w,
            sc.ValId(5): dm_w,
        },
        body=(
            op_w1,
            op_w2,
            sc.Fold(
                axis="Row",
                tile=64,
                start=sc.Start(axis="Row"),
                end=sc.End(axis="Row"),
                var="r",
                body=(op_f1, op_f2),
            ),
        ),
    )
    fis_res = rw.apply(ir_fis, rw.Fission(axis="Row", cut=1), mach)
    assert isinstance(fis_res, Ok)
    # op_w2 sunk between Fold1 and Fold2: [op_w1, Fold1, op_w2, Fold2]
    assert len(fis_res.value.body) == 4
    assert isinstance(fis_res.value.body[0], sc.Op) and fis_res.value.body[0].id == sc.OpId(0)
    assert isinstance(fis_res.value.body[1], sc.Fold)
    assert isinstance(fis_res.value.body[2], sc.Op) and fis_res.value.body[2].id == sc.OpId(1)
    assert isinstance(fis_res.value.body[3], sc.Fold)

    # Pre-Fold op_w1 has ShiftScope.PRODUCER barrier to Fold1 ops in Program.
    visa_f = VisaIr(function="fis_sink", chips=1, ops={})
    prog_f = build_program(
        fis_res.value,
        visa_f,
        Envelope((AxisRange("Row", range(128, 129)),)),
        mach,
        BuildConfig(compiler=comp),
    )
    assert any(
        isinstance(c, Precedence)
        and c.producer == 0
        and c.consumer == 3
        and c.barrier
        and c.scope is ShiftScope.PRODUCER
        for c in prog_f.constraints
    )


def test_l3_trf_half_bank_quantum_rejects_three_concurrent_trf_tensors() -> None:
    """TRF allocates in 32 KiB half-bank quanta: 32 + 16 + 16 KiB = 3 half-banks > 64 KiB."""
    mach, comp = Machine(), Compiler.rngd()
    trf_half = mach.chip.cluster.pe.sram.trf // 2
    assert trf_half == 32_768
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    sl = mp.Broadcast(size=256)
    lane = mp.Symbol(symbol="L", size=8)
    trf_16k = sc.Trf(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=sl,
        lane=lane,
        element=mp.Symbol(symbol="E16", size=2048),
    )
    trf_32k = sc.Trf(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=sl,
        lane=lane,
        element=mp.Symbol(symbol="E32", size=4096),
    )
    assert trf_16k.slice_size() == 16_384
    assert output_memory(trf_16k, {}, trf_half=trf_half).trf == 32_768
    assert output_memory(trf_32k, {}, trf_half=trf_half).trf == 32_768
    # 3 live TRF tensors (32 + 16 + 16 KiB raw) require 96 KiB > 64 KiB physical TRF.
    assert (
        output_memory(trf_32k, {}, trf_half=trf_half).trf
        + output_memory(trf_16k, {}, trf_half=trf_half).trf
        + output_memory(trf_16k, {}, trf_half=trf_half).trf
        == 98_304
        > mach.chip.cluster.pe.sram.trf
    )
    # 2 live TRF tensors (ping-pong) fit exactly in 64 KiB.
    assert (
        output_memory(trf_32k, {}, trf_half=trf_half).trf
        + output_memory(trf_16k, {}, trf_half=trf_half).trf
        == 65_536
        <= mach.chip.cluster.pe.sram.trf
    )
    _ = comp


def test_direct_sub_offload_quantize_swiglu_and_normalize_emit_verbatim_rust() -> None:
    """Wires Direct<Sub> for Quantize, SwiGlu, and intra/full-cluster Normalize."""
    mach = Machine()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    rt = mp.Symbol(symbol="RowTile", size=64)
    hid = mp.Symbol(symbol="Hidden", size=4096)
    sl_hid = mp.Stride(inner=hid, stride=16)
    dm_x = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl_hid,
        element=mp.Pair(left=rt, right=mp.Modulo(inner=hid, modulo=16)),
    )
    dm_g = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl_hid,
        element=mp.Modulo(inner=hid, modulo=16),
    )
    dm_q = sc.Scaled(
        data=sc.Dm(
            scalar=mp.Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=sl_hid,
            element=mp.Pair(left=rt, right=mp.Modulo(inner=hid, modulo=16)),
        ),
        scale=sc.Dm(
            scalar=mp.Scalar.F32,
            chip=one,
            cluster=cl2,
            slice=sl_hid,
            element=rt,
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    op_norm = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.NORMALIZE,
        params=(sc.AxisParam(axis=hid), sc.IntParam(value=897988541)),
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    op_swi = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.SWIGLU,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(2))),
        outs=(sc.ValId(3),),
    )
    op_q = sc.Op(
        id=sc.OpId(2),
        op=sc.OpName.TRANSFER,
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(3)),),
        outs=(sc.ValId(4),),
    )
    visa = VisaIr(
        function="sub_ops",
        chips=1,
        ops={
            sc.OpId(0): OpWork((work.Ve("op:0", 262144, 1, work.ComputeUnit.MAIN, slice_ops=512),)),
            sc.OpId(1): OpWork((work.Ve("op:1", 262144, 0, work.ComputeUnit.MAIN, slice_ops=512),)),
            sc.OpId(2): OpWork((work.Ve("op:2", 262144, 1, work.ComputeUnit.MAIN, slice_ops=512),)),
        },
    )
    sub_m = mt.DirectMethod(tu=work.ComputeUnit.SUB)
    assert (
        sub_m
        in method_sp.legal_methods(
            op_norm,
            opd.LayoutChoice(MappingProxyType({sc.ValId(0): dm_x, sc.ValId(1): dm_g}), dm_x),
            visa,
            mach,
        ).items
    )
    assert (
        sub_m
        in method_sp.legal_methods(
            op_swi,
            opd.LayoutChoice(MappingProxyType({sc.ValId(2): dm_x}), dm_x),
            visa,
            mach,
        ).items
    )
    assert (
        sub_m
        in method_sp.legal_methods(
            op_q,
            opd.LayoutChoice(MappingProxyType({sc.ValId(3): dm_x}), dm_q),
            visa,
            mach,
        ).items
    )

    ir_sub = sc.ScheduleIr(
        family="sub_ops",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(4),),
        values={
            sc.ValId(0): dm_x,
            sc.ValId(1): dm_g,
            sc.ValId(2): dm_x,
            sc.ValId(3): dm_x,
            sc.ValId(4): dm_q,
        },
        body=(
            op_norm.model_copy(update={"method": sub_m}),
            op_swi.model_copy(update={"method": sub_m}),
            op_q.model_copy(update={"method": sub_m}),
        ),
    )
    assert isinstance(ir_sub.check(), Ok)
    for op_s in ir_sub.body:
        assert isinstance(op_s, sc.Op)
        assert verify_replayed_route(op_s, ir_sub, mach) is None
    rust = emit_rust(ir_sub)
    assert "Normalize::<Hidden, 897988541, Direct<Sub>>::default()" in rust
    assert "SwiGlu::<Direct<Sub>>::default()" in rust
    assert "Transfer::<mapping::V4Scaled, Direct<Sub>>::new()" in rust


def test_a23b_transpose_and_custom_broadcast_exact_law_and_sub_preference() -> None:
    """A23b: `cycles = 2 * (elem_bytes / 32) * ring_size` on CustomBroadcast & Transpose."""
    mach, comp = Machine(), Compiler.rngd()
    # CustomBroadcast: 8192 B/slice = 256 flits, ring_size=64 -> 2*256*64 / 2GHz = 16.384 us + oh.
    cb = work.Switch("cb", 8192 * 64, 64, "CustomBroadcast", slice_bytes=8192)
    cb_iv = duration(cb, MemoryContention.UNCONTENDED, mach, comp)
    assert cb_iv.lower.microseconds == pytest.approx(16.384 + 0.121, rel=0.005)
    assert cb_iv.midpoint.microseconds == pytest.approx(16.768, rel=0.01)

    # Transpose(slice1=8, slice0=32): 2048 B/slice = 64 flits, ring=256 -> 16.384 us + 0.9 us.
    tr_sub = work.Switch(
        "tr_s", 2048 * 512, 256, "Transpose", 32, 2048, work.ComputeUnit.SUB, slice1=8
    )
    tr_main = work.Switch(
        "tr_m", 2048 * 512, 256, "Transpose", 32, 2048, work.ComputeUnit.MAIN, slice1=8
    )
    tr_sub_iv = duration(tr_sub, MemoryContention.UNCONTENDED, mach, comp)
    tr_main_iv = duration(tr_main, MemoryContention.UNCONTENDED, mach, comp)
    assert tr_sub_iv.lower.microseconds == pytest.approx(16.384 + 0.8, rel=0.005)
    assert tr_sub_iv.midpoint.microseconds == pytest.approx(
        tr_main_iv.midpoint.microseconds, rel=1e-9
    )

    # transfer_alternatives prefers Switch<Sub> ahead of Switch<Main> for Transpose.
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    outer = mp.Symbol(symbol="O", size=32)
    a2, b4 = mp.Symbol(symbol="A", size=2), mp.Symbol(symbol="B", size=4)
    elem = mp.Symbol(symbol="E", size=32)
    src = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Pair(left=outer, right=mp.Pair(left=a2, right=b4)),
        element=elem,
    )
    dst = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Pair(left=outer, right=mp.Pair(left=b4, right=a2)),
        element=elem,
    )
    alts = transfer_alternatives(src, dst, Shape(()), mach).items
    sw_alts = [p for p in alts if p.switch is not None]
    assert sw_alts and sw_alts[0].unit is work.ComputeUnit.SUB

    # PagedAttend-like op with Cache-scaled Hbm DMA reserves ResourceId.TDMA.
    hbm_io = sc.Hbm(scalar=mp.Scalar.BF16, chip=one, element=mp.Symbol(symbol="RowCap", size=1024))
    pa_op = sc.Op(
        id=sc.OpId(0),
        op="PagedAttend",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    pa_visa = VisaIr(
        function="pa",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                items=(
                    work.Hbm(
                        "op:0",
                        4_194_304,
                        65_536,
                        work.HbmDirection.GATHER,
                        work.Engine.TDMA,
                        2,
                        2,
                        64,
                        requests=64,
                        axes=("Cache", "Head"),
                    ),
                    work.Dpe("op:0", 67_108_864, mp.Scalar.BF16, work.ComputeUnit.MAIN),
                ),
                axes={"Keys1024": 1024},
            )
        },
    )
    pa_cost = price_op(
        pa_op,
        opd.LayoutChoice(MappingProxyType({sc.ValId(0): hbm_io}), hbm_io),
        pa_op.method,
        pa_visa,
        TilePriceCtx(0, 0, "", 1, Shape((("Row", 32), ("Context", 4096))), mach, comp),
    )
    assert ResourceId.TDMA in pa_cost.engines
    assert ResourceId.HBM_BUS in pa_cost.engines
    assert ResourceId.MAIN in pa_cost.engines
    assert pa_cost.duration.midpoint.microseconds > 0.0
    _ = certify
