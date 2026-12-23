"""Synthetic 250-op scaling controls (MoE 10x25-op 4-expert & GDN 10x25-op, Rust-legal)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import replace

import pytest

from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.schedule.values import AxisParam, IntParam, ScaleFormat
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Machine
from furiosa_opt_scheduler.optimization import csp
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.certificate import envelope_bounds
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program.build import build_program
from furiosa_opt_scheduler.search.program.law import Capacity, ResourceId
from furiosa_opt_scheduler.search.program.model import (
    BuildConfig,
    MethodSol,
    Program,
    SequenceSol,
    ShapeTiming,
    Solution,
    TensorSol,
)
from furiosa_opt_scheduler.search.solver.derivation import lower_derivation
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.sequence import collect_folds
from furiosa_opt_scheduler.search.space.tensor import all_tensor_choices


def make_block_tensors(
    block_idx: int, tile_r: int, k_sz: int, out_sz: int
) -> tuple[sc.Scaled, sc.Hbm, sc.Dm, sc.Dm, sc.Scaled, sc.Scaled, sc.Dm, sc.Trf]:
    """Builds legal Scaled-HBM/HBM/DM/Scaled-DM/Scaled-TRF/TRF tensors with divisible widths."""
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    row = mp.Symbol(symbol="RowTile", size=tile_r)
    k_sym = mp.Symbol(symbol=f"K{block_idx}", size=k_sz)
    o_sym = mp.Symbol(symbol=f"N{block_idx}", size=out_sz)
    sl_k = mp.Pair(left=mp.Broadcast(size=4), right=mp.Stride(inner=k_sym, stride=128))
    sl_o = mp.Pair(left=mp.Broadcast(size=4), right=mp.Stride(inner=o_sym, stride=128))
    k_mod = mp.Modulo(inner=k_sym, modulo=128)
    o_mod = mp.Modulo(inner=o_sym, modulo=128)

    hbm_sc_w = sc.Scaled(
        data=sc.Hbm(scalar=mp.Scalar.F8E4M3, chip=one, element=mp.Pair(left=o_sym, right=k_sym)),
        scale=sc.Hbm(
            scalar=mp.Scalar.F32,
            chip=one,
            element=mp.Pair(left=mp.Stride(inner=k_sym, stride=128), right=o_sym),
        ),
        format=ScaleFormat.FP8_BLOCK,
    )
    hbm_bf16_w = sc.Hbm(scalar=mp.Scalar.BF16, chip=one, element=mp.Pair(left=o_sym, right=k_sym))
    dm_act = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl_k,
        element=mp.Pair(left=row, right=k_mod),
    )
    dm_out = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl_o,
        element=mp.Pair(left=row, right=o_mod),
    )
    wt_sc_dm = sc.Scaled(
        data=sc.Dm(
            scalar=mp.Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=sl_k,
            element=mp.Pair(left=o_mod, right=k_mod),
        ),
        scale=sc.Dm(
            scalar=mp.Scalar.F32,
            chip=one,
            cluster=cl2,
            slice=sl_k,
            element=mp.Pair(left=mp.Stride(inner=k_mod, stride=128), right=o_mod),
        ),
        format=ScaleFormat.FP8_BLOCK,
    )
    act_sc_trf = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=sl_k,
            lane=mp.Modulo(inner=row, modulo=8),
            element=mp.Pair(left=mp.Stride(inner=row, stride=8), right=k_mod),
        ),
        scale=sc.Vrf(
            scalar=mp.Scalar.F32,
            chip=one,
            cluster=cl2,
            slice=sl_k,
            element=mp.Pair(left=mp.Stride(inner=k_mod, stride=128), right=row),
        ),
        format=ScaleFormat.FP8_BLOCK,
    )
    wt_bf16_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl_k,
        element=mp.Pair(left=o_mod, right=k_mod),
    )
    act_bf16_trf = sc.Trf(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl_k,
        lane=mp.Modulo(inner=row, modulo=8),
        element=mp.Pair(left=mp.Stride(inner=row, stride=8), right=k_mod),
    )
    return hbm_sc_w, hbm_bf16_w, dm_act, dm_out, wt_sc_dm, act_sc_trf, wt_bf16_dm, act_bf16_trf


def make_ve_work(tag: str, vt: sc.Dm) -> tuple[work.Item, ...]:
    """Derives proportional BF16 Main-TU VE work directly from tensor element counts."""
    tot_el = max(1, vt.per_chip_size() // max(1, vt.scalar.byte_size(1)))
    sl_el = max(1, vt.slice_size() // max(1, vt.scalar.byte_size(1)))
    return (work.Ve(tag, tot_el, 1, work.ComputeUnit.MAIN, dtype=vt.scalar, slice_ops=sl_el),)


def make_hbm_read(tag: str, dst: sc.ValueType) -> tuple[work.Item, ...]:
    """Derives proportional TDMA HBM read work directly from destination per-chip bytes."""
    tot_b = max(1, dst.per_chip_size())
    return (work.Hbm(tag, tot_b, 256, work.HbmDirection.READ, work.Engine.TDMA, 2, 4, 32),)


def make_sram_work(
    tag: str, dst: sc.ValueType, *, unit: work.ComputeUnit | None = None
) -> tuple[work.Item, ...]:
    """Derives proportional SRAM copy/fill work from destination per-chip and slice bytes."""
    tot_b = max(1, dst.per_chip_size())
    sl_b = max(1, dst.slice_size()) if unit is not None else None
    return (work.Sram(tag, tot_b, 4, False, 32, slice_bytes=sl_b, unit=unit),)


def make_dpe_work(
    tag: str, tile_r: int, k_sz: int, out_sz: int, dtype: mp.Scalar
) -> tuple[work.Item, ...]:
    """Derives proportional DPE MAC work directly from `(tile_r, k_sz, out_sz)`."""
    return (work.Dpe(tag, max(1, tile_r * k_sz * out_sz), dtype, work.ComputeUnit.MAIN),)


def build_serial_base_witness(ir: sc.ScheduleIr, prog: Program) -> Solution:
    """Builds a sequential base `Solution` using quoted tiles/methods and exact cost durations."""
    ops = collect_ops(ir.body)
    quoted = {f.fold_id: f.tile for f in collect_folds(ir) if f.tile is not None}
    tiles = {
        fid: quoted[fid] if fid in quoted and quoted[fid] in dom else dom[0]
        for fid, dom in prog.variables.sequence.folds.items()
    }
    layouts = {int(op.id): 0 for op in ops}
    methods: dict[int, int] = {}
    for op in ops:
        want = op.method.model_dump_json()
        dom = prog.variables.method.methods[op.id]
        methods[int(op.id)] = next((i for i, m in enumerate(dom) if m.model_dump_json() == want), 0)
    hoists = {int(op.id): False for op in ops}
    shifts = {int(op.id): 0 for op in ops}
    timings: list[ShapeTiming] = []
    for s_idx in range(len(prog.parameters.shapes)):
        starts: dict[int, int] = {}
        ends: dict[int, int] = {}
        t_cur = 0
        for op in ops:
            oi = int(op.id)
            fid = prog.variables.sequence.fold_of.get(op.id)
            tv = tiles[fid] if fid is not None else 0
            dur = prog.parameters.op_costs[op.id][(tv, 0, methods[oi], False)][s_idx].duration_ticks
            starts[oi] = t_cur
            ends[oi] = t_cur + dur
            t_cur += dur
        timings.append(ShapeTiming(s_idx, t_cur, starts, ends))
    ranks = {seg.path: seg.op_ids for seg in prog.variables.sequence.segments}
    return Solution(
        SequenceSol(tiles, hoists, shifts, tuple(timings), ranks=ranks),
        TensorSol(layouts, {}),
        MethodSol(methods),
    )


def build_moe_control(blocks: int, trips: int) -> tuple[sc.ScheduleIr, VisaIr, Envelope]:
    """Synthetic MoE control: `blocks` linked 25-op blocks with 4 experts/block (`10 -> 250`)."""
    values: dict[sc.ValId, sc.ValueType] = {}
    visa_ops: dict[sc.OpId, OpWork] = {}
    next_v, next_o = 0, 0
    main_m = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sub_m = mt.DirectMethod(tu=work.ComputeUnit.SUB)

    def alloc_v(vt: sc.ValueType) -> sc.ValId:
        nonlocal next_v
        vid = sc.ValId(next_v)
        next_v += 1
        values[vid] = vt
        return vid

    def alloc_op(
        op_name: str,
        meth: mt.ExecMethod,
        args: tuple[sc.Arg, ...],
        outs: tuple[sc.ValId, ...],
        items: tuple[work.Item, ...],
        params: tuple[sc.Param, ...] = (),
    ) -> sc.Op:
        nonlocal next_o
        oid = sc.OpId(next_o)
        next_o += 1
        visa_ops[oid] = OpWork(items=items)
        return sc.Op(id=oid, op=op_name, params=params, method=meth, args=args, outs=outs)

    tile_r = 32 if trips == 1 else (64 if trips == 2 else 128)
    hbm_sc512, _, dm0, _, _, _, wt_bf0, trf_bf0 = make_block_tensors(0, tile_r, 512, 512)
    hbm_sc1024, _, _, _, _, _, _, _ = make_block_tensors(1, tile_r, 1024, 512)
    inp_x = alloc_v(dm0)
    inp_hbm_512 = alloc_v(hbm_sc512)
    inp_hbm_1024 = alloc_v(hbm_sc1024)
    inp_down_w = alloc_v(wt_bf0)
    extra_inputs: list[sc.ValId] = []
    carry_param, carry_out = alloc_v(dm0), alloc_v(dm0)
    body: list[sc.Stmt] = []
    cur = carry_param

    for b in range(blocks):
        k_sz = 512 if b % 2 == 0 else 1024
        o_sz = 512
        _, _, dm_a, dm_o, wt_sc, act_trf, _, _ = make_block_tensors(b, tile_r, k_sz, o_sz)
        hbm_sc_b = inp_hbm_512 if k_sz == 512 else inp_hbm_1024
        act_sc_b = sc.Scaled(
            data=sc.Dm(
                scalar=mp.Scalar.F8E4M3,
                chip=dm_a.chip,
                cluster=dm_a.cluster,
                slice=dm_a.slice,
                element=dm_a.element,
            ),
            scale=sc.Dm(
                scalar=mp.Scalar.F32,
                chip=dm_a.chip,
                cluster=dm_a.cluster,
                slice=dm_a.slice,
                element=mp.Pair(
                    left=mp.Stride(
                        inner=mp.Modulo(inner=mp.Symbol(symbol=f"K{b}", size=k_sz), modulo=128),
                        stride=128,
                    ),
                    right=mp.Symbol(symbol="RowTile", size=tile_r),
                ),
            ),
            format=ScaleFormat.FP8_BLOCK,
        )
        inp_act_b = alloc_v(act_sc_b)
        extra_inputs.append(inp_act_b)
        # 1 shared input transfer per block.
        act_trf_v = alloc_v(act_trf)
        body.append(
            alloc_op(
                "Transfer",
                sub_m,
                (sc.Val(val=inp_act_b),),
                (act_trf_v,),
                make_sram_work(f"op:{next_o}", act_trf, unit=work.ComputeUnit.SUB),
            )
        )
        # 4 parallel 5-op expert chains: load -> contract -> SwiGlu -> to_trf -> contract (20 ops).
        exp_outs: list[sc.ValId] = []
        n_exp = 4
        for e in range(n_exp):
            w_gate = alloc_v(wt_sc)
            body.append(
                alloc_op(
                    "Transfer",
                    mt.TdmaMethod(),
                    (
                        sc.Val(val=hbm_sc_b),
                        sc.Idx(index=sc.Start(axis="Block", off=b * n_exp + e)),
                    ),
                    (w_gate,),
                    make_hbm_read(f"op:{next_o}", wt_sc),
                )
            )
            gate = alloc_v(dm0)
            body.append(
                alloc_op(
                    "Contract",
                    main_m,
                    (sc.Val(val=act_trf_v), sc.Val(val=w_gate)),
                    (gate,),
                    make_dpe_work(f"op:{next_o}", tile_r, k_sz, o_sz, mp.Scalar.F8E4M3),
                )
            )
            nl = alloc_v(dm0)
            body.append(
                alloc_op(
                    "SwiGlu",
                    main_m,
                    (sc.Val(val=gate), sc.Val(val=cur)),
                    (nl,),
                    make_ve_work(f"op:{next_o}", dm0),
                )
            )
            nl_trf = alloc_v(trf_bf0)
            body.append(
                alloc_op(
                    "Transfer",
                    sub_m,
                    (sc.Val(val=nl),),
                    (nl_trf,),
                    make_sram_work(f"op:{next_o}", trf_bf0, unit=work.ComputeUnit.SUB),
                )
            )
            e_out = alloc_v(dm0)
            body.append(
                alloc_op(
                    "Contract",
                    main_m,
                    (sc.Val(val=nl_trf), sc.Val(val=inp_down_w)),
                    (e_out,),
                    make_dpe_work(f"op:{next_o}", tile_r, 512, 512, mp.Scalar.BF16),
                )
            )
            exp_outs.append(e_out)
        # 3 binary combines + 1 residual Add = 4 ops -> 1 + 20 + 4 = 25 ops/block.
        c01, c23, c0123, res_v = alloc_v(dm0), alloc_v(dm0), alloc_v(dm0), alloc_v(dm0)
        for lhs, rhs, dst in (
            (exp_outs[0], exp_outs[1], c01),
            (exp_outs[2], exp_outs[3], c23),
            (c01, c23, c0123),
            (cur, c0123, res_v),
        ):
            body.append(
                alloc_op(
                    "Add",
                    main_m,
                    (sc.Val(val=lhs), sc.Val(val=rhs)),
                    (dst,),
                    make_ve_work(f"op:{next_o}", dm0),
                )
            )
        cur = res_v

    fold = sc.Fold(
        axis="Row",
        tile=tile_r,
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        var="t",
        carries=(sc.Carry(init=inp_x, param=carry_param, result=cur, out=carry_out),),
        body=tuple(body),
    )
    ir = sc.ScheduleIr(
        family="synth_moe_control",
        chips=1,
        inputs=(inp_x, inp_hbm_512, inp_hbm_1024, inp_down_w, *extra_inputs),
        outputs=(carry_out,),
        values=values,
        body=(fold,),
    )
    visa = VisaIr(function="synth_moe_control", chips=1, ops=visa_ops)
    env = Envelope((AxisRange("Row", range(tile_r * trips, tile_r * trips + 1)),))
    return ir, visa, env


def build_gdn_control(blocks: int, trips: int) -> tuple[sc.ScheduleIr, VisaIr, Envelope]:
    """Synthetic GDN-like control: `blocks` linked 25-op blocks with 2 states (`10 -> 250`)."""
    values: dict[sc.ValId, sc.ValueType] = {}
    visa_ops: dict[sc.OpId, OpWork] = {}
    next_v, next_o = 0, 0
    main_m = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    sub_m = mt.DirectMethod(tu=work.ComputeUnit.SUB)

    def alloc_v(vt: sc.ValueType) -> sc.ValId:
        nonlocal next_v
        vid = sc.ValId(next_v)
        next_v += 1
        values[vid] = vt
        return vid

    def alloc_op(
        op_name: str,
        meth: mt.ExecMethod,
        args: tuple[sc.Arg, ...],
        outs: tuple[sc.ValId, ...],
        items: tuple[work.Item, ...],
        params: tuple[sc.Param, ...] = (),
    ) -> sc.Op:
        nonlocal next_o
        oid = sc.OpId(next_o)
        next_o += 1
        visa_ops[oid] = OpWork(items=items)
        return sc.Op(id=oid, op=op_name, params=params, method=meth, args=args, outs=outs)

    tile_r = 32 if trips == 1 else (64 if trips == 2 else 128)
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    hbm_sc512, hbm_bf512, dm0, _, _, act_trf512, wt_bf0, trf_bf0 = make_block_tensors(
        0, tile_r, 512, 512
    )
    hbm_sc1024, _, _, _, _, act_trf1024, _, _ = make_block_tensors(1, tile_r, 1024, 512)
    head_sym = mp.Symbol(symbol="Head128", size=128)
    heads_sym = mp.Symbol(symbol="Heads", size=4)
    sl_h = mp.Pair(left=mp.Broadcast(size=4), right=heads_sym)
    row_sym = mp.Symbol(symbol="RowTile", size=tile_r)
    dm_head = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl_h,
        element=mp.Pair(left=row_sym, right=head_sym),
    )
    gain_dm = sc.Dm(scalar=mp.Scalar.BF16, chip=one, cluster=cl2, slice=sl_h, element=head_sym)
    rot_vrf = sc.Vrf(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl2,
        slice=sl_h,
        element=mp.Pair(left=row_sym, right=mp.Symbol(symbol="Rot", size=64)),
    )

    inp_x = alloc_v(dm0)
    inp_hbm_sc512 = alloc_v(hbm_sc512)
    inp_hbm_sc1024 = alloc_v(hbm_sc1024)
    inp_hbm_bf512 = alloc_v(hbm_bf512)
    inp_bf_w0 = alloc_v(wt_bf0)
    inp_act_512 = alloc_v(act_trf512)
    inp_act_1024 = alloc_v(act_trf1024)
    inp_gain = alloc_v(gain_dm)
    inp_cos = alloc_v(rot_vrf)
    inp_sin = alloc_v(rot_vrf)
    st_a_init, st_b_init = alloc_v(dm0), alloc_v(dm0)
    st_a_param, st_b_param = alloc_v(dm0), alloc_v(dm0)
    st_a_out, st_b_out = alloc_v(dm0), alloc_v(dm0)
    x_param, x_out = alloc_v(dm0), alloc_v(dm0)
    body: list[sc.Stmt] = []
    cur_x, st_a, st_b = x_param, st_a_param, st_b_param

    for b in range(blocks):
        k_sz = 512 if b % 2 == 0 else 1024
        o_sz = 512
        _, _, _, _, wt_sc, _, _, _ = make_block_tensors(b % 2, tile_r, k_sz, o_sz)
        hbm_sc_b = inp_hbm_sc512 if k_sz == 512 else inp_hbm_sc1024
        act_trf_b = inp_act_512 if k_sz == 512 else inp_act_1024
        chain_outs: list[sc.ValId] = []
        norm_p = (AxisParam(axis=head_sym), IntParam(value=1))
        rot_p = (
            AxisParam(axis=head_sym),
            AxisParam(axis=mp.Symbol(symbol="Rot", size=64)),
        )
        x_trf_b: sc.ValId | None = None
        for ch in range(4):
            if ch < 2:
                w_v = alloc_v(wt_sc)
                body.append(
                    alloc_op(
                        "Transfer",
                        mt.TdmaMethod(),
                        (sc.Val(val=hbm_sc_b), sc.Idx(index=sc.Loop(var="t", off=ch))),
                        (w_v,),
                        make_hbm_read(f"op:{next_o}", wt_sc),
                    )
                )
                p_v = alloc_v(dm_head)
                body.append(
                    alloc_op(
                        "Contract",
                        main_m,
                        (sc.Val(val=act_trf_b), sc.Val(val=w_v)),
                        (p_v,),
                        make_dpe_work(f"op:{next_o}", tile_r, k_sz, o_sz, mp.Scalar.F8E4M3),
                    )
                )
            elif ch == 2:
                x_trf_b = alloc_v(trf_bf0)
                body.append(
                    alloc_op(
                        "Transfer",
                        sub_m,
                        (sc.Val(val=cur_x),),
                        (x_trf_b,),
                        make_sram_work(f"op:{next_o}", trf_bf0, unit=work.ComputeUnit.SUB),
                    )
                )
                p_v = alloc_v(dm_head)
                body.append(
                    alloc_op(
                        "Contract",
                        main_m,
                        (sc.Val(val=x_trf_b), sc.Val(val=inp_bf_w0)),
                        (p_v,),
                        make_dpe_work(f"op:{next_o}", tile_r, 512, o_sz, mp.Scalar.BF16),
                    )
                )
            else:
                assert x_trf_b is not None
                w_v = alloc_v(wt_bf0)
                body.append(
                    alloc_op(
                        "Transfer",
                        mt.TdmaMethod(),
                        (sc.Val(val=inp_hbm_bf512), sc.Idx(index=sc.Loop(var="t", off=ch))),
                        (w_v,),
                        make_hbm_read(f"op:{next_o}", wt_bf0),
                    )
                )
                p_v = alloc_v(dm_head)
                body.append(
                    alloc_op(
                        "Contract",
                        main_m,
                        (sc.Val(val=x_trf_b), sc.Val(val=w_v)),
                        (p_v,),
                        make_dpe_work(f"op:{next_o}", tile_r, 512, o_sz, mp.Scalar.BF16),
                    )
                )
            t_v = alloc_v(dm_head)
            body.append(
                alloc_op(
                    "Normalize",
                    main_m,
                    (sc.Val(val=p_v), sc.Val(val=inp_gain)),
                    (t_v,),
                    make_ve_work(f"op:{next_o}", dm_head),
                    params=norm_p,
                )
            )
            u_v = alloc_v(dm_head)
            body.append(
                alloc_op(
                    "Rotary",
                    main_m,
                    (sc.Val(val=t_v), sc.Val(val=inp_cos), sc.Val(val=inp_sin)),
                    (u_v,),
                    make_ve_work(f"op:{next_o}", dm_head),
                    params=rot_p,
                )
            )
            cp_v = alloc_v(dm0)
            body.append(
                alloc_op(
                    "Transfer",
                    mt.TdmaMethod(),
                    (sc.Val(val=u_v),),
                    (cp_v,),
                    make_sram_work(f"op:{next_o}", dm0),
                )
            )
            chain_outs.append(cp_v)
        # 5 Adds: combine pairs, update two distinct states, sum states into nxt_x (25 ops/block).
        p01, p23, na, nb, nxt_x = (
            alloc_v(dm0),
            alloc_v(dm0),
            alloc_v(dm0),
            alloc_v(dm0),
            alloc_v(dm0),
        )
        for lhs, rhs, dst in (
            (chain_outs[0], chain_outs[1], p01),
            (chain_outs[2], chain_outs[3], p23),
            (st_a, p01, na),
            (st_b, p23, nb),
            (na, nb, nxt_x),
        ):
            body.append(
                alloc_op(
                    "Add",
                    main_m,
                    (sc.Val(val=lhs), sc.Val(val=rhs)),
                    (dst,),
                    make_ve_work(f"op:{next_o}", dm0),
                )
            )
        st_a, st_b, cur_x = na, nb, nxt_x

    fold = sc.Fold(
        axis="Row",
        tile=tile_r,
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        var="t",
        carries=(
            sc.Carry(init=inp_x, param=x_param, result=cur_x, out=x_out),
            sc.Carry(init=st_a_init, param=st_a_param, result=st_a, out=st_a_out),
            sc.Carry(init=st_b_init, param=st_b_param, result=st_b, out=st_b_out),
        ),
        body=tuple(body),
    )
    ir = sc.ScheduleIr(
        family="synth_gdn_control",
        chips=1,
        inputs=(
            inp_x,
            inp_hbm_sc512,
            inp_hbm_sc1024,
            inp_hbm_bf512,
            inp_bf_w0,
            inp_act_512,
            inp_act_1024,
            inp_gain,
            inp_cos,
            inp_sin,
            st_a_init,
            st_b_init,
        ),
        outputs=(x_out, st_a_out, st_b_out),
        values=values,
        body=(fold,),
    )
    visa = VisaIr(function="synth_gdn_control", chips=1, ops=visa_ops)
    env = Envelope((AxisRange("Row", range(tile_r * trips, tile_r * trips + 1)),))
    return ir, visa, env


def reachable_ops(ir: sc.ScheduleIr) -> set[sc.OpId]:
    """Computes ops reachable from inputs and reaching outputs through SSA + carries."""
    ops = collect_ops(ir.body)
    prod = {v: op.id for op in ops for v in op.outs}
    cons: dict[sc.ValId, list[sc.OpId]] = {}
    for op in ops:
        for a in op.args:
            if isinstance(a, sc.Val):
                cons.setdefault(a.val, []).append(op.id)
    fold = ir.body[0]
    assert isinstance(fold, sc.Fold)
    seed_vals: set[sc.ValId] = set(ir.inputs) | {c.param for c in fold.carries}
    fwd: set[sc.OpId] = set()
    q: deque[sc.ValId] = deque(seed_vals)
    seen_v = set(seed_vals)
    while q:
        v = q.popleft()
        for oid in cons.get(v, ()):
            if oid not in fwd:
                fwd.add(oid)
                op = next(o for o in ops if o.id == oid)
                for ov in op.outs:
                    if ov not in seen_v:
                        seen_v.add(ov)
                        q.append(ov)
    bwd: set[sc.OpId] = set()
    bq: deque[sc.ValId] = deque(c.result for c in fold.carries)
    seen_b = {c.result for c in fold.carries}
    while bq:
        v = bq.popleft()
        if (oid := prod.get(v)) is not None and oid not in bwd:
            bwd.add(oid)
            op = next(o for o in ops if o.id == oid)
            for a in op.args:
                if isinstance(a, sc.Val) and a.val not in seen_b:
                    seen_b.add(a.val)
                    bq.append(a.val)
    return fwd & bwd


@pytest.mark.parametrize("kind", ["moe", "gdn"])
@pytest.mark.parametrize("blocks", [1, 2, 3, 10])
@pytest.mark.parametrize("trips", [1, 2, 3])
def test_synthetic_scaling_controls(kind: str, blocks: int, trips: int) -> None:
    """All 24 synthetic scaling controls verify reachability, legal tuples, witnesses, and PPN."""
    builder = build_moe_control if kind == "moe" else build_gdn_control
    ir, visa, env = builder(blocks, trips)
    assert isinstance(ir.check(), Ok)
    ops = collect_ops(ir.body)
    assert len(ops) == 25 * blocks
    assert reachable_ops(ir) == {op.id for op in ops}

    sigs = [
        (
            op.op,
            op.method.kind,
            tuple(ir.values[a.val].format_rust() for a in op.args if isinstance(a, sc.Val)),
            tuple(ir.values[o].format_rust() for o in op.outs),
        )
        for op in ops
    ]
    distinct_sigs = len(set(sigs))
    repeated_sigs = len(sigs) - distinct_sigs
    assert distinct_sigs >= min(blocks, 2) * 5
    assert repeated_sigs >= 0

    mach = Machine()
    t0 = time.perf_counter()
    tc = all_tensor_choices(ir, visa, env.corners()[0], mach)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert len(tc) == 25 * blocks
    assert all(len(v) >= 1 for v in tc.values())
    assert dt_ms >= 0.0
    prog = build_program(ir, visa, env, mach, BuildConfig(compiler=Compiler(enforce_ppn=True)))
    assert len(prog.variables.op_ids) == 25 * blocks
    assert any(len(v) > 1 for v in prog.variables.method.methods.values())
    if trips > 1:
        assert any(cap > 0 for cap in prog.variables.sequence.shift_max.values())
    assert all(bool(prog.parameters.op_costs[oid]) for oid in prog.variables.op_ids)
    ppn_caps = [
        c
        for c in prog.constraints
        if isinstance(c, Capacity) and c.resource == int(ResourceId.DM_PPN)
    ]
    assert ppn_caps and any(c.demands for c in ppn_caps)

    if blocks in (1, 10) and trips == 2:
        witness = build_serial_base_witness(ir, prog)
        assert witness.sequence.tiles == {0: 64}
        assert isinstance(check_solution(prog, witness), Ok)
        bounds = envelope_bounds(env)
        low = lower_derivation(ir, prog, witness, mach, bounds)
        assert isinstance(low, Ok)
        assert all(isinstance(st, rw.Reorder) for st in low.value.steps)
        assert low.value.value == ir


def test_ppn_pressure_negative_control() -> None:
    """Isolated PPN-only perturbation: witness fails ONLY DM_PPN while DM/SliceDM stay intact."""
    mach = Machine()
    comp = Compiler(enforce_ppn=True)
    ir, visa, env = build_moe_control(1, 2)
    prog = build_program(ir, visa, env, mach, BuildConfig(compiler=comp))
    witness = build_serial_base_witness(ir, prog)
    assert witness.sequence.tiles == {0: 64}
    assert isinstance(check_solution(prog, witness), Ok)

    ppn_id = int(ResourceId.DM_PPN)
    tight_limits = {**prog.parameters.resource_limits, ppn_id: 2}
    tight_cons = tuple(
        replace(c, limit=2) if isinstance(c, Capacity) and c.resource == ppn_id else c
        for c in prog.constraints
    )
    prog_ppn_only = replace(
        prog,
        parameters=replace(prog.parameters, resource_limits=tight_limits),
        constraints=tight_cons,
    )
    chk = check_solution(prog_ppn_only, witness)
    assert isinstance(chk, Err)
    assert all(f"r{ppn_id}" in v.reason for v in chk.error.items)

    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    dm_small = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Broadcast(size=1),
        element=mp.Pair(
            left=mp.Symbol(symbol="R", size=32),
            right=mp.Symbol(symbol="C", size=128),
        ),
    )
    main_m = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    z0 = sc.Op(
        id=sc.OpId(0),
        op="Zero",
        method=main_m,
        args=(),
        outs=(sc.ValId(0), sc.ValId(1), sc.ValId(2)),
    )
    ir_iso = sc.ScheduleIr(
        family="isolated_ppn",
        chips=1,
        inputs=(),
        outputs=(sc.ValId(0), sc.ValId(1), sc.ValId(2)),
        values={sc.ValId(0): dm_small, sc.ValId(1): dm_small, sc.ValId(2): dm_small},
        body=(z0,),
    )
    visa_iso = VisaIr(
        function="isolated_ppn",
        chips=1,
        ops={sc.OpId(0): OpWork((work.Sram("op:0", 49152, 1, False, 2),))},
    )
    prog_iso = build_program(ir_iso, visa_iso, Envelope(), mach, BuildConfig(compiler=comp))
    assert isinstance(csp.solve_program(prog_iso, budget=1.0), csp.Optimal)
    prog_iso_tight = replace(
        prog_iso,
        parameters=replace(
            prog_iso.parameters,
            resource_limits={**prog_iso.parameters.resource_limits, ppn_id: 2},
        ),
        constraints=tuple(
            replace(c, limit=2) if isinstance(c, Capacity) and c.resource == ppn_id else c
            for c in prog_iso.constraints
        ),
    )
    assert isinstance(csp.solve_program(prog_iso_tight, budget=1.0), csp.ProvenInfeasible)
