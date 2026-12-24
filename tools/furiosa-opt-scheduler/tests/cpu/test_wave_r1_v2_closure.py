"""Wave R1-A v2 surgical closure tests encoding all 5 Astra v2 reproduction probes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cost.events import Shape, expand, fold_trips
from furiosa_opt_scheduler.cost.transfer import resolve_op_items
from furiosa_opt_scheduler.cost.transfer_synth import synth_op_items
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.ir import export_schema
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.schedule.values import (
    AxisParam,
    CeilDivProjection,
    Count,
    ElementProjection,
    IntParam,
    ScaleFormat,
)
from furiosa_opt_scheduler.ir.visa.control import Input, Launch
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
from furiosa_opt_scheduler.search.program.price import TilePriceCtx, price_op
from furiosa_opt_scheduler.search.solver.derivation import lower_derivation
from furiosa_opt_scheduler.search.solver.groups import collect_transfer_groups
from furiosa_opt_scheduler.search.solver.nest import remap_solution
from furiosa_opt_scheduler.search.space.operand import LayoutChoice, derive_provenance, ssa_versions
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.sequence import collect_folds
from furiosa_opt_scheduler.search.space.transfer import TransferKind, transfer_alternatives
from tests.cpu.test_scale_fixtures import build_gdn_control, build_moe_control

SCHEMA_FILE = Path(__file__).resolve().parents[2] / "schema" / "schedule-ir.schema.json"


def dm_box(
    r: tuple[str, int],
    c: tuple[str, int],
    *,
    scalar: mp.Scalar = mp.Scalar.BF16,
    cl: mp.Mapping | None = None,
    sl: mp.Mapping | None = None,
) -> sc.Dm:
    return sc.Dm(
        scalar=scalar,
        chip=mp.Broadcast(size=1),
        cluster=cl or mp.Broadcast(size=2),
        slice=sl or mp.Broadcast(size=1),
        element=mp.Pair(
            left=mp.Symbol(symbol=r[0], size=r[1]),
            right=mp.Symbol(symbol=c[0], size=c[1]),
        ),
    )


def scaled_dm_box(r: int, k: int, fmt: ScaleFormat = ScaleFormat.FP8_BLOCK) -> sc.Scaled:
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    sl = mp.Stride(inner=mp.Symbol(symbol="K", size=k), stride=128)
    k_mod = mp.Modulo(inner=mp.Symbol(symbol="K", size=k), modulo=128)
    data = sc.Dm(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=sl,
        element=mp.Pair(left=mp.Symbol(symbol="RowTile", size=r), right=k_mod),
    )
    scale = sc.Dm(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl2,
        slice=sl,
        element=mp.Pair(
            left=mp.Stride(inner=k_mod, stride=128),
            right=mp.Symbol(symbol="RowTile", size=r),
        ),
    )
    return sc.Scaled(data=data, scale=scale, format=fmt)


def make_serial_witness(ir: sc.ScheduleIr, prog: Program) -> Solution:
    """Builds a sequential base witness using each op's quoted tile/method and real timings."""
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
        mu = next((i for i, m in enumerate(dom) if m.model_dump_json() == want), 0)
        methods[int(op.id)] = mu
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


def test_cluster1_canonical_identity_remap_guarded_precedence_and_duals() -> None:
    """Cluster 1: is_base flag, edge_starts remap, guarded precedences, valid duals, clone/Count."""
    mach = Machine()
    # 1a) P0.1 residual page: op 1 has only non-base layout at local index 0.
    sc_dm = scaled_dm_box(64, 512)
    assert isinstance(sc_dm.data, sc.Dm) and isinstance(sc_dm.scale, sc.Dm)
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    trf_data = sc.Trf(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=sc_dm.data.slice,
        lane=mp.Modulo(inner=mp.Symbol(symbol="RowTile", size=64), modulo=8),
        element=mp.Pair(
            left=mp.Stride(inner=mp.Symbol(symbol="RowTile", size=64), stride=8),
            right=mp.Modulo(inner=mp.Symbol(symbol="K", size=512), modulo=128),
        ),
    )
    vrf_sc = sc.Vrf(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl2,
        slice=sc_dm.scale.slice,
        element=sc_dm.scale.element,
    )
    act_trf = sc.Scaled(data=trf_data, scale=vrf_sc, format=ScaleFormat.FP8_BLOCK)
    out_dm = dm_box(("RowTile", 64), ("K", 128), sl=sc_dm.data.slice)
    sub_m = mt.DirectMethod(tu=work.ComputeUnit.SUB)
    main_m = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=sub_m,
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        method=sub_m,
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(3),),
    )
    op2 = sc.Op(
        id=sc.OpId(2),
        op="Contract",
        method=main_m,
        args=(sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(3))),
        outs=(sc.ValId(4),),
    )
    ir_p01 = sc.ScheduleIr(
        family="v2_c1_p01",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(2)),
        outputs=(sc.ValId(4),),
        values={
            sc.ValId(0): sc_dm,
            sc.ValId(1): act_trf,
            sc.ValId(2): sc_dm,
            sc.ValId(3): vrf_sc,
            sc.ValId(4): out_dm,
        },
        body=(op0, op1, op2),
    )
    visa_p01 = VisaIr(
        function="v2_c1_p01",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                (
                    work.Sram(
                        "op:0", 32768, 4, False, 32, slice_bytes=1024, unit=work.ComputeUnit.SUB
                    ),
                )
            ),
            sc.OpId(1): OpWork(
                (work.Sram("op:1", 8192, 4, False, 32, slice_bytes=256, unit=work.ComputeUnit.SUB),)
            ),
            sc.OpId(2): OpWork(
                (work.Dpe("op:2", 1048576, mp.Scalar.F8E4M3, work.ComputeUnit.MAIN),)
            ),
        },
    )
    full_p01 = build_program(ir_p01, visa_p01, Envelope(), mach)
    fl = full_p01.variables.tensor.layouts
    assert fl[sc.OpId(1)][0].is_base is True
    assert fl[sc.OpId(1)][1].is_base is False
    res_ov = {
        sc.OpId(0): fl[sc.OpId(0)],
        sc.OpId(1): fl[sc.OpId(1)][1:],
        sc.OpId(2): fl[sc.OpId(2)],
    }
    paged_p01 = build_program(
        ir_p01, visa_p01, Envelope(), mach, BuildConfig(layout_overrides=res_ov)
    )
    paged_res = csp.solve_program(paged_p01, budget=2.0)
    assert isinstance(paged_res, csp.Optimal)
    assert isinstance(check_solution(paged_p01, paged_res.solution), Ok)
    # Page lowering at local index 0 MUST apply Relayout(..., source=v0) and pass ScaleOwnership!
    assert isinstance(lower_derivation(ir_p01, paged_p01, paged_res.solution, mach, {}), Ok)
    mapped_p01 = remap_solution(paged_p01, paged_res.solution, full_p01)
    assert mapped_p01 is not None
    assert isinstance(check_solution(full_p01, mapped_p01), Ok)
    assert isinstance(lower_derivation(ir_p01, full_p01, mapped_p01, mach, {}), Ok)

    # 1b) P0.5 2-output single-override at local index 0 MUST relayout to swapped [229376, 32768] B.
    out_small = dm_box(("R", 64), ("C", 128))
    out_large = dm_box(("R", 64), ("C", 896))
    multi_op = sc.Op(
        id=sc.OpId(0), op="Zero", method=main_m, args=(), outs=(sc.ValId(0), sc.ValId(1))
    )
    ir_m = sc.ScheduleIr(
        family="v2_c1_multi",
        chips=1,
        inputs=(),
        outputs=(sc.ValId(0), sc.ValId(1)),
        values={sc.ValId(0): out_small, sc.ValId(1): out_large},
        body=(multi_op,),
    )
    visa_m = VisaIr(
        function="v2_c1_m",
        chips=1,
        ops={sc.OpId(0): OpWork((work.Sram("op:0", 262144, 1, False, 2),))},
    )
    swapped_lc = LayoutChoice(
        MappingProxyType({}),
        out_large,
        out_layouts=MappingProxyType({sc.ValId(0): out_large, sc.ValId(1): out_small}),
    )
    prog_sw = build_program(
        ir_m, visa_m, Envelope(), mach, BuildConfig(layout_overrides={sc.OpId(0): (swapped_lc,)})
    )
    sol_sw = csp.solve_program(prog_sw, budget=1.0)
    assert isinstance(sol_sw, csp.Optimal)
    deriv_sw = lower_derivation(ir_m, prog_sw, sol_sw.solution, mach, {})
    assert isinstance(deriv_sw, Ok)
    assert deriv_sw.value.value.values[sc.ValId(0)].per_chip_size() == 229376
    assert deriv_sw.value.value.values[sc.ValId(1)].per_chip_size() == 32768

    # Non-base tiled layout placed at local index 0 MUST still undergo value_tile_error checks!
    rt_sym = mp.Symbol(symbol="RowTile", size=64)
    c_sym = mp.Symbol(symbol="C", size=128)
    dm_base = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Broadcast(size=1),
        element=mp.Pair(left=rt_sym, right=c_sym),
    )
    dm_mod32 = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Broadcast(size=1),
        element=mp.Pair(
            left=mp.Pair(
                left=mp.Stride(inner=rt_sym, stride=32), right=mp.Modulo(inner=rt_sym, modulo=32)
            ),
            right=c_sym,
        ),
    )
    op_tile = sc.Op(id=sc.OpId(0), op="Zero", method=main_m, args=(), outs=(sc.ValId(0),))
    ir_tile = sc.ScheduleIr(
        family="v2_c1_tile",
        chips=1,
        inputs=(),
        outputs=(),
        values={sc.ValId(0): dm_base},
        body=(
            sc.Fold(
                axis="Row",
                tile=64,
                start=sc.Start(axis="Row"),
                end=sc.End(axis="Row"),
                var="t",
                body=(op_tile,),
            ),
        ),
    )
    visa_tile = VisaIr(
        function="v2_c1_tile",
        chips=1,
        ops={sc.OpId(0): OpWork((work.Sram("op:0", 32768, 1, False, 2),))},
    )
    non_base_lc = LayoutChoice(
        MappingProxyType({}),
        dm_mod32,
        out_layouts=MappingProxyType({sc.ValId(0): dm_mod32}),
    )
    prog_tile = build_program(
        ir_tile,
        visa_tile,
        Envelope((AxisRange("Row", range(64, 65)),)),
        mach,
        BuildConfig(layout_overrides={sc.OpId(0): (non_base_lc,)}),
    )
    tile_keys = list(prog_tile.parameters.op_costs[sc.OpId(0)])
    assert all(k[0] >= 32 for k in tile_keys), f"index 0 bypassed tile check: {tile_keys}"

    # 1c) edge_starts remapping across distinct edge IDs + selection-guarded source precedence.
    d0 = dm_box(("R", 8), ("C", 128), sl=mp.Broadcast(size=1))
    d1 = dm_box(("R", 8), ("C", 128), sl=mp.Broadcast(size=2))
    op_a = sc.Op(id=sc.OpId(0), op="Zero", method=main_m, args=(), outs=(sc.ValId(0),))
    op_b = sc.Op(
        id=sc.OpId(1), op="Add", method=main_m, args=(sc.Val(val=sc.ValId(0)),), outs=(sc.ValId(1),)
    )
    op_c = sc.Op(id=sc.OpId(2), op="Zero", method=main_m, args=(), outs=(sc.ValId(2),))
    op_d = sc.Op(
        id=sc.OpId(3),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(3),),
    )
    ir_re = sc.ScheduleIr(
        family="v2_c1_remap",
        chips=1,
        inputs=(),
        outputs=(sc.ValId(1), sc.ValId(3)),
        values={sc.ValId(0): d0, sc.ValId(1): d0, sc.ValId(2): d0, sc.ValId(3): d0},
        body=(op_a, op_b, op_c, op_d),
    )
    visa_re = VisaIr(
        function="v2_c1_remap",
        chips=1,
        ops={
            sc.OpId(0): OpWork((work.Sram("op:0", 4096, 1, False, 2),)),
            sc.OpId(1): OpWork((work.Ve("op:1", 2048, 1, work.ComputeUnit.MAIN),)),
            sc.OpId(2): OpWork((work.Sram("op:2", 4096, 1, False, 2),)),
            sc.OpId(3): OpWork((work.Sram("op:3", 4096, 1, False, 2),)),
        },
    )
    lc_a0 = LayoutChoice(
        MappingProxyType({}), d0, out_layouts=MappingProxyType({sc.ValId(0): d0}), is_base=True
    )
    lc_a1 = LayoutChoice(MappingProxyType({}), d1, out_layouts=MappingProxyType({sc.ValId(0): d1}))
    lc_b0 = LayoutChoice(
        MappingProxyType({sc.ValId(0): d0}),
        d0,
        out_layouts=MappingProxyType({sc.ValId(1): d0}),
        is_base=True,
    )
    lc_c0 = LayoutChoice(
        MappingProxyType({}), d0, out_layouts=MappingProxyType({sc.ValId(2): d0}), is_base=True
    )
    lc_c1 = LayoutChoice(MappingProxyType({}), d1, out_layouts=MappingProxyType({sc.ValId(2): d1}))
    lc_d0 = LayoutChoice(
        MappingProxyType({sc.ValId(2): d0}),
        d0,
        out_layouts=MappingProxyType({sc.ValId(3): d0}),
        is_base=True,
    )
    lc_d_src = LayoutChoice(
        MappingProxyType({sc.ValId(1): d0}),
        d0,
        source=sc.ValId(1),
        out_layouts=MappingProxyType({sc.ValId(3): d0}),
    )
    full_re = build_program(
        ir_re,
        visa_re,
        Envelope(),
        mach,
        BuildConfig(
            layout_overrides={
                sc.OpId(0): (lc_a0, lc_a1),
                sc.OpId(1): (lc_b0,),
                sc.OpId(2): (lc_c0, lc_c1),
                sc.OpId(3): (lc_d0, lc_d_src),
            }
        ),
    )
    paged_re = build_program(
        ir_re,
        visa_re,
        Envelope(),
        mach,
        BuildConfig(
            layout_overrides={
                sc.OpId(0): (lc_a0,),
                sc.OpId(1): (lc_b0,),
                sc.OpId(2): (lc_c1,),
                sc.OpId(3): (lc_d0,),
            }
        ),
    )
    assert len(paged_re.variables.tensor.edges) == 1
    assert len(full_re.variables.tensor.edges) >= 2
    re_res = csp.solve_program(paged_re, budget=2.0)
    assert isinstance(re_res, csp.Optimal)
    dur_a = paged_re.parameters.op_costs[sc.OpId(0)][(0, 0, 0, False)][0].duration_ticks
    dur_b = paged_re.parameters.op_costs[sc.OpId(1)][(0, 0, 0, False)][0].duration_ticks
    dur_c = paged_re.parameters.op_costs[sc.OpId(2)][(0, 0, 0, False)][0].duration_ticks
    dur_d = paged_re.parameters.op_costs[sc.OpId(3)][(0, 0, 0, False)][0].duration_ticks
    e0_id = int(paged_re.variables.tensor.edges[0].id)
    e0_pidx = re_res.solution.tensor.edges.get(e0_id, 0)
    e0_dur = paged_re.parameters.edge_costs[paged_re.variables.tensor.edges[0].id][
        (0, 0, 0, e0_pidx)
    ][0].duration_ticks
    # Run c -> edge(2->3) -> d FIRST, then a -> b AFTER d finishes (so end[b] > start[d]!).
    st_c = 0
    en_c = dur_c
    st_e = en_c
    en_e = st_e + e0_dur
    st_d = en_e
    en_d = st_d + dur_d
    st_a = en_d
    en_a = st_a + dur_a
    st_b = en_a
    en_b = st_b + dur_b
    forced_sol = Solution(
        SequenceSol(
            {},
            {0: False, 1: False, 2: False, 3: False},
            {0: 0, 1: 0, 2: 0, 3: 0},
            (
                ShapeTiming(
                    0,
                    en_b,
                    {0: st_a, 1: st_b, 2: st_c, 3: st_d},
                    {0: en_a, 1: en_b, 2: en_c, 3: en_d},
                    {e0_id: st_e},
                ),
            ),
            ranks={(): (2, 3, 0, 1)},
            edge_ranks={e0_id: 1},
            edge_shifts={e0_id: 0},
        ),
        re_res.solution.tensor,
        re_res.solution.method,
    )
    assert isinstance(check_solution(paged_re, forced_sol), Ok)
    mapped_re = remap_solution(paged_re, forced_sol, full_re)
    assert mapped_re is not None
    # Must pass check_solution(full_re, mapped_re): edge_starts remapped AND no phantom 1->3 prec!
    chk_full = check_solution(full_re, mapped_re)
    assert isinstance(chk_full, Ok), f"canonical check failed after remap: {chk_full}"

    # 1d) P0.1 minor: clone.py refuses dropping Loop(i, off=1) onto unrelated Empty or off=0 local!
    hbm_row = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=one,
        element=mp.Pair(
            left=mp.Symbol(symbol="Row", size=128), right=mp.Symbol(symbol="C", size=64)
        ),
    )
    tile_dm = dm_box(("RowTile", 32), ("C", 64))
    empty_local = sc.Empty(out=sc.ValId(1))
    xfer_idx = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="i", off=1))),
        outs=(sc.ValId(2),),
    )
    ir_drop = sc.ScheduleIr(
        family="v2_c1_clone",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(),
        values={sc.ValId(0): hbm_row, sc.ValId(1): tile_dm, sc.ValId(2): tile_dm},
        body=(
            sc.Fold(
                axis="Row",
                tile=32,
                start=sc.Start(axis="Row"),
                end=sc.End(axis="Row"),
                var="i",
                body=(empty_local, xfer_idx),
            ),
        ),
    )
    assert isinstance(
        rw.apply(ir_drop, rw.Relayout(sc.ValId(2), tile_dm, source=sc.ValId(1)), mach), Err
    )

    # 1e) P0.1 minor: derive_provenance includes Count.projection!
    hbm_cnt = sc.Hbm(scalar=mp.Scalar.I32, chip=one, element=mp.Symbol(symbol="Cnt", size=4))
    op_c1 = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(
            sc.Val(val=sc.ValId(0)),
            sc.Idx(
                index=Count(
                    value=sc.ValId(1), projection=ElementProjection(index=0), upper=4, off=0
                )
            ),
        ),
        outs=(sc.ValId(2),),
    )
    op_c2 = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(
            sc.Val(val=sc.ValId(0)),
            sc.Idx(
                index=Count(
                    value=sc.ValId(1),
                    projection=CeilDivProjection(index=1, unit=32),
                    upper=4,
                    off=0,
                )
            ),
        ),
        outs=(sc.ValId(2),),
    )
    ir_p1 = sc.ScheduleIr(
        family="v2_c1_prov",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): hbm_row, sc.ValId(1): hbm_cnt, sc.ValId(2): tile_dm},
        body=(op_c1,),
    )
    ir_p2 = ir_p1.model_copy(update={"body": (op_c2,)})
    lc_p = LayoutChoice(MappingProxyType({sc.ValId(0): hbm_row}), tile_dm)
    assert derive_provenance(op_c1, lc_p, ir_p1, ssa_versions(ir_p1)) != derive_provenance(
        op_c2, lc_p, ir_p2, ssa_versions(ir_p2)
    )


def test_cluster2_p0_4_boundary_input_support_rejection() -> None:
    """Cluster 2 (P0.4): unsupported Trf->Dm boundary input rejected before solving & on replay."""
    mach = Machine()
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    sl = mp.Stride(inner=mp.Symbol(symbol="K", size=256), stride=64)
    k_mod = mp.Modulo(inner=mp.Symbol(symbol="K", size=256), modulo=64)
    act_trf_bf16 = sc.Trf(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl,
        lane=mp.Modulo(inner=mp.Symbol(symbol="RowTile", size=32), modulo=8),
        element=mp.Pair(
            left=mp.Stride(inner=mp.Symbol(symbol="RowTile", size=32), stride=8), right=k_mod
        ),
    )
    wt_dm_bf16 = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl,
        element=mp.Pair(left=mp.Symbol(symbol="Out", size=64), right=k_mod),
    )
    out_bf16 = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl,
        element=mp.Pair(
            left=mp.Symbol(symbol="RowTile", size=32), right=mp.Symbol(symbol="Out", size=64)
        ),
    )
    ct_bf16 = sc.Op(
        id=sc.OpId(0),
        op="Contract",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    ir_bf16 = sc.ScheduleIr(
        family="v2_c2_native_bf16",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): act_trf_bf16, sc.ValId(1): wt_dm_bf16, sc.ValId(2): out_bf16},
        body=(ct_bf16,),
    )
    visa_bf16 = VisaIr(
        function="v2_c2",
        chips=1,
        ops={
            sc.OpId(0): OpWork((work.Dpe("op:0", 524288, mp.Scalar.BF16, work.ComputeUnit.MAIN),))
        },
    )
    prog = build_program(ir_bf16, visa_bf16, Envelope(), mach)
    surv = prog.variables.tensor.layouts[sc.OpId(0)]
    assert not any(isinstance(c.in_layouts.get(sc.ValId(0)), sc.Dm) for c in surv), (
        "build_program kept unsupported Trf->Dm boundary input layout!"
    )

    new_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl,
        element=mp.Pair(left=act_trf_bf16.lane, right=act_trf_bf16.element),
    )
    new_trf = sc.Trf(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=sl,
        lane=mp.Modulo(inner=mp.Symbol(symbol="Out", size=64), modulo=8),
        element=mp.Pair(
            left=mp.Stride(inner=mp.Symbol(symbol="Out", size=64), stride=8), right=k_mod
        ),
    )
    bad_lc = LayoutChoice(
        MappingProxyType({sc.ValId(0): new_dm, sc.ValId(1): new_trf}),
        out_bf16,
        out_layouts=MappingProxyType({sc.ValId(2): out_bf16}),
    )
    forced_prog = replace(
        prog,
        variables=replace(
            prog.variables,
            tensor=replace(prog.variables.tensor, layouts={sc.OpId(0): (bad_lc,)}),
        ),
    )
    forced_sol = Solution(SequenceSol({}, {}, {}, ()), TensorSol({0: 0}, {}), MethodSol({0: 0}))
    assert isinstance(collect_transfer_groups(ir_bf16, forced_prog, forced_sol, {}), Err)
    assert isinstance(lower_derivation(ir_bf16, forced_prog, forced_sol, mach, {}), Err)


def test_cluster3_p0_6_p0_7_dual_stream_scaled_switch_and_work_conservation() -> None:
    """Cluster 3 (P0.6 & P0.7): dual-stream Scaled Switch<Sub> & work-tuple conservation."""
    mach = Machine()
    shape = Shape(())
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    a_s, b_s = mp.Symbol(symbol="A", size=2), mp.Symbol(symbol="B", size=4)
    ab, ba = mp.Pair(left=a_s, right=b_s), mp.Pair(left=b_s, right=a_s)
    el_rc = mp.Pair(left=mp.Symbol(symbol="R", size=8), right=mp.Symbol(symbol="C", size=128))
    src_compound = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=ab, element=el_rc),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=ba, element=el_rc),
        format=ScaleFormat.FP8_BLOCK,
    )
    dst_compound = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=one, cluster=cl2, slice=ba, element=el_rc),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=one, cluster=cl2, slice=ab, element=el_rc),
        format=ScaleFormat.FP8_BLOCK,
    )
    alts = transfer_alternatives(src_compound, dst_compound, shape, mach).items
    sub_sw = [p for p in alts if p.kind is TransferKind.SWITCH and p.unit is work.ComputeUnit.SUB]
    assert sub_sw, "compound Scaled transfer_alternatives missing Switch<Sub>"
    sw_recs = [
        (it.unit, it.slice1, it.slice0, it.slice_bytes)
        for it in sub_sw[0].items
        if isinstance(it, work.Switch)
    ]
    assert sw_recs == [
        (work.ComputeUnit.SUB, 2, 4, 1024),
        (work.ComputeUnit.SUB, 4, 2, 4096),
    ], f"unexpected Switch<Sub> items: {sw_recs}"

    # 3b) synth_op_items & resolve_op_items preserve BOTH data (2,4,1024) & scale (4,2,4096) on Sub!
    op_sub = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=mt.Transpose(slice1=2, slice0=4)),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ir_sub = sc.ScheduleIr(
        family="v2_c3_sub",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): src_compound, sc.ValId(1): dst_compound},
        body=(op_sub,),
    )
    syn = synth_op_items(
        op_sub, {sc.ValId(0): src_compound}, dst_compound, op_sub.method, ({}, mach)
    )
    syn_recs = [
        (it.unit, it.slice1, it.slice0, it.slice_bytes) for it in syn if isinstance(it, work.Switch)
    ]
    assert syn_recs == [
        (work.ComputeUnit.SUB, 2, 4, 1024),
        (work.ComputeUnit.SUB, 4, 2, 4096),
    ], f"synth_op_items overwrote scale config: {syn_recs}"
    visa_sub = VisaIr(function="v2_c3", chips=1, ops={sc.OpId(0): OpWork(syn)})
    res_items = resolve_op_items(op_sub, visa_sub, ir_sub, {}, mach)
    res_recs = [
        (it.unit, it.slice1, it.slice0, it.slice_bytes)
        for it in res_items
        if isinstance(it, work.Switch)
    ]
    assert res_recs == syn_recs, f"resolve_op_items corrupted scale stream: {res_recs}"

    # 3c) Equal-layout scale stream in compound Scaled transfer MUST NOT drop scale work!
    dst_eq_scale = sc.Scaled(
        data=dst_compound.data,
        scale=src_compound.scale,
        format=ScaleFormat.FP8_BLOCK,
    )
    alts_eq = transfer_alternatives(src_compound, dst_eq_scale, shape, mach).items
    assert alts_eq
    for pl in alts_eq:
        # Must contain work for BOTH data (16384B) and scale (65536B) streams!
        stream_bytes = [
            it.bytes_count for it in pl.items if isinstance(it, work.Switch | work.Sram)
        ]
        assert 65536 in stream_bytes, f"equal-layout scale work dropped in plan {pl}"

    # 3d) P0.7 complete ordered work-tuple conservation across price_op and resolve_op_items.
    m_s, n_s = mp.Symbol(symbol="M", size=2), mp.Symbol(symbol="N", size=2)
    a_2 = mp.Symbol(symbol="A", size=2)
    pkt = mp.Symbol(symbol="P", size=64)
    src_it = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Pair(left=mp.Broadcast(size=2), right=m_s),
        element=mp.Pair(left=n_s, right=pkt),
    )
    dst_it = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Pair(left=a_2, right=n_s),
        element=mp.Pair(left=m_s, right=pkt),
    )
    it_meth = mt.SwitchMethod(
        tu=work.ComputeUnit.SUB, switch=mt.InterTranspose(slice1=2, slice0=1, time0=1)
    )
    op_it = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=it_meth,
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ir_it = sc.ScheduleIr(
        family="v2_c3_p07",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): src_it, sc.ValId(1): dst_it},
        body=(op_it,),
    )
    clean_items = synth_op_items(op_it, {sc.ValId(0): src_it}, dst_it, it_meth, ({}, mach))
    clean_sw = next(i for i in clean_items if isinstance(i, work.Switch))
    ctx = TilePriceCtx(0, 0, "", 1, shape, mach, Compiler())
    lc_it = LayoutChoice(MappingProxyType({sc.ValId(0): src_it}), dst_it)
    clean_visa = VisaIr(function="clean", chips=1, ops={sc.OpId(0): OpWork(clean_items)})
    clean_ticks = price_op(op_it, lc_it, it_meth, clean_visa, ctx).duration_ticks
    for bad_sw in (
        replace(clean_sw, ring_size=256, slice_bytes=8192),
        replace(clean_sw, slice_bytes=8192),
        replace(clean_sw, bytes_count=999999),
        replace(clean_sw, unit=work.ComputeUnit.MAIN),
    ):
        bad_visa = VisaIr(function="stale", chips=1, ops={sc.OpId(0): OpWork((bad_sw,))})
        got_ticks = price_op(op_it, lc_it, it_meth, bad_visa, ctx).duration_ticks
        assert got_ticks == clean_ticks, (
            f"stale {bad_sw} leaked into price_op: {got_ticks} != {clean_ticks}"
        )
        repaired = resolve_op_items(op_it, bad_visa, ir_it, {}, mach)
        rep_sw = [i for i in repaired if isinstance(i, work.Switch)]
        assert rep_sw == [clean_sw], f"stale {bad_sw} survived resolve_op_items: {rep_sw}"


def test_cluster4_p0_8_p0_10_sound_count_and_strict_wire_abi() -> None:
    """Cluster 4 (P0.8 & P0.10): Count min_start/refusal/staged carrier + strict Scaled wire ABI."""
    mach = Machine()
    one = mp.Broadcast(size=1)
    # 4a) fold_trips: Count(upper=4, off=0)..End(Row=10) MUST return 10 (min_start=0), NOT 6!
    f_start_cnt = sc.Fold(
        axis="Row",
        tile=None,
        start=Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=4, off=0),
        end=sc.End(axis="Row", off=0),
        var="r",
        carries=(),
        body=(),
    )
    assert fold_trips(f_start_cnt, {"Row": 10}, {}) == 10

    # 4b) Non-staged device DM Count carrier MUST be rejected by check(); HBM i32 accepted!
    buf = dm_box(("Group", 64), ("Dim", 16), cl=one)
    cnt_dm = sc.Dm(
        scalar=mp.Scalar.I32,
        chip=one,
        cluster=one,
        slice=one,
        element=mp.Symbol(symbol="C1", size=1),
    )
    cnt_hbm = sc.Hbm(scalar=mp.Scalar.I32, chip=one, element=mp.Symbol(symbol="C1", size=1))
    main_m = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    prod_dm = sc.Op(
        id=sc.OpId(0),
        op="Histogram",
        method=main_m,
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    body_add = sc.Op(
        id=sc.OpId(1),
        op="Add",
        method=main_m,
        args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(3),),
    )
    cnt_fold = sc.Fold(
        axis="Group",
        tile=None,
        start=sc.Start(axis="Group", off=0),
        end=Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=4, off=0),
        var="g",
        carries=(
            sc.Carry(init=sc.ValId(0), param=sc.ValId(2), result=sc.ValId(3), out=sc.ValId(4)),
        ),
        body=(body_add,),
    )
    ir_dm_cnt = sc.ScheduleIr(
        family="v2_c4_dm_cnt",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(4),),
        values={
            sc.ValId(0): buf,
            sc.ValId(1): cnt_dm,
            sc.ValId(2): buf,
            sc.ValId(3): buf,
            sc.ValId(4): buf,
        },
        body=(prod_dm, cnt_fold),
    )
    assert isinstance(ir_dm_cnt.check(), Err), "non-staged device DM Count carrier must be rejected"

    prod_hbm = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(5)),),
        outs=(sc.ValId(1),),
    )
    ir_hbm_cnt = sc.ScheduleIr(
        family="v2_c4_hbm_cnt",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(5)),
        outputs=(sc.ValId(4),),
        values={
            sc.ValId(0): buf,
            sc.ValId(1): cnt_hbm,
            sc.ValId(2): buf,
            sc.ValId(3): buf,
            sc.ValId(4): buf,
            sc.ValId(5): cnt_dm,
        },
        body=(prod_hbm, cnt_fold),
    )
    assert isinstance(ir_hbm_cnt.check(), Ok)

    # 4c) Unresolved runtime Count fold MUST NOT price as 1 constant trip or return Optimal!
    visa_cnt = VisaIr(
        function="v2_c4",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                (work.Hbm("op:0", 4, 4, work.HbmDirection.WRITE, work.Engine.TDMA),)
            ),
            sc.OpId(1): OpWork((work.Ve("op:1", 1024, 1, work.ComputeUnit.MAIN),)),
        },
    )
    prog_unres = build_program(ir_hbm_cnt, visa_cnt, Envelope(), mach)
    assert prog_unres.unresolved_counts
    out_unres = csp.solve_program(prog_unres, budget=1.0)
    assert isinstance(out_unres, csp.ModelInvalid)
    assert "RuntimeCountUnsupported" in out_unres.reason

    # With concrete Launch count in Envelope, solving succeeds with exact 4-trip cost!
    ln4 = Launch(digest=visa_cnt.digest, inputs=(Input(1, (4,)),))
    ln1 = Launch(digest=visa_cnt.digest, inputs=(Input(1, (1,)),))
    prog_c4 = build_program(ir_hbm_cnt, visa_cnt, Envelope((), (((), ln4),)), mach)
    prog_c1 = build_program(ir_hbm_cnt, visa_cnt, Envelope((), (((), ln1),)), mach)
    assert not prog_c4.unresolved_counts
    t4 = next(iter(prog_c4.parameters.op_costs[sc.OpId(1)].values()))[0].duration_ticks
    t1 = next(iter(prog_c1.parameters.op_costs[sc.OpId(1)].values()))[0].duration_ticks
    assert t4 > t1, f"4-trip Count fold priced same as 1-trip: {t4} vs {t1}"
    assert isinstance(csp.solve_program(prog_c4, budget=1.0), csp.Optimal)

    # 4c-ii) Reduced concrete-Count table: exact 0-trip work + out-of-range rejection!
    visa_red = VisaIr(
        function="v2_c4_red",
        chips=1,
        ops={sc.OpId(1): OpWork((work.Ve("op:1", 1024, 1, work.ComputeUnit.MAIN),))},
    )
    for upper, raw, exp_events, exp_ticks in (
        (0, 0, 0, 0),
        (4, 0, 0, 0),
        (4, 1, 1, 221),
        (4, 4, 4, 882),
        (4, 5, None, None),
        (4, -1, None, None),
    ):
        red_fold = sc.Fold(
            axis="Group",
            tile=None,
            start=sc.Start(axis="Group", off=0),
            end=Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=upper, off=0),
            var="g",
            carries=(
                sc.Carry(init=sc.ValId(0), param=sc.ValId(2), result=sc.ValId(3), out=sc.ValId(4)),
            ),
            body=(body_add,),
        )
        red_ir = sc.ScheduleIr(
            family=f"v2_c4_red_{upper}_{raw}",
            chips=1,
            inputs=(sc.ValId(0), sc.ValId(1)),
            outputs=(sc.ValId(4),),
            values={
                sc.ValId(0): buf,
                sc.ValId(1): cnt_hbm,
                sc.ValId(2): buf,
                sc.ValId(3): buf,
                sc.ValId(4): buf,
            },
            body=(red_fold,),
        )
        assert isinstance(red_ir.check(), Ok)
        ln_r = Launch(digest=visa_red.digest, inputs=(Input(1, (raw,)),))
        env_r = Envelope((), (((), ln_r),))
        prog_r = build_program(red_ir, visa_red, env_r, mach)
        out_r = csp.solve_program(prog_r, budget=1.0)
        if exp_ticks is None:
            assert isinstance(out_r, csp.ModelInvalid), (
                f"out-of-range ({upper}, {raw}) must return ModelInvalid, got {out_r}"
            )
            assert "RuntimeCountOutOfBounds" in out_r.reason
        else:
            ev_g = expand(red_ir, visa_red, Shape((), ln_r), machine=mach)
            assert len(ev_g.events) == exp_events, (
                f"({upper}, {raw}) expand events {len(ev_g.events)} != {exp_events}"
            )
            base_ticks = [
                r[0].duration_ticks
                for k, r in prog_r.parameters.op_costs[sc.OpId(1)].items()
                if k[1] == 0 and k[2] == 0 and not k[3]
            ]
            assert base_ticks == [exp_ticks], (
                f"({upper}, {raw}) base unhoisted ticks {base_ticks} != [{exp_ticks}]"
            )
            assert isinstance(out_r, csp.Optimal), f"({upper}, {raw}) expected Optimal, got {out_r}"
            if exp_ticks == 0:
                all_unhoisted = [
                    r[0].duration_ticks
                    for k, r in prog_r.parameters.op_costs[sc.OpId(1)].items()
                    if not k[3]
                ]
                assert all(tk == 0 for tk in all_unhoisted)
                assert out_r.primal == 0.0 and out_r.dual == 0.0
                assert out_r.solution.sequence.timings[0].period == 0
            assert isinstance(check_solution(prog_r, out_r.solution), Ok)
            assert isinstance(
                lower_derivation(red_ir, prog_r, out_r.solution, mach, envelope_bounds(env_r)), Ok
            )

    # 4d) Strict closed wire ABI: Scaled.format REQUIRED, group_* omitted on wire, Rust int bounds!
    sc_vt = scaled_dm_box(64, 512)
    raw_sc = json.loads(sc_vt.model_dump_json())
    raw_sc.pop("format", None)
    with pytest.raises(ValidationError):
        sc.Scaled.model_validate_json(json.dumps(raw_sc))

    sc_grp = sc.Scaled(
        data=sc_vt.data,
        scale=sc_vt.scale,
        format=ScaleFormat.FP8_CHANNEL,
        group_axis="K",
        group_size=128,
    )
    dumped_grp = json.loads(sc_grp.model_dump_json())
    assert set(dumped_grp.keys()) == {"kind", "data", "scale", "format"}
    with pytest.raises(ValidationError):
        sc.Scaled.model_validate_json(json.dumps({**dumped_grp, "group_axis": "K"}))

    legacy_ir = sc.ScheduleIr(
        family="v2_c4_legacy",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(0),),
        values={sc.ValId(0): sc_vt},
        body=(),
    )
    legacy_raw = json.loads(legacy_ir.model_dump_json())
    legacy_raw["values"]["0"].pop("format")
    with pytest.raises(ValidationError):
        sc.ScheduleIr.model_validate_json(json.dumps(legacy_raw))
    migrated = sc.ScheduleIr.load_legacy(json.dumps(legacy_raw))
    assert migrated == legacy_ir

    with pytest.raises(ValidationError):
        IntParam(value=2**64)
    assert IntParam(value=2**64 - 1).value == 2**64 - 1
    with pytest.raises(ValidationError):
        Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=4, off=2**63)
    with pytest.raises(ValidationError):
        Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=4, off=-(2**63) - 1)
    assert (
        Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=0, off=0).upper == 0
    )

    schema_str = export_schema()
    assert SCHEMA_FILE.read_text(encoding="utf-8") == schema_str
    schema = json.loads(schema_str)
    assert "format" in schema["$defs"]["Scaled"]["required"]


def test_cluster5_p0_9_rust_legal_4_expert_controls_and_isolated_ppn() -> None:
    """Cluster 5 (P0.9): Rust-legal 4-expert 250-op controls, 10-block witnesses, isolated PPN."""
    mach = Machine()
    comp = Compiler(enforce_ppn=True)
    for kind, builder in (("moe", build_moe_control), ("gdn", build_gdn_control)):
        ir, visa, env = builder(10, 2)
        assert isinstance(ir.check(), Ok)
        ops = collect_ops(ir.body)
        assert len(ops) == 250
        rs = emit_rust(ir)
        assert "Direct<Main, Fp8Block>" not in rs, (
            f"{kind} emitted 4-arg Direct<Main,Fp8Block> on 2-arg Scaled"
        )
        if kind == "moe":
            assert sum(1 for op in ops if op.op == "SwiGlu") == 40, (
                "MoE must have 4 experts/block (40 total)"
            )
        for op in ops:
            in_vals = [ir.values[a.val] for a in op.args if isinstance(a, sc.Val)]
            out_vals = [ir.values[o] for o in op.outs]
            if op.op == "Normalize":
                assert len(in_vals) == 2 and all(isinstance(v, sc.Dm) for v in in_vals), (
                    f"{kind} {op.tag} Normalize must take (input: Dm, gain: Dm)"
                )
                x_v, g_v, o_v = in_vals[0], in_vals[1], out_vals[0]
                assert isinstance(x_v, sc.Dm) and isinstance(g_v, sc.Dm) and isinstance(o_v, sc.Dm)
                assert x_v.slice == g_v.slice == o_v.slice, (
                    f"{kind} {op.tag} Normalize Slice mismatch: {x_v.slice} vs {g_v.slice}"
                )
            if op.op == "Rotary":
                assert (
                    len(in_vals) == 3
                    and isinstance(in_vals[0], sc.Dm)
                    and in_vals[0].scalar is mp.Scalar.BF16
                    and isinstance(in_vals[1], sc.Vrf)
                    and in_vals[1].scalar is mp.Scalar.F32
                    and isinstance(in_vals[2], sc.Vrf)
                    and in_vals[2].scalar is mp.Scalar.F32
                ), f"{kind} {op.tag} Rotary must take (Dm BF16, Vrf F32, Vrf F32)"
                x_v, c_v, s_v, o_v = in_vals[0], in_vals[1], in_vals[2], out_vals[0]
                assert isinstance(x_v, sc.Dm) and isinstance(c_v, sc.Vrf)
                assert isinstance(s_v, sc.Vrf) and isinstance(o_v, sc.Dm)
                assert x_v.slice == c_v.slice == s_v.slice == o_v.slice, (
                    f"{kind} {op.tag} Rotary Slice mismatch: {x_v.slice} vs {c_v.slice}"
                )
                assert isinstance(x_v.element, mp.Pair) and isinstance(
                    x_v.element.right, mp.Symbol
                ), f"{kind} {op.tag} Rotary trailing factor must be whole-head Symbol"
                assert (
                    isinstance(op.params[0], AxisParam) and op.params[0].axis == x_v.element.right
                )
            if op.op == "SwiGlu":
                g_v, u_v, o_v = in_vals[0], in_vals[1], out_vals[0]
                assert isinstance(g_v, sc.Dm) and isinstance(u_v, sc.Dm) and isinstance(o_v, sc.Dm)
                assert g_v.slice == u_v.slice == o_v.slice
                assert g_v.element == u_v.element == o_v.element
            if op.is_contract and len(in_vals) == 2:
                # K axis sizes on both operands must match!
                k0 = next(
                    (sz for k, sz in in_vals[0].axis_sizes().items() if k.startswith("K")), None
                )
                k1 = next(
                    (sz for k, sz in in_vals[1].axis_sizes().items() if k.startswith("K")), None
                )
                assert k0 == k1, f"{kind} {op.tag} K mismatch: {k0} vs {k1}"
                if isinstance(in_vals[0], sc.Scaled) and isinstance(in_vals[1], sc.Scaled):
                    a_d, w_d = in_vals[0].data, in_vals[1].data
                    assert isinstance(a_d, sc.Trf | sc.Dm) and isinstance(w_d, sc.Dm)
                    assert a_d.slice == w_d.slice, (
                        f"{kind} {op.tag} Scaled Slice mismatch: {a_d.slice} vs {w_d.slice}"
                    )
            if op.is_transfer and in_vals and op.outs:
                src_v, dst_v = in_vals[0], ir.values[op.outs[0]]
                s_h = src_v.data if isinstance(src_v, sc.Scaled) else src_v
                d_d = dst_v.data if isinstance(dst_v, sc.Scaled) else dst_v
                if isinstance(s_h, sc.Hbm) and isinstance(d_d, sc.Dm):
                    sn = next((sz for k, sz in s_h.axis_sizes().items() if k.startswith("N")), None)
                    dn = next((sz for k, sz in d_d.axis_sizes().items() if k.startswith("N")), None)
                    assert sn is not None and dn is not None and sn % dn == 0, (
                        f"{kind} {op.tag} HBM N={sn} not divisible by DM N={dn}"
                    )

        prog = build_program(ir, visa, env, mach, BuildConfig(compiler=comp))
        witness = make_serial_witness(ir, prog)
        assert witness.sequence.tiles == {0: 64}
        chk = check_solution(prog, witness)
        assert isinstance(chk, Ok), f"{kind} 250-op base witness failed check_solution: {chk}"
        bounds = envelope_bounds(env)
        low = lower_derivation(ir, prog, witness, mach, bounds)
        assert isinstance(low, Ok), f"{kind} 250-op base witness failed lower_derivation: {low}"
        assert all(isinstance(st, rw.Reorder) for st in low.value.steps)
        assert low.value.value == ir

    # Isolated PPN-only perturbation: DM & SliceDM limits UNCHANGED, ONLY DM_PPN tightened!
    ir_1, visa_1, env_1 = build_moe_control(1, 2)
    prog_1 = build_program(ir_1, visa_1, env_1, mach, BuildConfig(compiler=comp))
    wit_1 = make_serial_witness(ir_1, prog_1)
    assert isinstance(check_solution(prog_1, wit_1), Ok)
    ppn_id = int(ResourceId.DM_PPN)
    tight_limits = {**prog_1.parameters.resource_limits, ppn_id: 2}
    tight_cons = tuple(
        replace(c, limit=2) if isinstance(c, Capacity) and c.resource == ppn_id else c
        for c in prog_1.constraints
    )
    prog_ppn_only = replace(
        prog_1,
        parameters=replace(prog_1.parameters, resource_limits=tight_limits),
        constraints=tight_cons,
    )
    bad_chk = check_solution(prog_ppn_only, wit_1)
    assert isinstance(bad_chk, Err)
    assert all(f"r{ppn_id}" in v.reason for v in bad_chk.error.items), (
        f"expected ONLY r{ppn_id} (DM_PPN) violation, got: {bad_chk.error.items}"
    )
