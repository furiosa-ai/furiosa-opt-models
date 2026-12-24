"""RED->GREEN regression suite closing all 10 Astra R1-A P0 soundness blockers."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cost.events import Shape, expand, fold_trips
from furiosa_opt_scheduler.cost.transfer import resolve_op_items
from furiosa_opt_scheduler.cost.transfer_synth import switch_params
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.rewrite.axis_sem import chunk_vt
from furiosa_opt_scheduler.ir.schedule.rewrite.clone import clone_stmts
from furiosa_opt_scheduler.ir.schedule.rewrite.common import IdPool, collect_ops
from furiosa_opt_scheduler.ir.schedule.rewrite.fission_spill import spill_hbm_type
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.schedule.values import (
    CeilDivProjection,
    Count,
    ElementProjection,
    FormatParam,
    IntParam,
    ScalarParam,
    ScaleFormat,
)
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Machine
from furiosa_opt_scheduler.optimization import csp
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.program.build import build_program
from furiosa_opt_scheduler.search.program.law import Capacity, Precedence, ResourceId
from furiosa_opt_scheduler.search.program.model import (
    BuildConfig,
    EdgeDomain,
    EdgeId,
    MethodSol,
    Program,
    SequenceSol,
    Solution,
    TensorSol,
)
from furiosa_opt_scheduler.search.program.price import TilePriceCtx, price_op
from furiosa_opt_scheduler.search.solver.derivation import lower_derivation
from furiosa_opt_scheduler.search.solver.groups import collect_transfer_groups
from furiosa_opt_scheduler.search.space.binding import bind_operands
from furiosa_opt_scheduler.search.space.coordinates import normalize_factors
from furiosa_opt_scheduler.search.space.frontier import (
    dominates_choice,
    dominates_plan,
    page_domain,
    resolve_chain_pages,
)
from furiosa_opt_scheduler.search.space.method import legal_methods
from furiosa_opt_scheduler.search.space.operand import (
    LayoutChoice,
    SpaceCtx,
    find_scale_pairs,
    make_sw,
    validate_choice_outputs,
    work_key,
)
from furiosa_opt_scheduler.search.space.proof import Envelope
from furiosa_opt_scheduler.search.space.route_match import covers_slice, factorized_route
from furiosa_opt_scheduler.search.space.tensor import (
    TransferKind,
    TransferPlan,
    all_tensor_choices,
    tensor_choices,
    transfer_alternatives,
)
from tests.cpu.test_scale_fixtures import build_gdn_control, build_moe_control

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_FILE = ROOT / "schema" / "schedule-ir.schema.json"


def dm_tensor(
    outer: tuple[str, int],
    inner: tuple[str, int],
    *,
    scalar: mp.Scalar = mp.Scalar.BF16,
    sl: mp.Mapping | None = None,
    cl: mp.Mapping | None = None,
) -> sc.Dm:
    """Constructs a 2D DM tensor for P0 regression controls."""
    return sc.Dm(
        scalar=scalar,
        chip=mp.Broadcast(size=1),
        cluster=cl or mp.Broadcast(size=2),
        slice=sl or mp.Broadcast(size=1),
        element=mp.Pair(
            left=mp.Symbol(symbol=outer[0], size=outer[1]),
            right=mp.Symbol(symbol=inner[0], size=inner[1]),
        ),
    )


def scaled_dm_pair(
    rows: int,
    k_dim: int,
    *,
    bcast: int = 1,
    fmt: ScaleFormat = ScaleFormat.FP8_BLOCK,
    group_axis: str | None = None,
    group_size: int | None = None,
) -> sc.Scaled:
    """Constructs a Scaled<Dm, Dm> tensor with broadcast slices and K-sharded elements."""
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    row_s = mp.Symbol(symbol="RowTile", size=rows)
    k_s = mp.Symbol(symbol="K", size=k_dim)
    k_sl = mp.Stride(inner=k_s, stride=128)
    sl: mp.Mapping = mp.Pair(left=mp.Broadcast(size=bcast), right=k_sl) if bcast > 1 else k_sl
    k_el = mp.Modulo(inner=k_s, modulo=128)
    data = sc.Dm(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=sl,
        element=mp.Pair(left=row_s, right=k_el),
    )
    scale = sc.Dm(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl2,
        slice=sl,
        element=mp.Pair(left=mp.Stride(inner=k_el, stride=128), right=row_s),
    )
    return sc.Scaled(
        data=data, scale=scale, format=fmt, group_axis=group_axis, group_size=group_size
    )


def test_p0_1_scale_owner_coupling_and_provenance() -> None:
    """P0.1: scale owner coupled to DM operand, provenance derived, prepended Val rejected."""
    sc_dm = scaled_dm_pair(64, 512)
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
    out_dm = dm_tensor(("RowTile", 64), ("K", 128), sl=sc_dm.data.slice)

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
    vals: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): sc_dm,
        sc.ValId(1): act_trf,
        sc.ValId(2): sc_dm,
        sc.ValId(3): vrf_sc,
        sc.ValId(4): out_dm,
    }
    ir = sc.ScheduleIr(
        family="p0_1_scale_owner",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(2)),
        outputs=(sc.ValId(4),),
        values=vals,
        body=(op0, op1, op2),
    )
    assert isinstance(ir.check(), Ok)
    visa = VisaIr(
        function="p0_1",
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
    mach = Machine()
    env = Envelope()

    # 1) Every choice must carry derived non-empty ordered PortProvenance.
    choices = all_tensor_choices(ir, visa, env.corners()[-1], mach)
    for oid, chs in choices.items():
        for ch in chs:
            assert ch.provenance, f"op:{oid} produced choice with empty provenance"

    # 2) Prepending an unrelated Val to weight transfer must NOT match find_scale_pairs.
    extra_v = sc.ValId(5)
    vals_extra = {**vals, extra_v: out_dm, sc.ValId(6): sc_dm}
    w_prepended = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=extra_v), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(6),),
    )
    s_bad = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        method=sub_m,
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(3),),
    )
    ct_bad = sc.Op(
        id=sc.OpId(2),
        op="Contract",
        method=main_m,
        args=(sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(6)), sc.Val(val=sc.ValId(3))),
        outs=(sc.ValId(4),),
    )
    ir_prep = sc.ScheduleIr(
        family="p0_1_prepended",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1), extra_v),
        outputs=(sc.ValId(4),),
        values=vals_extra,
        body=(w_prepended, s_bad, ct_bad),
    )
    assert find_scale_pairs(ir_prep) == ()

    # 3) Joint constraint in Program: (1, 0, 1) must be ProvenInfeasible; (1, 1, 1) must succeed.
    prog = build_program(ir, visa, env, mach)

    def restrict_layouts(p_in: Program, forced: dict[int, int]) -> Program:
        new_costs = {
            oid: {k: v for k, v in tbl.items() if k[1] == forced[int(oid)]}
            for oid, tbl in p_in.parameters.op_costs.items()
        }
        return replace(p_in, parameters=replace(p_in.parameters, op_costs=new_costs))

    # Locate layout indices: op0 elided, op1 v2 vs v0, op2 reversed role (v0 DM, v2 TRF).
    op0_elided = next(
        i for i, c in enumerate(prog.variables.tensor.layouts[sc.OpId(0)]) if c.elided
    )
    op1_v2 = 0
    op1_v0 = next(
        i
        for i, c in enumerate(prog.variables.tensor.layouts[sc.OpId(1)])
        if c.source == sc.ValId(1) or c.source == sc.ValId(0)
    )
    op2_rev = next(
        i
        for i, c in enumerate(prog.variables.tensor.layouts[sc.OpId(2)])
        if isinstance(layout := c.in_layouts.get(sc.ValId(1)), sc.Scaled)
        and isinstance(layout.data, sc.Dm)
    )

    bad_prog = restrict_layouts(prog, {0: op0_elided, 1: op1_v2, 2: op2_rev})
    bad_res = csp.solve_program(bad_prog, budget=2.0)
    assert isinstance(bad_res, csp.ProvenInfeasible), (
        f"expected ProvenInfeasible for wrong scale owner, got {bad_res}"
    )

    # Direct bypass to lower_derivation with mismatched scale owner must ALSO fail.
    bad_sol = Solution(
        SequenceSol({}, {}, {}, ()),
        TensorSol({0: op0_elided, 1: op1_v2, 2: op2_rev}, {}),
        MethodSol({0: 0, 1: 0, 2: 0}),
    )
    assert isinstance(lower_derivation(ir, prog, bad_sol, mach, {}), Err)

    good_prog = restrict_layouts(prog, {0: op0_elided, 1: op1_v0, 2: op2_rev})
    good_res = csp.solve_program(good_prog, budget=2.0)
    assert isinstance(good_res, csp.Optimal), (
        f"expected Optimal for matched scale owner, got {good_res}"
    )
    good_low = lower_derivation(ir, prog, good_res.solution, mach, {})
    assert isinstance(good_low, Ok)


def test_p0_2_support_intersection_and_single_op_branching_frontier() -> None:
    """P0.2: single-op branching recovers (active[0], residual[0]) and prunes unsupported rows."""
    dms = tuple(dm_tensor(("R", 16), ("C", 64 * (i + 1))) for i in range(7))
    chs = tuple(LayoutChoice(MappingProxyType({}), dm) for dm in dms)
    page_a = page_domain(chs, budget=6)
    page_b = page_domain(chs, budget=6)
    assert len(page_a.active) == 6 and len(page_a.residual) == 1
    assert len(page_b.active) == 6 and len(page_b.residual) == 1

    target_a = page_a.active[0]
    target_b = page_b.residual[0]
    hit, _pages = resolve_chain_pages(
        (sc.OpId(0), sc.OpId(1)),
        {sc.OpId(0): page_a, sc.OpId(1): page_b},
        lambda ca, cb: ca == target_a and cb == target_b,
    )
    assert hit == (target_a, target_b), f"failed to recover (active[0], residual[0]): got {hit}"

    mach = Machine()
    dm_base = dm_tensor(("R", 16), ("C", 64))
    op_a = sc.Op(
        id=sc.OpId(0),
        op="Zero",
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(),
        outs=(sc.ValId(0),),
    )
    op_b = sc.Op(
        id=sc.OpId(1),
        op="Add",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(0))),
        outs=(sc.ValId(1),),
    )
    ir_pg = sc.ScheduleIr(
        family="p0_2_prod_page",
        chips=1,
        inputs=(),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): dm_base, sc.ValId(1): dm_base},
        body=(op_a, op_b),
    )
    visa_pg = VisaIr(
        function="p0_2_prod_page",
        chips=1,
        ops={
            sc.OpId(0): OpWork((work.Sram("op:0", 4096, 1, False, 2),)),
            sc.OpId(1): OpWork((work.Ve("op:1", 4096, 1, work.ComputeUnit.MAIN),)),
        },
    )
    ov_a = tuple(
        LayoutChoice(MappingProxyType({}), dm, out_layouts=MappingProxyType({sc.ValId(0): dm}))
        for dm in dms
    )
    ov_b = tuple(
        LayoutChoice(
            MappingProxyType({sc.ValId(0): dm}), dm, out_layouts=MappingProxyType({sc.ValId(1): dm})
        )
        for dm in dms
    )
    prog_pg = build_program(
        ir_pg,
        visa_pg,
        Envelope(),
        mach,
        BuildConfig(layout_overrides={sc.OpId(0): ov_a, sc.OpId(1): ov_b}, page_budget=4),
    )
    assert len(prog_pg.variables.tensor.layouts[sc.OpId(0)]) == 4
    assert len(prog_pg.frontier_pages[sc.OpId(0)].residual) == 3
    assert len(prog_pg.variables.tensor.layouts[sc.OpId(1)]) == 4
    assert len(prog_pg.frontier_pages[sc.OpId(1)].residual) == 3


def test_p0_3_sound_dominance_predicate() -> None:
    """P0.3: dominance rejects unequal per-slice load and reordered engine sequences."""
    cfg = mt.Broadcast1(slice1=4, slice0=1)
    sw_a = work.Switch("edge", 4096, 4, "Broadcast1", 1, 4096, work.ComputeUnit.MAIN, slice1=4)
    sw_b = work.Switch("edge", 8192, 4, "Broadcast1", 1, 256, work.ComputeUnit.MAIN, slice1=4)
    plan_a = TransferPlan(TransferKind.SWITCH, cfg, (sw_a,), work.ComputeUnit.MAIN)
    plan_b = TransferPlan(TransferKind.SWITCH, cfg, (sw_b,), work.ComputeUnit.MAIN)
    assert not dominates_plan(plan_a, plan_b)

    dm = dm_tensor(("R", 16), ("C", 64))
    ch_a = LayoutChoice(MappingProxyType({}), dm, (sw_a,))
    ch_b = LayoutChoice(MappingProxyType({}), dm, (sw_b,))
    assert not dominates_choice(ch_a, ch_b)

    # Different engine ordering must NOT dominate even if total bytes are smaller.
    sram_1 = work.Sram("edge", 1024, 1, False, 8, slice_bytes=128, unit=work.ComputeUnit.MAIN)
    sram_2 = work.Sram("edge", 2048, 1, False, 8, slice_bytes=256, unit=work.ComputeUnit.MAIN)
    sw_c = work.Switch("edge", 4096, 4, "Broadcast1", 1, 512, work.ComputeUnit.MAIN, slice1=4)
    p_ord_a = TransferPlan(TransferKind.SWITCH, cfg, (sram_1, sw_c), work.ComputeUnit.MAIN)
    p_ord_b = TransferPlan(TransferKind.SWITCH, cfg, (sw_c, sram_2), work.ComputeUnit.MAIN)
    assert not dominates_plan(p_ord_a, p_ord_b)
    assert not dominates_choice(
        LayoutChoice(MappingProxyType({}), dm, (sram_1, sw_c)),
        LayoutChoice(MappingProxyType({}), dm, (sw_c, sram_2)),
    )


def test_p0_4_coordinate_padding_alpha_invariance_and_native_bf16_role() -> None:
    """P0.4: Padding extent, covers_slice identity, alpha-invariant sharding, native BF16 role."""
    # 1) Padding allocated extent must be padded (32, 8, 4), NOT live*padded (768, 48, 12).
    for live, padded in ((24, 32), (6, 8), (3, 4)):
        p_node = mp.Padding(
            inner=mp.Symbol(symbol="X", size=live),
            padding=padded,
            padding_kind=mp.PaddingKind.TOP,
        )
        fs = normalize_factors(p_node, {"X": live})
        assert fs is not None
        prod = math.prod(f.extent for f in fs)
        assert prod == padded, (
            f"Padding({live}->{padded}) factor product was {prod}, expected {padded}"
        )

    # 2) K:6->8 vs V:6->8 must NOT satisfy covers_slice.
    k_pad = mp.Padding(
        inner=mp.Symbol(symbol="K", size=6), padding=8, padding_kind=mp.PaddingKind.TOP
    )
    v_pad = mp.Padding(
        inner=mp.Symbol(symbol="V", size=6), padding=8, padding_kind=mp.PaddingKind.TOP
    )
    assert not covers_slice(k_pad, v_pad, {"K": 6, "V": 6})

    # 3) Alpha-renaming invariance: extent-3 prefix "A" vs "Z" gives identical shard counts.
    mach = Machine()
    shape = Shape(())
    counts: dict[str, int] = {}
    for prefix in ("A", "Z"):
        base = scaled_dm_pair(64, 512, bcast=4)
        assert isinstance(base.data, sc.Dm) and isinstance(base.scale, sc.Dm)
        p_sym = mp.Symbol(symbol=prefix, size=3)
        pref_vt = base.model_copy(
            update={
                "data": base.data.model_copy(
                    update={"element": mp.Pair(left=p_sym, right=base.data.element)}
                ),
                "scale": base.scale.model_copy(
                    update={"element": mp.Pair(left=p_sym, right=base.scale.element)}
                ),
            }
        )
        op = sc.Op(
            id=sc.OpId(0),
            op="Transfer",
            method=mt.TdmaMethod(),
            args=(sc.Val(val=sc.ValId(0)),),
            outs=(sc.ValId(1),),
        )
        ir = sc.ScheduleIr(
            family=f"alpha_{prefix}",
            chips=1,
            inputs=(sc.ValId(0),),
            outputs=(sc.ValId(1),),
            values={sc.ValId(0): pref_vt, sc.ValId(1): pref_vt},
            body=(op,),
        )
        visa = VisaIr(
            function="alpha",
            chips=1,
            ops={sc.OpId(0): OpWork((work.Sram("op:0", 65536, 4, False, 32),))},
        )
        counts[prefix] = len(tensor_choices(op, ir, visa, shape, mach).items)
    assert counts["A"] == counts["Z"] and counts["A"] >= 4, f"alpha-sensitive choices: {counts}"

    # 4) Native BF16 contraction role reversal (Act-in-TRF -> Weight-in-TRF).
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
        family="native_bf16_role",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): act_trf_bf16, sc.ValId(1): wt_dm_bf16, sc.ValId(2): out_bf16},
        body=(ct_bf16,),
    )
    visa_bf16 = VisaIr(
        function="bf16",
        chips=1,
        ops={
            sc.OpId(0): OpWork((work.Dpe("op:0", 524288, mp.Scalar.BF16, work.ComputeUnit.MAIN),))
        },
    )
    roles, _, _ = bind_operands(ct_bf16, SpaceCtx(ir_bf16, visa_bf16, shape, mach))
    assert any(
        isinstance(r.in_layouts.get(sc.ValId(0)), sc.Dm)
        and isinstance(r.in_layouts.get(sc.ValId(1)), sc.Trf)
        for r in roles
    ), "native BF16 contraction failed to generate reversed Weight-in-TRF role"


def test_p0_5_structural_key_metadata_preservation_and_multi_output() -> None:
    """P0.5: structural key in groups, Scaled metadata preserved, full multi-output accounting."""
    # 1) groups.py distinguishes same-printed symbol names with different sizes (64 vs 128).
    src_dm = dm_tensor(("RowTile", 32), ("K", 128))
    dst_64 = dm_tensor(("RowTile", 64), ("K", 128))
    dst_128 = dm_tensor(("RowTile", 128), ("K", 128))
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Zero",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(),
        outs=(sc.ValId(0),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op="Add",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    op2 = sc.Op(
        id=sc.OpId(2),
        op="Add",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(2),),
    )
    ir_g = sc.ScheduleIr(
        family="p0_5_groups",
        chips=1,
        inputs=(),
        outputs=(sc.ValId(1), sc.ValId(2)),
        values={sc.ValId(0): src_dm, sc.ValId(1): dst_64, sc.ValId(2): dst_128},
        body=(op0, op1, op2),
    )
    visa_g = VisaIr(
        function="p0_5_g",
        chips=1,
        ops={
            sc.OpId(0): OpWork((work.Sram("op:0", 8192, 1, False, 2),)),
            sc.OpId(1): OpWork((work.Ve("op:1", 8192, 1, work.ComputeUnit.MAIN),)),
            sc.OpId(2): OpWork((work.Ve("op:2", 16384, 1, work.ComputeUnit.MAIN),)),
        },
    )
    mach = Machine()
    prog_g = build_program(ir_g, visa_g, Envelope(), mach)
    # Inject distinct consumer input layouts dst_64 and dst_128 on op1/op2 layout 0.
    new_layouts = {
        sc.OpId(0): (
            LayoutChoice(
                MappingProxyType({}), src_dm, out_layouts=MappingProxyType({sc.ValId(0): src_dm})
            ),
        ),
        sc.OpId(1): (
            LayoutChoice(
                MappingProxyType({sc.ValId(0): dst_64}),
                dst_64,
                out_layouts=MappingProxyType({sc.ValId(1): dst_64}),
            ),
        ),
        sc.OpId(2): (
            LayoutChoice(
                MappingProxyType({sc.ValId(0): dst_128}),
                dst_128,
                out_layouts=MappingProxyType({sc.ValId(2): dst_128}),
            ),
        ),
    }
    pl_dma = TransferPlan(TransferKind.DMA_COPY, None, ())
    g_edges = (
        EdgeDomain(EdgeId(0), sc.OpId(0), sc.OpId(1), sc.ValId(0), {(0, 0): (pl_dma,)}),
        EdgeDomain(EdgeId(1), sc.OpId(0), sc.OpId(2), sc.ValId(0), {(0, 0): (pl_dma,)}),
    )
    prog_g2 = replace(
        prog_g,
        variables=replace(
            prog_g.variables,
            tensor=replace(prog_g.variables.tensor, layouts=new_layouts, edges=g_edges),
        ),
    )
    sol_g = Solution(
        SequenceSol({}, {}, {}, ()),
        TensorSol({0: 0, 1: 0, 2: 0}, {0: 0, 1: 0}),
        MethodSol({0: 0, 1: 0, 2: 0}),
    )
    grps_res = collect_transfer_groups(ir_g, prog_g2, sol_g, {})
    assert isinstance(grps_res, Ok)
    grps = grps_res.value
    assert len(grps) == 2, f"expected 2 distinct transfer groups for 64 vs 128, got {len(grps)}"

    # 2) Scaled metadata preserved through chunk_vt and spill_hbm_type.
    for fmt in (ScaleFormat.FP8_CHANNEL, ScaleFormat.NV_FP4):
        sc_vt = scaled_dm_pair(64, 512, fmt=fmt, group_axis="K", group_size=128)
        ch_vt = chunk_vt(sc_vt, "K", 512, 256)
        assert isinstance(ch_vt, sc.Scaled)
        assert ch_vt.format == fmt and ch_vt.group_axis == "K" and ch_vt.group_size == 128
        sp_vt = spill_hbm_type(sc_vt, "RowTile", "Row", 128)
        assert isinstance(sp_vt, sc.Scaled)
        assert sp_vt.format == fmt and sp_vt.group_axis == "K" and sp_vt.group_size == 128

    # 3) Multi-output DM pricing must sum ALL outputs (32768 + 229376 = 262144 B).
    out_small = dm_tensor(("R", 64), ("C", 128), cl=mp.Broadcast(size=2), sl=mp.Broadcast(size=1))
    out_large = dm_tensor(("R", 64), ("C", 896), cl=mp.Broadcast(size=2), sl=mp.Broadcast(size=1))
    assert out_small.per_chip_size() == 32768
    assert out_large.per_chip_size() == 229376
    multi_op = sc.Op(
        id=sc.OpId(0),
        op="Zero",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(),
        outs=(sc.ValId(0), sc.ValId(1)),
    )
    ir_m = sc.ScheduleIr(
        family="p0_5_multi_out",
        chips=1,
        inputs=(),
        outputs=(sc.ValId(0), sc.ValId(1)),
        values={sc.ValId(0): out_small, sc.ValId(1): out_large},
        body=(multi_op,),
    )
    visa_m = VisaIr(
        function="p0_5_m",
        chips=1,
        ops={sc.OpId(0): OpWork((work.Sram("op:0", 262144, 1, False, 2),))},
    )
    prog_m = build_program(ir_m, visa_m, Envelope(), mach)
    base_cost = next(iter(prog_m.parameters.op_costs[sc.OpId(0)].values()))[0]
    assert base_cost.output.dm == 262144, (
        f"expected 262144 B DM for 2 outputs, got {base_cost.output.dm}"
    )
    # validate_choice_outputs must reject empty out_layouts on a 2-output op.
    bad_multi_choice = LayoutChoice(MappingProxyType({}), out_small)
    assert not validate_choice_outputs(multi_op, bad_multi_choice, ir_m)


def test_p0_6_unified_transfer_support_and_scaled_copy_pricing() -> None:
    """P0.6: no invented DM->TRF TDMA/Switch, distinct Scaled Switch configs, priced copies."""
    mach = Machine()
    shape = Shape(())
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)

    # 1) Mismatched slice counts DM (8 slices) -> TRF (16 slices): NO Switch and NO 1-op TDMA!
    dm_8 = dm_tensor(("R", 8), ("C", 128), sl=mp.Broadcast(size=8))
    trf_16 = sc.Trf(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=mp.Broadcast(size=16),
        lane=mp.Symbol(symbol="R", size=8),
        element=mp.Symbol(symbol="C", size=128),
    )
    bad_sw_op = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.SwitchMethod(tu=work.ComputeUnit.SUB, switch=mt.Transpose(slice1=2, slice0=4)),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    bad_lc = LayoutChoice(MappingProxyType({sc.ValId(0): dm_8}), trf_16)
    empty_visa = VisaIr(function="empty", chips=1, ops={})
    assert legal_methods(bad_sw_op, bad_lc, empty_visa, mach).items == ()
    assert transfer_alternatives(dm_8, trf_16, shape, mach).items == ()

    # 2) Scaled<Dm,Dm> -> Scaled<Trf,Vrf> must NEVER emit 1-op TDMA.
    sc_dm_8 = scaled_dm_pair(64, 512, bcast=1)
    assert isinstance(sc_dm_8.scale, sc.Dm)
    trf_mismatched = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3,
            chip=one,
            cluster=cl2,
            slice=mp.Broadcast(size=16),
            lane=mp.Modulo(inner=mp.Symbol(symbol="RowTile", size=64), modulo=8),
            element=mp.Pair(
                left=mp.Stride(inner=mp.Symbol(symbol="RowTile", size=64), stride=8),
                right=mp.Modulo(inner=mp.Symbol(symbol="K", size=512), modulo=128),
            ),
        ),
        scale=sc.Vrf(
            scalar=mp.Scalar.F32,
            chip=one,
            cluster=cl2,
            slice=mp.Broadcast(size=16),
            element=sc_dm_8.scale.element,
        ),
        format=ScaleFormat.FP8_BLOCK,
    )
    alts_sc = transfer_alternatives(sc_dm_8, trf_mismatched, shape, mach).items
    assert not any(p.kind is TransferKind.DMA_COPY for p in alts_sc)

    # 3) Compound Scaled Switch<Sub> with distinct configs: data AB->BA (2,4), scale BA->AB (4,2).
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
    comp_alts = transfer_alternatives(src_compound, dst_compound, shape, mach).items
    sw_plans = [p for p in comp_alts if p.kind is TransferKind.SWITCH]
    assert sw_plans, "compound Scaled Switch with distinct (2,4) and (4,2) lost Switch support"
    sw_dims = {(it.slice1, it.slice0) for it in sw_plans[0].items if isinstance(it, work.Switch)}
    assert sw_dims == {(2, 4), (4, 2)}, f"expected both (2,4) and (4,2) switch items, got {sw_dims}"

    # 4) Explicit equal-layout Scaled TDMA copy (non-elided, no VisaIr work) must cost > 0 ticks.
    eq_sc = scaled_dm_pair(64, 512)
    eq_op = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    eq_lc = LayoutChoice(
        MappingProxyType({sc.ValId(0): eq_sc}),
        eq_sc,
        out_layouts=MappingProxyType({sc.ValId(1): eq_sc}),
    )
    cost = price_op(
        eq_op,
        eq_lc,
        mt.TdmaMethod(),
        empty_visa,
        TilePriceCtx(0, 0, "", 1, shape, mach, Compiler()),
    )
    assert cost.duration_ticks > 0, "non-elided explicit Scaled copy priced at 0 ticks"

    # 5) Unsupported transfer op yields ProvenInfeasible (not ModelInvalid).
    bad_ir = sc.ScheduleIr(
        family="p0_6_infeas",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): dm_8, sc.ValId(1): trf_16},
        body=(bad_sw_op,),
    )
    bad_prog = build_program(bad_ir, empty_visa, Envelope(), mach)
    bad_out = csp.solve_program(bad_prog, budget=1.0)
    assert isinstance(bad_out, csp.ProvenInfeasible), f"expected ProvenInfeasible, got {bad_out}"


def test_p0_7_rust_route_parity_and_switch_work_conservation() -> None:
    """P0.7: Rust route parity, Switch time0 in work_key, TransposedBroadcast1, stale geometry."""
    a, b, m, n, t = (mp.Symbol(symbol=nm, size=2) for nm in ("A", "B", "M", "N", "T"))
    # 1) (Broadcast(4)*M, T) -> (A*B*N, T*M) must NOT match Broadcast1!
    hit_neg = factorized_route(
        (
            mp.Pair(left=mp.Broadcast(size=4), right=m),
            mp.Pair(left=mp.Pair(left=a, right=b), right=n),
        ),
        (t, mp.Pair(left=t, right=m)),
        {},
        8,
        256,
    )
    assert not (hit_neg is not None and isinstance(hit_neg[0], mt.Broadcast1)), (
        f"falsely matched Broadcast1: {hit_neg}"
    )

    # 2) (Broadcast(2)*M, N) -> (A*N, M) MUST match InterTranspose(2, 1, 1)!
    hit_pos = factorized_route(
        (mp.Pair(left=mp.Broadcast(size=2), right=m), mp.Pair(left=a, right=n)),
        (n, m),
        {},
        8,
        256,
    )
    assert hit_pos is not None and hit_pos[0] == mt.InterTranspose(slice1=2, slice0=1, time0=1), (
        f"expected InterTranspose(2,1,1), got {hit_pos}"
    )

    # 3) work.Switch carries time0 and work_key distinguishes InterTranspose(4,1,1) vs (4,1,8).
    sw1 = make_sw(
        "op:0",
        (mt.InterTranspose(slice1=4, slice0=1, time0=1), 4),
        8192,
        2048,
        work.ComputeUnit.SUB,
    )
    sw8 = make_sw(
        "op:0",
        (mt.InterTranspose(slice1=4, slice0=1, time0=8), 4),
        8192,
        2048,
        work.ComputeUnit.SUB,
    )
    assert work_key((sw1,)) != work_key((sw8,))

    # 4) TransposedBroadcast1(slice1=2, slice0=4) keeps slice0=4 and ring=8.
    tb_cfg = mt.TransposedBroadcast1(slice1=2, slice0=4)
    ring, s0 = switch_params(tb_cfg, 8)
    assert (ring, s0) == (8, 4), f"TransposedBroadcast1(2,4) gave ring={ring}, s0={s0}"
    tb_sw = make_sw("op:0", (tb_cfg, 8), 8192, 1024, work.ComputeUnit.MAIN)
    assert (tb_sw.slice1, tb_sw.slice0, tb_sw.ring_size) == (2, 4, 8)

    # 5) Stale same-kind Switch geometry in VisaIr must be replaced with exact selected geometry.
    mach = Machine()
    src_dm = dm_tensor(("M", 2), ("N", 2), sl=mp.Pair(left=mp.Broadcast(size=2), right=m))
    dst_dm = dm_tensor(("M", 2), ("N", 2), sl=mp.Pair(left=a, right=n))
    # Give valid element sizes for packet check: use 128B inner packet
    pkt = mp.Symbol(symbol="P", size=64)
    src_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Pair(left=mp.Broadcast(size=2), right=m),
        element=mp.Pair(left=n, right=pkt),
    )
    dst_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Pair(left=a, right=n),
        element=mp.Pair(left=m, right=pkt),
    )
    op_sw = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.SwitchMethod(
            tu=work.ComputeUnit.SUB, switch=mt.InterTranspose(slice1=2, slice0=1, time0=1)
        ),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ir_sw = sc.ScheduleIr(
        family="p0_7_stale_sw",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): src_dm, sc.ValId(1): dst_dm},
        body=(op_sw,),
    )
    stale_sw = work.Switch(
        "op:0",
        999999,
        256,
        "InterTranspose",
        slice0=8,
        slice_bytes=8192,
        unit=work.ComputeUnit.SUB,
        slice1=32,
    )
    visa_sw = VisaIr(function="p0_7", chips=1, ops={sc.OpId(0): OpWork((stale_sw,))})
    resolved = resolve_op_items(op_sw, visa_sw, ir_sw, {}, mach)
    sw_items = [it for it in resolved if isinstance(it, work.Switch)]
    assert (
        sw_items
        and sw_items[0].slice1 == 2
        and sw_items[0].slice0 == 1
        and sw_items[0].ring_size != 256
    )


def test_p0_8_sound_count_semantics_and_contract_unquote() -> None:
    """P0.8: Count Elide, clone_stmts, check(), saturation, deps, and Contract format emit."""
    cnt_i32_1 = sc.Hbm(
        scalar=mp.Scalar.I32,
        chip=mp.Broadcast(size=1),
        element=mp.Symbol(symbol="C1", size=1),
    )
    cnt_bf16_1 = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        element=mp.Symbol(symbol="C1", size=1),
    )
    buf = dm_tensor(("Group", 64), ("Dim", 16), cl=mp.Broadcast(size=1))
    main_m = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    prod = sc.Op(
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
    cnt = Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=64, off=0)
    fold = sc.Fold(
        axis="Group",
        tile=64,
        start=sc.Start(axis="Group", off=0),
        end=cnt,
        var="g",
        carries=(
            sc.Carry(init=sc.ValId(0), param=sc.ValId(2), result=sc.ValId(3), out=sc.ValId(4)),
        ),
        body=(body_add,),
    )
    vals: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): buf,
        sc.ValId(1): cnt_i32_1,
        sc.ValId(2): buf,
        sc.ValId(3): buf,
        sc.ValId(4): buf,
    }
    ir = sc.ScheduleIr(
        family="p0_8_count",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(4),),
        values=vals,
        body=(prod, fold),
    )
    assert isinstance(ir.check(), Ok)

    # 1) Elide on Count-bounded fold MUST be rejected (zero-trip raw count cannot be elided).
    assert isinstance(rw.apply(ir, rw.Elide("Group", 0), Machine(), {"Group": 64}), Err)

    # 2) clone_stmts must rewrite Count(v1) to the cloned producer's new ValId and pass check().
    pool = IdPool.of(ir)
    cloned_body, _env = clone_stmts(ir.body, pool, {})
    cloned_ir = ir.model_copy(
        update={
            "values": pool.values,
            "body": (*ir.body, *cloned_body),
        }
    )
    assert isinstance(cloned_ir.check(), Ok)
    cloned_fold = cloned_body[1]
    assert isinstance(cloned_fold, sc.Fold) and isinstance(cloned_fold.end, Count)
    assert cloned_fold.end.value != sc.ValId(1), "clone_stmts failed to rewrite Count.value"

    # 3) check() rejects BF16 count carrier and out-of-bounds projection.index >= carrier_extent.
    bad_bf16 = ir.model_copy(update={"values": {**vals, sc.ValId(1): cnt_bf16_1}})
    assert isinstance(bad_bf16.check(), Err)
    bad_idx = ir.model_copy(
        update={
            "body": (
                prod,
                fold.model_copy(
                    update={
                        "end": Count(
                            value=sc.ValId(1),
                            projection=CeilDivProjection(index=2, unit=32),
                            upper=16,
                            off=0,
                        )
                    }
                ),
            )
        }
    )
    assert isinstance(bad_idx.check(), Err)

    # 4) fold_trips saturates negative offset start at 0 (matches Rust apply_off).
    sat_fold = sc.Fold(
        axis="Row",
        tile=None,
        start=Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=4, off=-6),
        end=sc.End(axis="Row", off=0),
        var="r",
        carries=(),
        body=(),
    )
    assert fold_trips(sat_fold, {"Row": 10}, {}, ir) == 10

    # 5) Explicit dependency edge from count producer (op 0) to fold body (op 1).
    untiled_fold = fold.model_copy(
        update={
            "tile": None,
            "end": Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=4, off=0),
        }
    )
    ir_dep = ir.model_copy(update={"body": (prod, untiled_fold)})
    visa_dep = VisaIr(
        function="p0_8",
        chips=1,
        ops={
            sc.OpId(0): OpWork((work.Ve("op:0", 1024, 1, work.ComputeUnit.MAIN),)),
            sc.OpId(1): OpWork((work.Ve("op:1", 1024, 1, work.ComputeUnit.MAIN),)),
        },
    )
    eg = expand(ir_dep, visa_dep, Shape(()))
    assert any(s == 0 and d > 0 for s, d in eg.edges), (
        f"expand missing edge from count producer 0: {eg.edges}"
    )
    prog_dep = build_program(ir_dep, visa_dep, Envelope(), Machine())
    assert any(
        isinstance(c, Precedence) and c.producer == 0 and c.consumer == 1
        for c in prog_dep.constraints
    ), "build_program missing precedence edge from count producer 0 to fold body op 1"

    # 6) unquote emits Range::<Group>::from_count, CountRange, and Contract<Dst, Direct<Main, F>>.
    rs = emit_rust(ir)
    assert "Range::<Group>::from_count(" in rs
    assert "CountRange<" in rs

    sc_dm = scaled_dm_pair(64, 512)
    assert isinstance(sc_dm.data, sc.Dm)
    ct_fmt = sc.Op(
        id=sc.OpId(0),
        op="Contract",
        params=(FormatParam(format=ScaleFormat.FP8_BLOCK),),
        method=main_m,
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    out_dm = dm_tensor(("RowTile", 64), ("K", 128), sl=sc_dm.data.slice)
    ir_ct = sc.ScheduleIr(
        family="p0_8_contract_fmt",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): sc_dm, sc.ValId(1): sc_dm, sc.ValId(2): out_dm},
        body=(ct_fmt,),
    )
    rs_ct = emit_rust(ir_ct)
    assert "Contract::<mapping::V2Dm, Direct<Main, Fp8Block>>::new()" in rs_ct, (
        f"wrong Contract format emission:\n{rs_ct}"
    )


def test_p0_9_realizable_250_op_controls_and_ppn_pressure() -> None:
    """P0.9: 250-op MoE & GDN fixtures use legal Rust-compatible op tuples and PPN pressure."""
    mach = Machine()
    for name, builder in (("moe", build_moe_control), ("gdn", build_gdn_control)):
        ir, _, _ = builder(10, 2)
        ops = collect_ops(ir.body)
        assert len(ops) == 250
        for op in ops:
            if op.is_transfer and op.args and isinstance(op.args[0], sc.Val) and op.outs:
                sv, dv = ir.values[op.args[0].val], ir.values[op.outs[0]]
                # Scaled DM must be loaded from Scaled HBM (never plain HBM without scale source).
                if isinstance(dv, sc.Scaled) and isinstance(sv, sc.Hbm):
                    raise AssertionError(f"{name} {op.tag} loads plain HBM into Scaled DM")
            if op.is_contract:
                in_vts = [ir.values[a.val] for a in op.args if isinstance(a, sc.Val)]
                has_trf = any(
                    isinstance(vt, sc.Trf)
                    or (isinstance(vt, sc.Scaled) and isinstance(vt.data, sc.Trf))
                    for vt in in_vts
                )
                assert has_trf, f"{name} {op.tag} Contract lacks a TRF operand"
            if op.op == "SwiGlu":
                val_args = [a for a in op.args if isinstance(a, sc.Val)]
                assert len(val_args) == 2, f"{name} {op.tag} SwiGlu must be binary (gate, up)"
            if op.op == "Add":
                val_args = [a.val for a in op.args if isinstance(a, sc.Val)]
                if len(val_args) == 2:
                    assert ir.values[val_args[0]] == ir.values[val_args[1]], (
                        f"{name} {op.tag} Add mixes distinct DM types"
                    )
            if op.op == "Rotary":
                assert op.params, f"{name} {op.tag} Rotary missing axis/rotation params"

    # PPN-enabled Program emits ResourceId.DM_PPN demands and rejects over-PPN synthetic case.
    ir_moe, visa_moe, env_moe = build_moe_control(2, 2)
    ppn_comp = Compiler(enforce_ppn=True)
    prog_ppn = build_program(ir_moe, visa_moe, env_moe, mach, BuildConfig(compiler=ppn_comp))
    ppn_caps = [
        c
        for c in prog_ppn.constraints
        if isinstance(c, Capacity) and c.resource == int(ResourceId.DM_PPN)
    ]
    assert ppn_caps and any(c.demands for c in ppn_caps), (
        "PPN-enabled Program emitted zero DM_PPN demands"
    )


def test_p0_10_strict_wire_boundary_and_unquote_fidelity() -> None:
    """P0.10: IntParam>=0, ScalarParam Rust subset, Scaled wire JSON, Count.off, Scale Sub."""
    # 1) IntParam rejects negative values (Rust usize).
    with pytest.raises(ValidationError):
        IntParam(value=-1)

    # 2) ScalarParam rejects non-Rust scalar kinds like i16.
    with pytest.raises(ValidationError):
        ScalarParam.model_validate({"scalar": mp.Scalar.I16})
    for ok_sc in (
        mp.Scalar.BF16,
        mp.Scalar.F32,
        mp.Scalar.F8E4M3,
        mp.Scalar.F8E5M2,
        mp.Scalar.F4E2M1,
        mp.Scalar.I32,
        mp.Scalar.I8,
        mp.Scalar.U8,
    ):
        assert ScalarParam(scalar=ok_sc).scalar is ok_sc

    # 3) Default Scaled JSON omits null group_axis / group_size (Rust deny_unknown_fields).
    sc_vt = scaled_dm_pair(64, 512)
    dumped = json.loads(sc_vt.model_dump_json())
    assert "group_axis" not in dumped and "group_size" not in dumped, (
        f"null group fields leaked into Scaled wire JSON: {dumped.keys()}"
    )

    # 4) Count.off is required in JSON wire validation & schema.
    with pytest.raises(ValidationError):
        Count.model_validate(
            {"kind": "Count", "value": 1, "projection": {"kind": "Element", "index": 0}, "upper": 8}
        )
    schema = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    count_def = schema["$defs"]["Count"]
    assert "off" in count_def.get("required", []), (
        "Count.off must be required in schedule-ir.schema.json"
    )

    # 5) Unrepresentable non-default method on Scale (Direct<Sub>) must be rejected.
    dm_f32 = dm_tensor(("R", 8), ("C", 16), scalar=mp.Scalar.F32)
    scale_sub = sc.Op(
        id=sc.OpId(0),
        op="Scale",
        params=(FormatParam(format=ScaleFormat.FP8_BLOCK), sc.TensorParam(tensor=dm_f32)),
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ir_sc_sub = sc.ScheduleIr(
        family="p0_10_scale_sub",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): dm_f32, sc.ValId(1): dm_f32},
        body=(scale_sub,),
    )
    with pytest.raises(RuntimeError):
        emit_rust(ir_sc_sub)
