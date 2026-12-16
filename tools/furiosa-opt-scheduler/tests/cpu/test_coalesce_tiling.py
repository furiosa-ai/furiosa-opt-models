"""TDD tests for Floor-First CEGIS Round 1: coalesced TileStore, tiling, Branch SSA, and shift."""

from __future__ import annotations

from furiosa_opt_scheduler import cost, search
from furiosa_opt_scheduler.ir import visa, work
from furiosa_opt_scheduler.ir.mapping import (
    Broadcast,
    Modulo,
    Padding,
    Pair,
    Scalar,
    Stride,
    Symbol,
)
from furiosa_opt_scheduler.ir.schedule import (
    Branch,
    CrossoverReason,
    Each,
    Index,
    InsertTransfer,
    IteratorKind,
    Operand,
    OpRole,
    Run,
    ScheduleIr,
    SwitchMethod,
    TdmaMethod,
    Tu,
    bridge,
    rewrite,
    ssa,
    unquote_ssa,
)
from furiosa_opt_scheduler.ir.schedule import layout as ly
from furiosa_opt_scheduler.ir.schedule import lower as lw
from furiosa_opt_scheduler.ir.visa.schema import (
    RawFor,
    RawForBound,
    RawOpArgs,
    RawOperatorMeta,
    RawStatement,
    RawStatementKind,
    RawStatementMeta,
    RawTensorOp,
    RawVisaShape,
    VisaAxisLevel,
    VisaRegion,
)
from furiosa_opt_scheduler.ir.visa.walk import WalkState
from furiosa_opt_scheduler.machine import Duration, Machine, MemoryContention
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import program as pg
from furiosa_opt_scheduler.search.program import footprint, tiling
from furiosa_opt_scheduler.search.space import switch

ONE = Broadcast(size=1)
TWO = Broadcast(size=2)
BF16 = Scalar.BF16
BUDGET = Duration.parse("5s")


def uncoalesced_hidden_dm(name: str, rows: int = 64, hidden: int = 4096) -> ly.DmTensor:
    """Builds a 2x-replicated `Hidden / 16` (`32 B` burst) DM tensor."""
    h = Symbol(symbol="Hidden", size=hidden)
    r = Symbol(symbol="RowTile", size=rows)
    return ly.DmTensor(
        name=name,
        scalar=BF16,
        chip=ONE,
        cluster=TWO,
        slice=Stride(inner=h, stride=16),
        element=Pair(left=r, right=Modulo(inner=h, modulo=16)),
    )


def hidden_hbm(name: str, cap: int = 256, hidden: int = 4096) -> ly.HbmTensor:
    """Builds a row-major `[RowCap, Hidden]` BF16 HBM tensor."""
    return ly.HbmTensor(
        name=name,
        scalar=BF16,
        chip=ONE,
        element=Pair(
            left=Symbol(symbol="RowCap", size=cap), right=Symbol(symbol="Hidden", size=hidden)
        ),
    )


def test_replicated_subsector_hbm_write_pricing() -> None:
    """Replicated `burst=32` HBM writes hit the silicon RMW cliff while `replicas=1` stays <30us."""
    m = Machine()
    uncont = MemoryContention.UNCONTENDED
    single_32 = work.Hbm("s1", 524_288, 32, work.HbmDirection.WRITE, work.Engine.TDMA, replicas=1)
    rep_32 = work.Hbm(
        "s2",
        1_048_576,
        32,
        work.HbmDirection.WRITE,
        work.Engine.TDMA,
        active_clusters=2,
        active_pes=8,
        active_slices=512,
        replicas=2,
    )
    rep_256 = work.Hbm(
        "s3",
        1_048_576,
        256,
        work.HbmDirection.WRITE,
        work.Engine.TDMA,
        active_clusters=2,
        active_pes=8,
        active_slices=512,
        replicas=2,
    )
    assert cost.duration(single_32, uncont, m).midpoint < Duration(30.0)
    dur_rep_32 = cost.duration(rep_32, uncont, m)
    assert Duration(135.0) <= dur_rep_32.midpoint <= Duration(175.0)
    assert cost.duration(rep_256, uncont, m).upper < Duration(5.0)


def test_factorized_inter_transpose_and_coalesced_tilestore_certified() -> None:
    """Factorized `InterTranspose` is legal and CP-SAT picks coalesced `InsertTransfer`."""
    m = Machine()
    src_dm = uncoalesced_hidden_dm("add_out", rows=64, hidden=4096)
    h = Symbol(symbol="Hidden", size=4096)
    r = Symbol(symbol="RowTile", size=64)
    coal_dm = ly.DmTensor(
        name="add_out_coal",
        scalar=BF16,
        chip=ONE,
        cluster=TWO,
        slice=Pair(left=Stride(inner=h, stride=128), right=Modulo(inner=r, modulo=8)),
        element=Pair(left=Stride(inner=r, stride=8), right=Modulo(inner=h, modulo=128)),
    )
    cfgs = switch.configs(
        switch.SliceDelta(src_dm.slice, src_dm.element, coal_dm.slice, coal_dm.element),
        {"Hidden": 4096, "RowTile": 64},
        m,
    )
    assert any(
        isinstance(cfg, ly.InterTranspose)
        and cfg.slice1 == 8
        and cfg.slice0 == 1
        and cfg.time0 == 1
        for cfg, _ in cfgs
    )

    dst_hbm = hidden_hbm("out_hbm", cap=256, hidden=4096)
    in_hbm = hidden_hbm("in_hbm", cap=256, hidden=4096)
    x_dm = uncoalesced_hidden_dm("x_dm", rows=64, hidden=4096)
    pos = (Index(var="t"),)
    r_ld = Run(
        bind="x_dm",
        op="TileLoad",
        named="op:0",
        position=pos,
        operands=(Operand(name="in_hbm"),),
        output="x_dm",
        role=OpRole.LOAD,
        axes=(("Row", IteratorKind.PARALLEL),),
        type_args=("HbmTile<RowCap, RowTile, m![Hidden]>",),
        exec_method=TdmaMethod(),
    )
    r_add = Run(
        bind="add_out",
        op="Add",
        named="op:1",
        position=(),
        operands=(Operand(name="x_dm"), Operand(name="x_dm")),
        output="add_out",
        role=OpRole.COMPUTE,
        axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    r_st = Run(
        bind="out_hbm",
        op="TileStore",
        named="op:2",
        position=pos,
        operands=(Operand(name="in_hbm"), Operand(name="add_out")),
        output="out_hbm",
        role=OpRole.STORE,
        axes=(("Row", IteratorKind.PARALLEL),),
        type_args=("HbmTile<RowCap, RowTile, m![Hidden]>", "()"),
        exec_method=TdmaMethod(),
    )
    loop = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="in_hbm",
        init="in_hbm",
        bind="final_hbm",
        result="out_hbm",
        body=(r_ld, r_add, r_st),
    )
    sched = ScheduleIr(
        family="unit::coalesce",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(in_hbm, x_dm, src_dm, dst_hbm),
        body=(loop,),
    )
    items = (
        work.Hbm("op:0", 524_288, 256, work.HbmDirection.READ, work.Engine.TDMA, 2, 8, 512, 2),
        work.Ve("op:1", 1_048_576, 0, work.ComputeUnit.MAIN, dtype=BF16, slice_ops=2048),
        work.Hbm("op:2", 1_048_576, 32, work.HbmDirection.WRITE, work.Engine.TDMA, 2, 8, 512, 2),
    )
    v_ir = visa.VisaIr("f", 1, work.Graph(items, ()))
    env = pg.Envelope((("Row", range(64, 65)),))
    outcome = search.solve(sched, v_ir, env, m, BUDGET)
    assert isinstance(outcome, search.Optimal | search.Bounded)
    cert_res = search.certify(outcome, sched, v_ir, env, m)
    assert isinstance(cert_res, Ok), f"certify failed: {cert_res}"
    deriv = outcome.certificate.regimes[0].derivation
    ins_rules = [r for r in deriv if isinstance(r, InsertTransfer)]
    assert len(ins_rules) == 1
    assert isinstance(ins_rules[0].method, SwitchMethod)
    assert isinstance(ins_rules[0].method.switch, ly.InterTranspose)
    assert ins_rules[0].tensor.endswith("_coal")


def test_tile_load_store_can_rescale_and_respects_stride_divisor() -> None:
    """`can_rescale` accepts `TILE_LOAD`/`TILE_STORE`; `tile_candidates` enforces divisors."""
    h = Symbol(symbol="Hidden", size=4096)
    r = Symbol(symbol="RowTile", size=64)
    in_hbm = hidden_hbm("in_hbm", cap=256, hidden=4096)
    x_dm = ly.DmTensor(
        name="x_dm",
        scalar=BF16,
        chip=ONE,
        cluster=TWO,
        slice=Pair(left=Stride(inner=h, stride=128), right=Modulo(inner=r, modulo=8)),
        element=Pair(left=Stride(inner=r, stride=8), right=Modulo(inner=h, modulo=128)),
    )
    out_hbm = hidden_hbm("out_hbm", cap=256, hidden=4096)
    pos = (Index(var="t"),)
    r_ld = Run(
        bind="x_dm",
        op="TileLoad",
        named="op:0",
        position=pos,
        operands=(Operand(name="in_hbm"),),
        output="x_dm",
        role=OpRole.LOAD,
        axes=(("Row", IteratorKind.PARALLEL),),
        type_args=("HbmTile<RowCap, RowTile, m![Hidden]>",),
        exec_method=TdmaMethod(),
    )
    r_st = Run(
        bind="out_hbm",
        op="TileStore",
        named="op:1",
        position=pos,
        operands=(Operand(name="in_hbm"), Operand(name="x_dm")),
        output="out_hbm",
        role=OpRole.STORE,
        axes=(("Row", IteratorKind.PARALLEL),),
        type_args=("HbmTile<RowCap, RowTile, m![Hidden]>", "()"),
        exec_method=TdmaMethod(),
    )
    layouts: dict[str, ly.Tensor] = {"in_hbm": in_hbm, "x_dm": x_dm, "out_hbm": out_hbm}
    assert footprint.can_rescale(r_ld, 64, "RowTile", "Row", layouts)
    assert footprint.can_rescale(r_st, 64, "RowTile", "Row", layouts)

    each = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="in_hbm",
        init="in_hbm",
        bind="final_hbm",
        result="out_hbm",
        body=(r_ld, r_st),
    )
    env = pg.Envelope((("Row", range(1, 257)),))
    cands = tiling.tile_candidates(each, env, 1, min_tile=2, layouts=layouts)
    assert cands[0] == 8
    assert all(c % 8 == 0 for c in cands)
    assert 8 in cands and 32 in cands and 64 in cands and 128 in cands


def test_multi_regime_branch_to_ssa_and_unquote_emits_rescaled_axes() -> None:
    """Multi-regime `Branch` with `Tile8` vs `Tile64` lowers cleanly via `to_ssa`/`unquote`."""
    in_hbm = hidden_hbm("input", cap=256, hidden=4096)
    x64 = uncoalesced_hidden_dm("x_dm", rows=64, hidden=4096)
    out_hbm = hidden_hbm("out_hbm", cap=256, hidden=4096)
    src_ssa = ssa.SsaSchedule(
        family="unit::branch_tile",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(3),),
        tensors={
            ssa.ValId(0): in_hbm,
            ssa.ValId(1): in_hbm.model_copy(update={"name": "p_in"}),
            ssa.ValId(2): x64,
            ssa.ValId(3): out_hbm.model_copy(update={"name": "t_out"}),
            ssa.ValId(4): out_hbm,
        },
        body=(
            ssa.FoldStep(
                axis="Row",
                tile=64,
                start=ssa.Start(axis="Row", off=0),
                end=ssa.End(axis="Row", off=0),
                var="t",
                carries=(
                    ssa.CarryEdge(
                        init=ssa.ValId(0),
                        param=ssa.ValId(1),
                        result=ssa.ValId(4),
                        out=ssa.ValId(3),
                    ),
                ),
                body=(
                    ssa.OpStep(
                        id=ssa.StepId(0),
                        op="TileLoad",
                        const_args=(("Tile", "HbmTile<RowCap, RowTile, m![Hidden]>"),),
                        method=TdmaMethod(),
                        args=(
                            ssa.TensorRef(val=ssa.ValId(1)),
                            ssa.IndexRef(index=ssa.Loop(var="t", off=0)),
                        ),
                        outs=(ssa.ValId(2),),
                    ),
                    ssa.OpStep(
                        id=ssa.StepId(1),
                        op="TileStore",
                        const_args=(
                            ("Tile", "HbmTile<RowCap, RowTile, m![Hidden]>"),
                            ("View", "()"),
                        ),
                        method=TdmaMethod(),
                        args=(
                            ssa.TensorRef(val=ssa.ValId(1)),
                            ssa.IndexRef(index=ssa.Loop(var="t", off=0)),
                            ssa.TensorRef(val=ssa.ValId(2)),
                        ),
                        outs=(ssa.ValId(4),),
                    ),
                ),
            ),
        ),
    )
    base_ir = bridge.to_schedule_ir(src_ssa)
    loop64 = base_ir.body[0]
    assert isinstance(loop64, Each)
    loop8 = loop64.model_copy(update={"tile": 8})
    branched_ir = base_ir.model_copy(
        update={
            "body": (
                Branch(
                    axis="Row",
                    threshold=16,
                    reason=CrossoverReason(low_label="Row<=16", high_label="Row>16"),
                    then_body=(loop8,),
                    else_body=(loop64,),
                ),
            )
        }
    )
    out_ssa = bridge.to_ssa(branched_ir, src_ssa)
    br_step = out_ssa.body[0]
    assert isinstance(br_step, ssa.BranchStep)
    assert len(br_step.inputs) == len(br_step.merges) == 1
    rust = unquote_ssa(out_ssa)
    assert "axes![RowTile_8 = 8];" in rust
    assert "HbmTile<RowCap, RowTile_8, m![Hidden]>" in rust
    assert "s.branch::<Row, _>(" in rust


def test_walk_collapses_sibling_runtime_for_arms_and_phase_unlocks_weight_shift() -> None:
    """Sibling single-origin runtime `For` loops collapse to max arm; ext loads skip `phase`."""
    h_shape = RawVisaShape(
        region=VisaRegion.SRAM,
        mappings={
            VisaAxisLevel.CHIP: ONE,
            VisaAxisLevel.CLUSTER: TWO,
            VisaAxisLevel.PARTITIONING: Broadcast(size=256),
            VisaAxisLevel.IN_SLICE: Broadcast(size=2048),
        },
    )
    d_shape = RawVisaShape(
        region=VisaRegion.DRAM,
        mappings={VisaAxisLevel.CHIP: ONE, VisaAxisLevel.IN_SLICE: Broadcast(size=524_288)},
    )
    op_stmt = RawStatement(
        kind=RawStatementKind.model_validate(
            {
                "TensorOp": {
                    "Dma": RawTensorOp(
                        args=RawOpArgs(
                            input_buffer_type=VisaRegion.DRAM,
                            output_buffer_type=VisaRegion.SRAM,
                            input_element_type="BFloat16",
                            output_element_type="BFloat16",
                            input_shape=d_shape,
                            output_shape=h_shape,
                        )
                    )
                }
            }
        ),
        metadata=RawStatementMeta(operator=RawOperatorMeta(scopes=("op:26",))),
    )
    rt_bound = RawForBound.model_validate({"Const": None})
    rt_end = RawForBound.model_validate({"Const": {"Int": {"Usize": 128}}})
    rt_for = RawStatement(
        kind=RawStatementKind.model_validate(
            {"For": RawFor(extent=rt_bound, end=rt_end, inner=(op_stmt,))}
        )
    )
    ws = WalkState("fn", 1, None)
    ws.walk((rt_for, rt_for, rt_for))
    assert len(ws.items) == 1

    # Phase edge must NOT serialize external-input weight load after previous tiled loop.
    w_hbm = hidden_hbm("wt_hbm", cap=64, hidden=64)
    w_dm = uncoalesced_hidden_dm("wt_dm", rows=8, hidden=64)
    in_hbm = hidden_hbm("in_hbm", cap=64, hidden=64)
    x_dm = uncoalesced_hidden_dm("x_dm", rows=8, hidden=64)
    out_hbm = hidden_hbm("out_hbm", cap=64, hidden=64)
    r_ld = Run(
        bind="x_dm",
        op="TileLoad",
        named="op:0",
        position=(Index(var="t"),),
        operands=(Operand(name="in_hbm"),),
        output="x_dm",
        role=OpRole.LOAD,
        axes=(("Row", IteratorKind.PARALLEL),),
        exec_method=TdmaMethod(),
    )
    r_st = Run(
        bind="out_hbm",
        op="TileStore",
        named="op:1",
        position=(Index(var="t"),),
        operands=(Operand(name="in_hbm"), Operand(name="x_dm")),
        output="out_hbm",
        role=OpRole.STORE,
        axes=(("Row", IteratorKind.PARALLEL),),
        exec_method=TdmaMethod(),
    )
    t_loop = Each(
        axis="Row",
        tile=8,
        count="rows",
        var="t",
        carry="in_hbm",
        init="in_hbm",
        bind="mid_hbm",
        result="out_hbm",
        body=(r_ld, r_st),
    )
    r_wt = Run(
        bind="wt_dm",
        op="Transfer",
        named="op:2",
        position=(Index(var="l"),),
        operands=(Operand(name="wt_hbm"),),
        output="wt_dm",
        role=OpRole.LOAD,
        exec_method=TdmaMethod(),
    )
    outer = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="in_hbm",
        init="in_hbm",
        bind="res_hbm",
        result="mid_hbm",
        body=(t_loop, r_wt),
    )
    sched = ScheduleIr(
        family="unit::phase_wt",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 16)),
        tensors=(w_hbm, w_dm, in_hbm, x_dm, out_hbm),
        body=(outer,),
    )
    v_ir = visa.VisaIr(
        "f",
        1,
        work.Graph(
            (
                work.Hbm("op:0", 16_384, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Hbm("op:1", 16_384, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
                work.Hbm("op:2", 16_384, 256, work.HbmDirection.READ, work.Engine.TDMA),
            ),
            (),
        ),
    )
    prog = pg.build(sched, v_ir, pg.Envelope((("Row", range(16, 17)),)), Machine())
    wt_id = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op:2")
    phase_to_wt = [
        lw
        for lw in prog.laws
        if isinstance(lw, pg.law.Precedence)
        and lw.consumer == wt_id
        and lw.name.startswith("phase_")
    ]
    assert not phase_to_wt


def test_tile_candidates_and_rewrite_enforce_nested_div_padding_flit_and_trf_half() -> None:
    """Rejects tiles violating nested `Stride`, `Padding`, 64B VRF/scale flit, or 32KiB TRF half."""
    r = Symbol(symbol="RowTile", size=64)
    k384 = Symbol(symbol="K384", size=384)
    pos = (Index(var="t"),)

    q_dm = ly.DmTensor(
        name="q_dm",
        scalar=Scalar.F8E4M3,
        chip=ONE,
        cluster=TWO,
        slice=Modulo(inner=r, modulo=4),
        element=Pair(left=Stride(inner=r, stride=4), right=Symbol(symbol="K128", size=128)),
    )
    q_scale = ly.DmTensor(
        name="q_dm_scale",
        scalar=Scalar.F32,
        chip=ONE,
        cluster=TWO,
        slice=Modulo(inner=r, modulo=4),
        element=Stride(inner=r, stride=4),
    )
    v_sc = ly.VrfTensor(
        name="v_sc",
        scalar=Scalar.F32,
        chip=ONE,
        cluster=TWO,
        slice=Broadcast(size=16),
        element=Pair(
            left=Stride(inner=Stride(inner=r, stride=4), stride=8),
            right=Pair(
                left=Modulo(inner=r, modulo=4),
                right=Modulo(inner=Stride(inner=r, stride=4), modulo=8),
            ),
        ),
    )
    tbl = ly.DmTensor(
        name="tbl",
        scalar=BF16,
        chip=ONE,
        cluster=TWO,
        slice=Pair(
            left=Broadcast(size=16), right=Padding(inner=Stride(inner=r, stride=8), padding=16)
        ),
        element=Symbol(symbol="Head", size=128),
    )
    r_q = Run(
        bind="q_dm",
        op="Transfer",
        named="op:0",
        position=pos,
        operands=(Operand(name="tbl"),),
        output="q_dm",
        role=OpRole.COMPUTE,
        axes=(("Row", IteratorKind.PARALLEL),),
    )
    r_v = Run(
        bind="v_sc",
        op="Transfer",
        named="op:1",
        position=pos,
        operands=(Operand(name="q_dm"),),
        output="v_sc",
        role=OpRole.COMPUTE,
        axes=(("Row", IteratorKind.PARALLEL),),
    )
    loop1 = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="",
        init="",
        bind="",
        result="",
        body=(r_q, r_v),
    )
    env = pg.Envelope((("Row", range(1, 513)),))
    lay1: dict[str, ly.Tensor] = {"q_dm": q_dm, "q_dm_scale": q_scale, "v_sc": v_sc, "tbl": tbl}
    cands1 = tiling.tile_candidates(loop1, env, 1, min_tile=8, layouts=lay1)
    assert cands1 == (64, 128), f"expected (64, 128), got {cands1}"

    trf_act = ly.TrfTensor(
        name="act_trf",
        scalar=Scalar.F8E4M3,
        chip=ONE,
        cluster=TWO,
        slice=Broadcast(size=64),
        lane=Modulo(inner=r, modulo=8),
        element=Pair(left=Stride(inner=r, stride=8), right=k384),
    )
    trf_sc = ly.VrfTensor(
        name="act_trf_scale",
        scalar=Scalar.F32,
        chip=ONE,
        cluster=TWO,
        slice=Broadcast(size=64),
        element=Pair(left=Broadcast(size=1), right=r),
    )
    out_dm = uncoalesced_hidden_dm("out_dm", rows=64, hidden=4096)
    r_fill = Run(
        bind="act_trf",
        op="Transfer",
        named="op:0",
        position=pos,
        operands=(),
        output="act_trf",
        role=OpRole.COMPUTE,
        axes=(("Row", IteratorKind.PARALLEL),),
    )
    r_ct = Run(
        bind="out_dm",
        op="Contract",
        named="op:1",
        position=pos,
        operands=(Operand(name="act_trf"),),
        output="out_dm",
        role=OpRole.COMPUTE,
        axes=(("Row", IteratorKind.PARALLEL),),
    )
    loop2 = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="",
        init="",
        bind="",
        result="",
        body=(r_fill, r_ct),
    )
    lay2: dict[str, ly.Tensor] = {
        "act_trf": trf_act,
        "act_trf_scale": trf_sc,
        "out_dm": out_dm,
    }
    cands2 = tiling.tile_candidates(loop2, env, 1, min_tile=8, layouts=lay2)
    assert 8 not in cands2 and 16 in cands2 and 64 in cands2 and 128 not in cands2, cands2

    sched2 = ScheduleIr(
        family="unit::trf_half",
        chips=1,
        counts=(("Row", "rows", 512),),
        tensors=(trf_act, trf_sc, out_dm),
        body=(loop2,),
    )
    assert isinstance(rewrite.apply(sched2, rewrite.Tile(axis="Row", factor=128), Machine()), Err)
    assert isinstance(rewrite.apply(sched2, rewrite.Tile(axis="Row", factor=8), Machine()), Err)
    assert isinstance(rewrite.apply(sched2, rewrite.Tile(axis="Row", factor=16), Machine()), Ok)


def test_hbm_tile_cap_divisibility_and_merge_regime_preserves_unchanged_regime() -> None:
    """`HbmTile<Cap, Tile>` requires `Cap % Tile == 0`; `merge_regime_tensors` keeps base regime."""
    reach_hbm = ly.HbmTensor(
        name="reach_hbm",
        scalar=BF16,
        chip=ONE,
        element=Pair(
            left=Symbol(symbol="Reach", size=1280), right=Symbol(symbol="Hidden", size=4096)
        ),
    )
    x64 = uncoalesced_hidden_dm("x_dm", rows=64, hidden=4096)
    r_ld = Run(
        bind="x_dm",
        op="TileLoad",
        named="op:0",
        position=(Index(var="t"),),
        operands=(Operand(name="reach_hbm"),),
        output="x_dm",
        role=OpRole.LOAD,
        axes=(("Row", IteratorKind.PARALLEL),),
        type_args=("HbmTile<Reach, RowTile, m![Hidden]>",),
        exec_method=TdmaMethod(),
    )
    loop = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="",
        init="",
        bind="",
        result="",
        body=(r_ld,),
    )
    env = pg.Envelope((("Row", range(1, 1025)),))
    lay: dict[str, ly.Tensor] = {"reach_hbm": reach_hbm, "x_dm": x64}
    cands = tiling.tile_candidates(loop, env, 1, min_tile=8, layouts=lay)
    assert 256 in cands and 512 not in cands and 1024 not in cands, cands

    base_ir = ScheduleIr(
        family="unit::merge",
        chips=1,
        counts=(("Row", "rows", 1024),),
        tensors=(reach_hbm, x64),
        body=(loop,),
    )
    reg1_res = rewrite.apply(base_ir, rewrite.Tile(axis="Row", factor=256), Machine())
    assert isinstance(reg1_res, Ok)
    merged, rews = lw.merge_regime_tensors(base_ir, (base_ir, reg1_res.value))
    m_map = {t.name: t for t in merged}
    e0, e1 = rews[0].body[0], rews[1].body[0]
    assert isinstance(e0, Each) and isinstance(e1, Each)
    r0_run, r1_run = e0.body[0], e1.body[0]
    assert isinstance(r0_run, Run) and isinstance(r1_run, Run)
    assert m_map[r0_run.dst_tensor or r0_run.output].axis_sizes()["RowTile"] == 64
    assert m_map[r1_run.dst_tensor or r1_run.output].axis_sizes()["RowTile"] == 256


def test_unquote_ssa_branch_preserves_outer_fold_axis_parameter_order() -> None:
    """`BranchStep(axis='Row')` wrapping `FoldStep(axis='Layer')` keeps `(layers, rows)` order."""
    in_hbm = hidden_hbm("input", cap=256, hidden=4096)
    out_hbm = hidden_hbm("out_hbm", cap=256, hidden=4096)
    arm_fold = ssa.FoldStep(
        axis="Layer",
        tile=None,
        start=ssa.Start(axis="Layer", off=0),
        end=ssa.End(axis="Layer", off=0),
        var="l",
        carries=(
            ssa.CarryEdge(
                init=ssa.ValId(0),
                param=ssa.ValId(1),
                result=ssa.ValId(1),
                out=ssa.ValId(2),
            ),
        ),
        body=(),
    )
    sched = ssa.SsaSchedule(
        family="unit::axis_order",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(3),),
        tensors={
            ssa.ValId(0): in_hbm,
            ssa.ValId(1): in_hbm.model_copy(update={"name": "l_p"}),
            ssa.ValId(2): out_hbm,
            ssa.ValId(3): out_hbm.model_copy(update={"name": "merged"}),
        },
        body=(
            ssa.BranchStep(
                axis="Row",
                threshold=32,
                inputs=(ssa.ValId(0),),
                then_body=(arm_fold,),
                else_body=(arm_fold,),
                merges=(
                    ssa.MergeEdge(then_val=ssa.ValId(2), else_val=ssa.ValId(2), out=ssa.ValId(3)),
                ),
            ),
        ),
    )
    rs = unquote_ssa(sched)
    assert rs.index("layers: Range<Layer>") < rs.index("rows: Range<Row>")
