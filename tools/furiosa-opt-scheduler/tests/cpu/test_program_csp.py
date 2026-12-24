"""TDD verification of 3-axis `Space`, 4-part `Program`, and direct CP-SAT solver."""

from __future__ import annotations

import importlib
from types import MappingProxyType

import pytest

from furiosa_opt_scheduler.cost.events import Shape, expand, non_tiled_row_scale
from furiosa_opt_scheduler.cost.transfer_synth import synth_transfer_items
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.mapping import (
    Broadcast,
    Modulo,
    Padding,
    Pair,
    Scalar,
    Stride,
    Symbol,
)
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.ir import (
    Carry,
    Dm,
    Empty,
    End,
    Fold,
    Hbm,
    Idx,
    Loop,
    Op,
    OpId,
    Scaled,
    ScaleFormat,
    ScheduleIr,
    Start,
    Trf,
    Val,
    ValId,
    ValueType,
    Vrf,
)
from furiosa_opt_scheduler.ir.schedule.method import (
    Broadcast1,
    ClusterSwapMethod,
    DirectMethod,
    Forwarding,
    HbmMulticastMethod,
    SwitchMethod,
    TdmaMethod,
)
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection, Memory
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine
from furiosa_opt_scheduler.optimization.csp import (
    Bounded,
    Optimal,
    ProvenInfeasible,
    solve_program,
)
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import Bounded as SearchBounded
from furiosa_opt_scheduler.search import Optimal as SearchOptimal
from furiosa_opt_scheduler.search import certify, solve
from furiosa_opt_scheduler.search.certificate import (
    LeafProof,
    PartitionSolved,
    RegionSolved,
    SplitProof,
    Target,
)
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program import (
    BuildConfig,
    Capacity,
    Coupling,
    CouplingKind,
    Precedence,
    ResourceId,
    SequenceSol,
    Solution,
    build_program,
)
from furiosa_opt_scheduler.search.program.price import price_items
from furiosa_opt_scheduler.search.solver import partition, solve_region
from furiosa_opt_scheduler.search.solver.nest import NestQuery
from furiosa_opt_scheduler.search.space import (
    AxisRange,
    Envelope,
    LayoutChoice,
    Proof,
    TransferKind,
    dedup_space,
    filter_space,
    fold_tiles,
    hoistable_ops,
    legal_methods,
    loop_nests,
    of_space,
    pure_space,
    reduce_space,
    shift_caps,
    tensor_choices,
    transfer_alternatives,
)
from furiosa_opt_scheduler.space import Space


def make_bf16_hbm(rows: int, cols: int) -> Hbm:
    return Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Pair(
            left=Symbol(symbol="RowCap", size=rows),
            right=Symbol(symbol="Hidden", size=cols),
        ),
    )


def make_subsector_dm(row_tile: int, cols: int) -> Dm:
    col = Symbol(symbol="Hidden", size=cols)
    row = Symbol(symbol="RowTile", size=row_tile)
    return Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=col, stride=16),
        element=Pair(left=row, right=Modulo(inner=col, modulo=16)),
    )


def test_space_monad_laws_and_witness_preservation() -> None:
    """`Space[T, Proof]` satisfies monad laws and preserves filter/dedup/reduce witnesses."""

    def f(x: int) -> Space[int, Proof]:
        return of_space((x, x + 1))

    def g(x: int) -> Space[int, Proof]:
        return of_space((x * 2,))

    left_id = pure_space(3).bind(f)
    assert left_id.items == f(3).items

    s0 = of_space((1, 2, 3))
    right_id = s0.bind(lambda x: Space.pure(x, Proof()))
    assert right_id.items == s0.items

    assoc_l = s0.bind(f).bind(g)
    assoc_r = s0.bind(lambda x: f(x).bind(g))
    assert assoc_l.items == assoc_r.items

    filtered = filter_space(of_space((1, 2, 3, 2, 4)), lambda x: x >= 2, lambda x: f"small:{x}")
    deduped = dedup_space(filtered, lambda x: x)
    reduced = reduce_space(deduped, lambda a, b: a < b)
    assert reduced.items == (2,)
    assert "small:1" in reduced.log.reasons
    assert reduced.log.funnel.canonical == 1
    assert reduced.log.funnel.bound == 2


def test_sequence_spaces_tiling_hoist_shift_and_nests() -> None:
    """`fold_tiles`, `hoistable_ops`, `shift_caps`, and `loop_nests` enforce hardware invariants."""
    m = Machine()
    hbm_in = make_bf16_hbm(1024, 4096)
    hbm_w = Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Symbol(symbol="Hidden", size=4096),
    )
    dm_w = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=Symbol(symbol="Hidden", size=4096), stride=16),
        element=Modulo(inner=Symbol(symbol="Hidden", size=4096), modulo=16),
    )
    dm_x = make_subsector_dm(64, 4096)
    sc_val = Scaled(
        data=Dm(
            scalar=Scalar.F8E4M3,
            chip=Broadcast(size=1),
            cluster=Broadcast(size=2),
            slice=Stride(inner=Symbol(symbol="Hidden", size=4096), stride=128),
            element=Pair(
                left=Symbol(symbol="RowTile", size=64),
                right=Modulo(inner=Symbol(symbol="Hidden", size=4096), modulo=128),
            ),
        ),
        scale=Dm(
            scalar=Scalar.F32,
            chip=Broadcast(size=1),
            cluster=Broadcast(size=2),
            slice=Stride(inner=Symbol(symbol="Hidden", size=4096), stride=128),
            element=Symbol(symbol="RowTile", size=64),
        ),
        format=ScaleFormat.FP8_BLOCK,
    )
    trf_a = Trf(
        scalar=Scalar.F8E4M3,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=Symbol(symbol="Hidden", size=4096), stride=128),
        lane=Broadcast(size=1),
        element=Pair(
            left=Symbol(symbol="RowTile", size=64),
            right=Modulo(inner=Symbol(symbol="Hidden", size=4096), modulo=128),
        ),
    )
    vals: dict[ValId, ValueType] = {
        ValId(0): hbm_in,
        ValId(1): hbm_w,
        ValId(2): dm_w,
        ValId(3): dm_x,
        ValId(4): dm_x,
        ValId(5): sc_val,
        ValId(6): trf_a,
        ValId(7): dm_x,
    }
    fold_body = (
        Op(
            id=OpId(0),
            op="Transfer",
            method=TdmaMethod(),
            args=(Val(val=ValId(1)),),
            outs=(ValId(2),),
        ),
        Op(
            id=OpId(1),
            op="Transfer",
            method=TdmaMethod(),
            args=(Val(val=ValId(0)), Idx(index=Loop(var="t"))),
            outs=(ValId(3),),
        ),
        Op(
            id=OpId(2),
            op="Normalize",
            method=DirectMethod(tu=ComputeUnit.MAIN),
            args=(Val(val=ValId(3)), Val(val=ValId(2))),
            outs=(ValId(4),),
        ),
        Op(
            id=OpId(3),
            op="Transfer",
            method=DirectMethod(tu=ComputeUnit.MAIN),
            args=(Val(val=ValId(4)),),
            outs=(ValId(5),),
        ),
        Op(
            id=OpId(4),
            op="Transfer",
            method=DirectMethod(tu=ComputeUnit.MAIN),
            args=(Val(val=ValId(5)),),
            outs=(ValId(6),),
        ),
        Op(
            id=OpId(5),
            op="Contract",
            method=DirectMethod(tu=ComputeUnit.MAIN),
            args=(Val(val=ValId(6)),),
            outs=(ValId(7),),
        ),
    )
    sched = ScheduleIr(
        family="test::seq",
        chips=1,
        inputs=(ValId(0), ValId(1)),
        outputs=(ValId(7),),
        values=vals,
        body=(
            Fold(
                axis="Row",
                tile=64,
                start=Start(axis="Row"),
                end=End(axis="Row"),
                var="t",
                body=fold_body,
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Hbm("op:0", 8192, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(1): OpWork((work.Hbm("op:1", 524288, 32, HbmDirection.READ, Engine.TDMA),)),
            OpId(2): OpWork((work.Ve("op:2", 262144, 2, ComputeUnit.MAIN),)),
            OpId(3): OpWork((work.Ve("op:3", 262144, 2, ComputeUnit.MAIN),)),
            OpId(4): OpWork((work.Sram("op:4", 262144, 4, False, 256, slice_bytes=8192),)),
            OpId(5): OpWork((work.Dpe("op:5", 1048576, Scalar.F8E4M3, ComputeUnit.MAIN),)),
        },
    )
    env = Envelope([AxisRange("Row", range(128, 513))])
    t_sp = fold_tiles(sched, 0, env, m, visa)
    assert 8 not in t_sp.items
    assert 512 not in t_sp.items
    assert 16 in t_sp.items
    assert 64 in t_sp.items
    assert 256 in t_sp.items

    assert OpId(0) in hoistable_ops(sched)
    assert OpId(1) not in hoistable_ops(sched)

    sh = shift_caps(sched, visa, env)
    assert sh[OpId(1)] == 1
    assert sh[OpId(2)] == 1
    assert sh[OpId(3)] == 1
    assert sh[OpId(4)] == 1
    assert sh[OpId(5)] == 0

    nests = loop_nests(sched, visa, m)
    assert len(nests.items) == 1
    assert nests.log.funnel.raw >= 1


def test_coalesced_load_and_store_via_unified_layout_and_edge_domain() -> None:
    """Coalesced `256 B` HBM load and store win via `LayoutChoice` + `Switch<Sub>` `EdgeDomain`."""
    m = Machine()
    hbm_t = make_bf16_hbm(1024, 4096)
    dm_t = make_subsector_dm(64, 4096)
    vals: dict[ValId, ValueType] = {
        ValId(0): hbm_t,
        ValId(1): hbm_t,
        ValId(2): dm_t,
        ValId(3): dm_t,
        ValId(4): hbm_t,
    }
    sched = ScheduleIr(
        family="test::coal",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(4),),
        values=vals,
        body=(
            Empty(out=ValId(1)),
            Op(
                id=OpId(0),
                op="Transfer",
                method=TdmaMethod(),
                args=(Val(val=ValId(0)),),
                outs=(ValId(2),),
            ),
            Op(
                id=OpId(1),
                op="Normalize",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(2)),),
                outs=(ValId(3),),
            ),
            Op(
                id=OpId(2),
                op="Transfer",
                method=TdmaMethod(),
                args=(Val(val=ValId(1)), Val(val=ValId(3))),
                outs=(ValId(4),),
                aliases=((0, 0),),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork(
                (work.Hbm("op:0", 524288, 32, HbmDirection.READ, Engine.TDMA, 2, 8, 512, 2),)
            ),
            OpId(1): OpWork((work.Ve("op:1", 262144, 2, ComputeUnit.MAIN, slice_ops=512),)),
            OpId(2): OpWork(
                (work.Hbm("op:2", 524288, 32, HbmDirection.WRITE, Engine.TDMA, 2, 8, 512),)
            ),
        },
    )
    env = Envelope([AxisRange("Row", range(64, 65))])
    prog = build_program(sched, visa, env, m)
    assert len(prog.variables.tensor.layouts[OpId(0)]) >= 2
    assert len(prog.variables.tensor.layouts[OpId(2)]) >= 2
    assert any(
        any(
            pl.kind is TransferKind.SWITCH and pl.unit is ComputeUnit.SUB
            for pls in e.plans.values()
            for pl in pls
        )
        for e in prog.variables.tensor.edges
    )

    out = solve_program(prog, budget=5.0)
    assert isinstance(out, Optimal | Bounded)
    sol = out.solution
    assert sol.tensor.layouts[0] == 1
    assert sol.tensor.layouts[2] == 1
    base_ticks = sum(
        prog.parameters.op_costs[oid][(0, 0, 0, False)][0].duration_ticks
        for oid in prog.variables.op_ids
    )
    assert sol.sequence.timings[0].period < base_ticks // 2


def test_slice_factor_translayout_speeds_up_padded_dm_compute() -> None:
    """Padded DM `Ve` compute selects `SliceFactor` sharding into idle slices."""
    m = Machine()
    col = Symbol(symbol="Col", size=1024)
    row = Symbol(symbol="RowTile", size=64)
    pad_dm = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Pair(
            left=Stride(inner=col, stride=32), right=Padding(inner=Broadcast(size=1), padding=4)
        ),
        element=Pair(left=row, right=Modulo(inner=col, modulo=32)),
    )
    op0 = Op(
        id=OpId(0),
        op="SwiGlu",
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(0)),),
        outs=(ValId(1),),
    )
    sched = ScheduleIr(
        family="test::sf",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(1),),
        values={ValId(0): pad_dm, ValId(1): pad_dm},
        body=(op0,),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Ve("op:0", 1_048_576, 2, ComputeUnit.MAIN, slice_ops=262_144),))
        },
    )
    sh = Shape((("Row", 64),))
    l_sp = tensor_choices(op0, sched, visa, sh, m)
    assert len(l_sp.items) >= 3
    prog = build_program(sched, visa, Envelope([AxisRange("Row", range(64, 65))]), m)
    out = solve_program(prog, budget=5.0)
    assert isinstance(out, Optimal)
    assert out.solution.tensor.layouts[0] > 0
    assert (
        out.solution.sequence.timings[0].period
        < prog.parameters.op_costs[OpId(0)][(0, 0, 0, False)][0].duration_ticks
    )


def test_modulo_shift_and_exact_wrap_dm_enforcement() -> None:
    """Modulo pipelining overlaps HBM load and compute when DM fits 2 buffers, blocks when 1."""
    m = Machine()
    hbm_in = Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Pair(left=Symbol(symbol="Layer", size=4), right=Symbol(symbol="Col", size=4096)),
    )
    big_dm = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Broadcast(size=256),
        element=Symbol(symbol="Col", size=102400),
    )
    out_hbm = Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Symbol(symbol="Col", size=4096),
    )
    sched = ScheduleIr(
        family="test::wrap",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(2),),
        values={ValId(0): hbm_in, ValId(1): big_dm, ValId(2): out_hbm},
        body=(
            Fold(
                axis="Layer",
                tile=None,
                start=Start(axis="Layer"),
                end=End(axis="Layer"),
                var="l",
                body=(
                    Op(
                        id=OpId(0),
                        op="Transfer",
                        method=TdmaMethod(),
                        args=(Val(val=ValId(0)), Idx(index=Loop(var="l"))),
                        outs=(ValId(1),),
                    ),
                    Op(
                        id=OpId(1),
                        op="Contract",
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(1)),),
                        outs=(ValId(2),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Hbm("op:0", 20_000_000, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(1): OpWork((work.Dpe("op:1", 4_000_000_000, Scalar.BF16, ComputeUnit.MAIN),)),
        },
    )
    env = Envelope([AxisRange("Layer", range(4, 5))])
    prog_room = build_program(sched, visa, env, m)
    out_room = solve_program(prog_room, budget=5.0)
    assert isinstance(out_room, Optimal)
    assert out_room.solution.sequence.shifts[0] == 1

    tight_visa = VisaIr(
        function="f",
        chips=1,
        ops=visa.ops,
        static=Memory(dm=100_000_000, slice_dm=0),
    )
    prog_tight = build_program(sched, tight_visa, env, m)
    out_tight = solve_program(prog_tight, budget=5.0)
    assert isinstance(out_tight, Optimal)
    assert out_tight.solution.sequence.shifts[0] == 0
    assert (
        out_tight.solution.sequence.timings[0].period > out_room.solution.sequence.timings[0].period
    )


def test_aliases_war_hazard_and_remove_transfer_and_capacity_infeasible() -> None:
    """Verifies `Op.aliases` WAR precedence, zero-cost `RemoveTransfer`, and DM infeasibility."""
    m = Machine()
    dm_t = make_subsector_dm(64, 4096)
    sched = ScheduleIr(
        family="test::war",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(3),),
        values={ValId(0): dm_t, ValId(1): dm_t, ValId(2): dm_t, ValId(3): dm_t},
        body=(
            Op(
                id=OpId(0),
                op="Transfer",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(0)),),
                outs=(ValId(1),),
            ),
            Op(
                id=OpId(1),
                op="Normalize",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(0)),),
                outs=(ValId(2),),
            ),
            Op(
                id=OpId(2),
                op="Add",
                method=DirectMethod(tu=ComputeUnit.SUB),
                args=(Val(val=ValId(0)), Val(val=ValId(1))),
                outs=(ValId(3),),
                aliases=((0, 0),),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Sram("op:0", 524288, 8, False, 512, slice_bytes=1024),)),
            OpId(1): OpWork((work.Ve("op:1", 262144, 2, ComputeUnit.MAIN),)),
            OpId(2): OpWork((work.Ve("op:2", 262144, 2, ComputeUnit.SUB),)),
        },
    )
    env = Envelope([AxisRange("Row", range(64, 65))])
    prog = build_program(sched, visa, env, m)
    assert any(
        isinstance(c, Precedence) and c.producer == 1 and c.consumer == 2 for c in prog.constraints
    )
    assert any(lc.elided for lc in prog.variables.tensor.layouts[OpId(0)])

    out = solve_program(prog, budget=5.0)
    assert isinstance(out, Optimal)
    tm = out.solution.sequence.timings[0]
    assert tm.ends[1] <= tm.starts[2]
    assert tm.ends[0] - tm.starts[0] == 0

    over_visa = VisaIr(function="f", chips=1, ops=visa.ops, static=Memory(dm=m.chip.dm + 1))
    prog_over = build_program(sched, over_visa, env, m)
    out_over = solve_program(prog_over, budget=5.0)
    assert isinstance(out_over, ProvenInfeasible)


def test_legal_methods_and_transfer_alternatives() -> None:
    """`legal_methods` pins `Contract` to `Main` and allows `Main`/`Sub` on `Switch` transfers."""
    m = Machine()
    dm_t = make_subsector_dm(64, 4096)
    sw_op = Op(
        id=OpId(0),
        op="Transfer",
        method=SwitchMethod(tu=ComputeUnit.MAIN, switch=Forwarding()),
        args=(Val(val=ValId(0)),),
        outs=(ValId(1),),
    )
    ct_op = Op(
        id=OpId(1),
        op="Contract",
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(1)),),
        outs=(ValId(2),),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Switch("op:0", 524288, 2, "Forwarding"),)),
            OpId(1): OpWork((work.Dpe("op:1", 1048576, Scalar.BF16, ComputeUnit.MAIN),)),
        },
    )
    lc = LayoutChoice(MappingProxyType({ValId(0): dm_t}), dm_t)
    sw_m = legal_methods(sw_op, lc, visa, m)
    assert len(sw_m.items) == 2
    ct_m = legal_methods(ct_op, lc, visa, m)
    assert len(ct_m.items) == 1
    assert isinstance(ct_m.items[0], DirectMethod) and ct_m.items[0].tu is ComputeUnit.MAIN

    same_tp = transfer_alternatives(dm_t, dm_t, Shape((("Row", 64),)), m)
    assert len(same_tp.items) == 1
    assert same_tp.items[0].kind is TransferKind.DIRECT
    assert not same_tp.items[0].items
    assert ResourceId.DM.is_memory and not ResourceId.MAIN.is_memory
    assert BuildConfig().compiler == Compiler()
    assert Carry(init=ValId(0), param=ValId(1), result=ValId(2), out=ValId(3)).init == ValId(0)


def test_non_tiled_row_scaling_monotone() -> None:
    """Non-tiled ops with static HBM `Reach`/`RowCap` scale down monotonically at small `Row`."""
    m = Machine()
    hbm_cap = Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Pair(
            left=Symbol(symbol="Reach", size=1280),
            right=Symbol(symbol="Head", size=128),
        ),
    )
    sched = ScheduleIr(
        family="test::non_tiled_row",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(1),),
        values={ValId(0): hbm_cap, ValId(1): hbm_cap},
        body=(
            Fold(
                axis="Layer",
                tile=None,
                start=Start(axis="Layer"),
                end=End(axis="Layer"),
                var="l",
                body=(
                    Op(
                        id=OpId(0),
                        op="Attend",
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(0)),),
                        outs=(ValId(1),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="forward",
        chips=1,
        ops={
            OpId(0): OpWork(
                items=(
                    work.Hbm(
                        "op:0",
                        4_194_304,
                        256,
                        HbmDirection.READ,
                        Engine.TDMA,
                        axes=("Cache", "Head", "Rows"),
                    ),
                    work.Dpe(
                        "op:0",
                        64_000_000,
                        Scalar.BF16,
                        ComputeUnit.MAIN,
                        axes=("Head", "Span512"),
                    ),
                )
            )
        },
    )
    s1 = non_tiled_row_scale((hbm_cap,), visa.ops[OpId(0)].items, {"Row": 1})
    assert abs(s1 - 1 / 1280) < 1e-9
    assert non_tiled_row_scale((hbm_cap,), visa.ops[OpId(0)].items, {"Row": 128}) == 0.1
    assert non_tiled_row_scale((hbm_cap,), visa.ops[OpId(0)].items, {"Row": 1280}) == 1.0

    ticks: list[int] = []
    for r in (1, 128, 512, 1024, 1280):
        env = Envelope((AxisRange("Layer", range(1, 2)), AxisRange("Row", range(r, r + 1))))
        prog = build_program(sched, visa, env, m)
        ticks.append(prog.parameters.op_costs[OpId(0)][(1, 0, 0, False)][0].duration_ticks)
    assert ticks[0] < ticks[1] < ticks[2] < ticks[3] < ticks[4]

    eg_small = expand(sched, visa, Shape((("Layer", 1), ("Row", 1))), machine=m)
    eg_full = expand(sched, visa, Shape((("Layer", 1), ("Row", 1280))), machine=m)
    hbm_s = [it.bytes_count for ev in eg_small.events if isinstance(it := ev.item, work.Hbm)]
    hbm_f = [it.bytes_count for ev in eg_full.events if isinstance(it := ev.item, work.Hbm)]
    assert hbm_s[0] < hbm_f[0]


def test_dm_to_dm_remap_emits_tdma_and_matches_synth_pricing() -> None:
    """Same-cluster DM->DM remap emits `TdmaMethod` with matching `work.Sram` pricing."""
    m, comp = Machine(), Compiler.ideal()
    hid = Symbol(symbol="Hidden", size=4096)
    row = Symbol(symbol="RowTile", size=128)
    el = Pair(left=row, right=Modulo(inner=hid, modulo=128))
    src_dm = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Pair(
            left=Stride(inner=hid, stride=128), right=Padding(inner=Broadcast(size=1), padding=8)
        ),
        element=el,
    )
    dst_dm = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Pair(left=Broadcast(size=8), right=Stride(inner=hid, stride=128)),
        element=el,
    )
    sh = Shape((("RowTile", 128),))
    plans = transfer_alternatives(src_dm, dst_dm, sh, m).items
    methods = [p.to_method() for p in plans]
    assert TdmaMethod() in methods
    assert HbmMulticastMethod() not in methods
    dma_plan = next(p for p in plans if p.kind is TransferKind.DMA_COPY)
    synth = synth_transfer_items(
        src_dm, dst_dm, dma_plan.to_method(), "edge", ({"RowTile": 128}, m)
    )
    assert dma_plan.items == synth
    assert all(isinstance(it, work.Sram) and it.cross_pe for it in dma_plan.items)
    d_plan = price_items(dma_plan.items, 1.0, 1, dma_plan.to_method(), (m, comp))
    d_synth = price_items(synth, 1.0, 1, dma_plan.to_method(), (m, comp))
    assert d_plan == d_synth

    x_src = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Stride(inner=hid, stride=2048),
        slice=Stride(inner=Modulo(inner=hid, modulo=2048), stride=128),
        element=el,
    )
    x_dst = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=Modulo(inner=hid, modulo=2048), stride=128),
        element=el,
    )
    x_methods = [p.to_method() for p in transfer_alternatives(x_src, x_dst, sh, m).items]
    assert ClusterSwapMethod() in x_methods
    assert HbmMulticastMethod() in x_methods


def test_partition_tight_tolerance_splits_small_midrange_gap() -> None:
    """Default 1% tolerance splits a ~2% mid-range regime gap instead of merging."""
    m = Machine()
    hbm_w = Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Symbol(symbol="Hidden", size=4096),
    )
    hbm_out = make_bf16_hbm(192, 4096)
    dm_w = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=Symbol(symbol="Hidden", size=4096), stride=16),
        element=Modulo(inner=Symbol(symbol="Hidden", size=4096), modulo=16),
    )
    dm_x = make_subsector_dm(64, 4096)
    sched = ScheduleIr(
        family="test::midrange_split",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(6),),
        values={
            ValId(0): hbm_w,
            ValId(1): dm_w,
            ValId(2): hbm_out,
            ValId(3): hbm_out,
            ValId(4): dm_x,
            ValId(5): hbm_out,
            ValId(6): hbm_out,
        },
        body=(
            Op(
                id=OpId(0),
                op="Transfer",
                method=TdmaMethod(),
                args=(Val(val=ValId(0)),),
                outs=(ValId(1),),
            ),
            Empty(out=ValId(2)),
            Fold(
                axis="Row",
                tile=64,
                start=Start(axis="Row"),
                end=End(axis="Row"),
                var="t",
                carries=(Carry(init=ValId(2), param=ValId(3), result=ValId(5), out=ValId(6)),),
                body=(
                    Op(
                        id=OpId(1),
                        op="Contract",
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(1)), Idx(index=Loop(var="t"))),
                        outs=(ValId(4),),
                    ),
                    Op(
                        id=OpId(2),
                        op="Transfer",
                        method=TdmaMethod(),
                        args=(Val(val=ValId(4)), Val(val=ValId(3)), Idx(index=Loop(var="t"))),
                        outs=(ValId(5),),
                        aliases=((1, 0),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Hbm("op:0", 200_000_000, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(1): OpWork(
                (
                    work.Dpe(
                        "op:1", 2_000_000_000, Scalar.F8E4M3, ComputeUnit.MAIN, axes=("RowTile",)
                    ),
                ),
                axes={"RowTile": 64},
            ),
            OpId(2): OpWork(
                (
                    work.Hbm(
                        "op:2", 524_288, 256, HbmDirection.WRITE, Engine.TDMA, axes=("RowTile",)
                    ),
                ),
                axes={"RowTile": 64},
            ),
        },
    )
    env, b4s = Envelope((AxisRange("Row", range(96, 193)),)), Duration.from_milliseconds(4000.0)
    coarse = partition(sched, visa, env, Target(m, tolerance=0.03), b4s)
    assert isinstance(coarse, PartitionSolved)
    assert isinstance(coarse.proof, LeafProof)
    tight = partition(sched, visa, env, m, b4s)
    assert isinstance(tight, PartitionSolved)
    assert isinstance(tight.proof, SplitProof)
    assert tight.proof.axis == "Row"


def test_benders_hoists_invariant_weight_load_per_leaf() -> None:
    """Benders `solve_region` hoists loop-invariant weight transfer cleanly on single-leaf solve."""
    m = Machine()
    hbm_w = Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Symbol(symbol="Hidden", size=4096),
    )
    hbm_out = make_bf16_hbm(192, 4096)
    dm_w = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=Symbol(symbol="Hidden", size=4096), stride=16),
        element=Modulo(inner=Symbol(symbol="Hidden", size=4096), modulo=16),
    )
    dm_x = make_subsector_dm(64, 4096)
    sched = ScheduleIr(
        family="test::hoist_leaf",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(6),),
        values={
            ValId(0): hbm_w,
            ValId(1): dm_w,
            ValId(2): hbm_out,
            ValId(3): hbm_out,
            ValId(4): dm_x,
            ValId(5): hbm_out,
            ValId(6): hbm_out,
        },
        body=(
            Empty(out=ValId(2)),
            Fold(
                axis="Row",
                tile=64,
                start=Start(axis="Row"),
                end=End(axis="Row"),
                var="t",
                carries=(Carry(init=ValId(2), param=ValId(3), result=ValId(5), out=ValId(6)),),
                body=(
                    Op(
                        id=OpId(0),
                        op="Transfer",
                        method=TdmaMethod(),
                        args=(Val(val=ValId(0)),),
                        outs=(ValId(1),),
                    ),
                    Op(
                        id=OpId(1),
                        op="Contract",
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(1)), Idx(index=Loop(var="t"))),
                        outs=(ValId(4),),
                    ),
                    Op(
                        id=OpId(2),
                        op="Transfer",
                        method=TdmaMethod(),
                        args=(Val(val=ValId(4)), Val(val=ValId(3)), Idx(index=Loop(var="t"))),
                        outs=(ValId(5),),
                        aliases=((1, 0),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork(
                (work.Hbm("op:0", 8 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),)
            ),
            OpId(1): OpWork(
                (work.Dpe("op:1", 512_000_000, Scalar.F8E4M3, ComputeUnit.MAIN, axes=("RowTile",)),)
            ),
            OpId(2): OpWork(
                (
                    work.Hbm(
                        "op:2", 524_288, 256, HbmDirection.WRITE, Engine.TDMA, axes=("RowTile",)
                    ),
                )
            ),
        },
    )
    env_lo = Envelope((AxisRange("Row", range(128, 129)),))
    target = Target(m, Compiler.ideal())
    r_lo = solve_region(sched, visa, env_lo, target, Duration.from_milliseconds(3000.0))
    assert isinstance(r_lo, RegionSolved)
    assert r_lo.solution.sequence.hoists[0] is True


def test_hoist_coupled_outer_shift_enforces_hoist_wrap_and_certifies() -> None:
    """Hoistable input-only DMA in child fold gets outer `Shift(1)` with `shift <= hoist` + wrap."""
    m = Machine()
    hbm_w = Hbm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        element=Symbol(symbol="Hidden", size=4096),
    )
    hbm_out = make_bf16_hbm(192, 4096)
    dm_w = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=Symbol(symbol="Hidden", size=4096), stride=16),
        element=Modulo(inner=Symbol(symbol="Hidden", size=4096), modulo=16),
    )
    dm_x = make_subsector_dm(64, 4096)
    sched = ScheduleIr(
        family="test::outer_shift_nested",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(8),),
        values={
            ValId(0): hbm_w,
            ValId(1): dm_w,
            ValId(2): hbm_out,
            ValId(3): hbm_out,
            ValId(4): dm_x,
            ValId(5): hbm_out,
            ValId(6): hbm_out,
            ValId(7): hbm_out,
            ValId(8): hbm_out,
        },
        body=(
            Empty(out=ValId(2)),
            Fold(
                axis="Layer",
                tile=None,
                start=Start(axis="Layer"),
                end=End(axis="Layer"),
                var="l",
                carries=(Carry(init=ValId(2), param=ValId(7), result=ValId(6), out=ValId(8)),),
                body=(
                    Fold(
                        axis="Row",
                        tile=64,
                        start=Start(axis="Row"),
                        end=End(axis="Row"),
                        var="t",
                        carries=(
                            Carry(init=ValId(7), param=ValId(3), result=ValId(5), out=ValId(6)),
                        ),
                        body=(
                            Op(
                                id=OpId(0),
                                op="Transfer",
                                method=TdmaMethod(),
                                args=(Val(val=ValId(0)), Idx(index=Loop(var="l"))),
                                outs=(ValId(1),),
                            ),
                            Op(
                                id=OpId(1),
                                op="Contract",
                                method=DirectMethod(tu=ComputeUnit.MAIN),
                                args=(Val(val=ValId(1)), Idx(index=Loop(var="t"))),
                                outs=(ValId(4),),
                            ),
                            Op(
                                id=OpId(2),
                                op="Transfer",
                                method=TdmaMethod(),
                                args=(
                                    Val(val=ValId(4)),
                                    Val(val=ValId(3)),
                                    Idx(index=Loop(var="t")),
                                ),
                                outs=(ValId(5),),
                                aliases=((1, 0),),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork(
                (work.Hbm("op:0", 16 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),)
            ),
            OpId(1): OpWork(
                (
                    work.Dpe(
                        "op:1", 2_000_000_000, Scalar.F8E4M3, ComputeUnit.MAIN, axes=("RowTile",)
                    ),
                ),
                axes={"RowTile": 64},
            ),
            OpId(2): OpWork(
                (
                    work.Hbm(
                        "op:2", 524_288, 256, HbmDirection.WRITE, Engine.TDMA, axes=("RowTile",)
                    ),
                ),
                axes={"RowTile": 64},
            ),
        },
    )
    env = Envelope((AxisRange("Layer", range(5, 6)), AxisRange("Row", range(128, 129))))
    caps = shift_caps(sched, visa, env)
    assert caps[OpId(0)] == 1

    prog = build_program(sched, visa, env, m, BuildConfig(compiler=Compiler.ideal()))
    assert OpId(0) not in prog.variables.sequence.inner_shift
    assert Coupling(0, 0, CouplingKind.SHIFT_IMPLIES_HOIST) in prog.constraints
    dm_caps = [
        c for c in prog.constraints if isinstance(c, Capacity) and c.resource == int(ResourceId.DM)
    ]
    assert any(d.owner == 0 and d.span.wrap for c in dm_caps for d in c.demands)

    outcome = solve(sched, visa, env, Target(m, Compiler.ideal()), Duration.from_milliseconds(4000))
    assert isinstance(outcome, SearchOptimal | SearchBounded)
    assert isinstance(outcome.certificate.proof, LeafProof)
    leaf = outcome.certificate.proof
    assert leaf.solution.sequence.hoists[0] is True
    assert leaf.solution.sequence.shifts[0] == 1

    hoist_idx = next(
        i for i, st in enumerate(leaf.derivation) if isinstance(st, rw.Hoist) and st.op_id == 0
    )
    shift_idx = next(
        i for i, st in enumerate(leaf.derivation) if isinstance(st, rw.Shift) and st.axis == "Layer"
    )
    assert hoist_idx < shift_idx

    bad_sol = Solution(
        SequenceSol(
            leaf.solution.sequence.tiles,
            {**leaf.solution.sequence.hoists, 0: False},
            {**leaf.solution.sequence.shifts, 0: 1},
            leaf.solution.sequence.timings,
        ),
        leaf.solution.tensor,
        leaf.solution.method,
    )
    assert isinstance(check_solution(prog, bad_sol), Err)

    cert = certify(outcome, sched, visa, env, Target(m, Compiler.ideal()))
    assert isinstance(cert, Ok)


def test_switch_sub_scaled_trf_elides_tdma_and_certifies() -> None:
    """`Dm -> Scaled<Trf, Vrf>` accepts sharded Quantize via `Switch<Sub>` and elides TDMA."""
    m = Machine()
    row, hid, og, out_ax = (
        Symbol(symbol="RowTile", size=128),
        Symbol(symbol="Hidden", size=4096),
        Symbol(symbol="OutGroups", size=8),
        Symbol(symbol="Width", size=256),
    )
    k_mod = Modulo(inner=hid, modulo=128)
    k_blk = Stride(inner=k_mod, stride=128)
    hid_sl = Stride(inner=hid, stride=128)
    sl_pad = Pair(left=Padding(inner=Broadcast(size=1), padding=8), right=hid_sl)
    sl_b8 = Pair(left=Broadcast(size=8), right=hid_sl)
    sl_og = Pair(left=og, right=hid_sl)
    el_lane = Pair(
        left=Modulo(inner=row, modulo=8),
        right=Pair(left=Stride(inner=row, stride=8), right=k_mod),
    )
    el_sc, cl2, ch1 = Pair(left=k_blk, right=row), Broadcast(size=2), Broadcast(size=1)
    v0 = Dm(
        scalar=Scalar.BF16,
        chip=ch1,
        cluster=cl2,
        slice=Pair(left=Modulo(inner=Stride(inner=hid, stride=16), modulo=8), right=hid_sl),
        element=Pair(left=row, right=Modulo(inner=hid, modulo=16)),
    )
    v1 = Dm(
        scalar=Scalar.BF16, chip=ch1, cluster=cl2, slice=sl_pad, element=Pair(left=row, right=k_mod)
    )
    v2 = Scaled(
        data=Dm(scalar=Scalar.F8E4M3, chip=ch1, cluster=cl2, slice=sl_pad, element=el_lane),
        scale=Dm(scalar=Scalar.F32, chip=ch1, cluster=cl2, slice=sl_pad, element=el_sc),
        format=ScaleFormat.FP8_BLOCK,
    )
    v3 = Scaled(
        data=Dm(scalar=Scalar.F8E4M3, chip=ch1, cluster=cl2, slice=sl_b8, element=el_lane),
        scale=Dm(scalar=Scalar.F32, chip=ch1, cluster=cl2, slice=sl_b8, element=el_sc),
        format=ScaleFormat.FP8_BLOCK,
    )
    v4 = Scaled(
        data=Trf(
            scalar=Scalar.F8E4M3,
            chip=ch1,
            cluster=cl2,
            slice=sl_og,
            lane=Modulo(inner=row, modulo=8),
            element=Pair(left=Stride(inner=row, stride=8), right=k_mod),
        ),
        scale=Vrf(scalar=Scalar.F32, chip=ch1, cluster=cl2, slice=sl_og, element=el_sc),
        format=ScaleFormat.FP8_BLOCK,
    )
    v5 = Scaled(
        data=Dm(
            scalar=Scalar.F8E4M3,
            chip=ch1,
            cluster=cl2,
            slice=sl_og,
            element=Pair(left=out_ax, right=k_mod),
        ),
        scale=Dm(
            scalar=Scalar.F32,
            chip=ch1,
            cluster=cl2,
            slice=sl_og,
            element=Pair(left=out_ax, right=k_blk),
        ),
        format=ScaleFormat.FP8_BLOCK,
    )
    v6 = Vrf(
        scalar=Scalar.F32,
        chip=ch1,
        cluster=cl2,
        slice=sl_og,
        element=Pair(left=out_ax, right=k_blk),
    )
    v7 = Dm(
        scalar=Scalar.BF16, chip=ch1, cluster=cl2, slice=sl_og, element=Pair(left=row, right=out_ax)
    )
    sched = ScheduleIr(
        family="test::switch_sub_trf",
        chips=1,
        inputs=(ValId(0), ValId(5)),
        outputs=(ValId(7),),
        values={
            ValId(0): v0,
            ValId(1): v1,
            ValId(2): v2,
            ValId(3): v3,
            ValId(4): v4,
            ValId(5): v5,
            ValId(6): v6,
            ValId(7): v7,
        },
        body=(
            Op(
                id=OpId(0),
                op="Transfer",
                method=SwitchMethod(tu=ComputeUnit.MAIN, switch=Forwarding()),
                args=(Val(val=ValId(0)),),
                outs=(ValId(1),),
            ),
            Op(
                id=OpId(1),
                op="Transfer",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(1)),),
                outs=(ValId(2),),
            ),
            Op(
                id=OpId(2),
                op="Transfer",
                method=TdmaMethod(),
                args=(Val(val=ValId(2)),),
                outs=(ValId(3),),
            ),
            Op(
                id=OpId(3),
                op="Transfer",
                method=DirectMethod(tu=ComputeUnit.SUB),
                args=(Val(val=ValId(3)),),
                outs=(ValId(4),),
            ),
            Op(
                id=OpId(4),
                op="Transfer",
                method=DirectMethod(tu=ComputeUnit.SUB),
                args=(Val(val=ValId(5)),),
                outs=(ValId(6),),
            ),
            Op(
                id=OpId(5),
                op="Contract",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(4)), Val(val=ValId(5)), Val(val=ValId(6))),
                outs=(ValId(7),),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork(
                (work.Switch("op:0", 1_048_576, 8, "InterTranspose", 1, 2_048, ComputeUnit.MAIN),)
            ),
            OpId(1): OpWork(
                (work.Ve("op:1", 524_288, 1, ComputeUnit.MAIN, dtype=Scalar.F32, slice_ops=16_384),)
            ),
            OpId(2): OpWork((work.Sram("op:2", 8_388_608, 8, False, 64, cross_pe=True),)),
            OpId(3): OpWork(
                (
                    work.Sram(
                        "op:3", 4_194_304, 8, False, 512, slice_bytes=16_384, unit=ComputeUnit.SUB
                    ),
                )
            ),
            OpId(4): OpWork(
                (
                    work.Sram(
                        "op:4", 131_072, 8, False, 512, slice_bytes=1_024, unit=ComputeUnit.SUB
                    ),
                )
            ),
            OpId(5): OpWork((work.Dpe("op:5", 2_000_000_000, Scalar.F8E4M3, ComputeUnit.MAIN),)),
        },
    )
    shape = Shape((("Row", 128),))
    op3 = next(op for op in collect_ops(sched.body) if op.id == OpId(3))
    choices = tensor_choices(op3, sched, visa, shape, m).items
    sw_choices = [
        lc
        for lc in choices
        if not lc.elided
        and isinstance(in_vt := lc.in_layouts.get(ValId(3)), Scaled)
        and isinstance(in_vt.data, Dm)
        and in_vt.data.slice != sl_b8
        and isinstance(lc.out_layout, Scaled)
        and isinstance(lc.out_layout.data, Trf)
    ]
    assert sw_choices, "expected Switch<Sub> LayoutChoice accepting sharded Quantize output"
    assert all(lc.out_layout != v4 for lc in sw_choices)
    sw_methods = [
        meth
        for lc in sw_choices
        for meth in legal_methods(op3, lc, visa, m).items
        if isinstance(meth, SwitchMethod) and meth.tu is ComputeUnit.SUB
    ]
    assert any(isinstance(meth.switch, Broadcast1) for meth in sw_methods)

    env = Envelope((AxisRange("Row", range(128, 129)),))
    outcome = solve(sched, visa, env, Target(m, Compiler.ideal()), Duration.from_milliseconds(4000))
    assert isinstance(outcome, SearchOptimal | SearchBounded)
    emitted_ops = collect_ops(outcome.schedule.body)
    assert not any(op.id == OpId(2) for op in emitted_ops), "Tdma broadcast should be elided"
    em_op3 = next(op for op in emitted_ops if op.id == OpId(3))
    assert isinstance(em_op3.method, SwitchMethod) and em_op3.method.tu is ComputeUnit.SUB
    em_op5 = next(op for op in emitted_ops if op.id == OpId(5))
    assert isinstance(em_op5.method, DirectMethod) and em_op5.method.tu is ComputeUnit.MAIN
    assert isinstance(certify(outcome, sched, visa, env, Target(m, Compiler.ideal())), Ok)


def test_partition_prunes_invariant_axis_in_child_depths(monkeypatch: pytest.MonkeyPatch) -> None:
    """2D `partition` skips an axis proven invariant at parent depth when recursing."""
    part_mod = importlib.import_module("furiosa_opt_scheduler.search.solver.partition")

    m = Machine()
    hbm_w = Hbm(
        scalar=Scalar.BF16, chip=Broadcast(size=1), element=Symbol(symbol="Hidden", size=4096)
    )
    hbm_out = make_bf16_hbm(192, 4096)
    dm_w = Dm(
        scalar=Scalar.BF16,
        chip=Broadcast(size=1),
        cluster=Broadcast(size=2),
        slice=Stride(inner=Symbol(symbol="Hidden", size=4096), stride=16),
        element=Modulo(inner=Symbol(symbol="Hidden", size=4096), modulo=16),
    )
    dm_x = make_subsector_dm(64, 4096)
    sched = ScheduleIr(
        family="test::part_prune_inv",
        chips=1,
        inputs=(ValId(0),),
        outputs=(ValId(6),),
        values={
            ValId(0): hbm_w,
            ValId(1): dm_w,
            ValId(2): hbm_out,
            ValId(3): hbm_out,
            ValId(4): dm_x,
            ValId(5): hbm_out,
            ValId(6): hbm_out,
        },
        body=(
            Empty(out=ValId(2)),
            Op(
                id=OpId(0),
                op="Transfer",
                method=TdmaMethod(),
                args=(Val(val=ValId(0)),),
                outs=(ValId(1),),
            ),
            Fold(
                axis="Row",
                tile=64,
                start=Start(axis="Row"),
                end=End(axis="Row"),
                var="t",
                carries=(Carry(init=ValId(2), param=ValId(3), result=ValId(5), out=ValId(6)),),
                body=(
                    Op(
                        id=OpId(1),
                        op="Contract",
                        method=DirectMethod(tu=ComputeUnit.MAIN),
                        args=(Val(val=ValId(1)), Idx(index=Loop(var="t"))),
                        outs=(ValId(4),),
                    ),
                    Op(
                        id=OpId(2),
                        op="Transfer",
                        method=TdmaMethod(),
                        args=(Val(val=ValId(4)), Val(val=ValId(3)), Idx(index=Loop(var="t"))),
                        outs=(ValId(5),),
                        aliases=((1, 0),),
                    ),
                ),
            ),
        ),
    )
    visa = VisaIr(
        function="f",
        chips=1,
        ops={
            OpId(0): OpWork((work.Hbm("op:0", 200_000_000, 256, HbmDirection.READ, Engine.TDMA),)),
            OpId(1): OpWork(
                (
                    work.Dpe(
                        "op:1", 2_000_000_000, Scalar.F8E4M3, ComputeUnit.MAIN, axes=("RowTile",)
                    ),
                ),
                axes={"RowTile": 64},
            ),
            OpId(2): OpWork(
                (
                    work.Hbm(
                        "op:2", 524_288, 256, HbmDirection.WRITE, Engine.TDMA, axes=("RowTile",)
                    ),
                ),
                axes={"RowTile": 64},
            ),
        },
    )
    seen_envs: list[tuple[tuple[str, int, int], ...]] = []
    orig_solve_nests = part_mod.solve_nests

    def spy_solve_nests(src: ScheduleIr, v: VisaIr, query: NestQuery) -> object:
        seen_envs.append(tuple((a.axis, a.span.start, a.span.stop) for a in query.envelope.axes))
        return orig_solve_nests(src, v, query)

    monkeypatch.setattr(part_mod, "solve_nests", spy_solve_nests)
    env = Envelope((AxisRange("Row", range(96, 193)), AxisRange("Aux", range(128, 4097))))
    res = partition(sched, visa, env, m, Duration.from_milliseconds(15000.0))
    assert isinstance(res, PartitionSolved)
    assert isinstance(res.proof, SplitProof)
    assert res.proof.axis == "Row"
    child_aux_anchors = [
        k
        for k in seen_envs
        if (k[0][1] > 96 or k[0][2] < 193) and (k[0][2] - k[0][1] > 1) and (k[1][2] - k[1][1] == 1)
    ]
    assert not child_aux_anchors, f"invariant axis Aux re-anchored in children: {child_aux_anchors}"
