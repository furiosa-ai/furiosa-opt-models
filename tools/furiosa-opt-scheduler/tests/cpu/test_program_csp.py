"""TDD verification of 3-axis `Space`, 4-part `Program`, and direct CP-SAT solver."""

from __future__ import annotations

from types import MappingProxyType

from furiosa_opt_scheduler.cost.events import Shape, expand, non_tiled_row_scale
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
    ScheduleIr,
    Start,
    Trf,
    Val,
    ValId,
    ValueType,
)
from furiosa_opt_scheduler.ir.schedule.method import (
    DirectMethod,
    Forwarding,
    SwitchMethod,
    TdmaMethod,
)
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection, Memory
from furiosa_opt_scheduler.machine import Compiler, Machine
from furiosa_opt_scheduler.optimization.csp import (
    Bounded,
    Optimal,
    Precedence,
    ProvenInfeasible,
    solve_program,
)
from furiosa_opt_scheduler.search.program import BuildConfig, ResourceId, build_program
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
    env = Envelope([AxisRange("Row", range(64, 513))])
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
        ops={OpId(0): OpWork((work.Ve("op:0", 65536, 2, ComputeUnit.MAIN, slice_ops=16384),))},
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
                        "op:0", 4_194_304, 256, HbmDirection.READ, Engine.TDMA,
                        axes=("Cache", "Head", "Rows"),
                    ),
                    work.Dpe(
                        "op:0", 64_000_000, Scalar.BF16, ComputeUnit.MAIN,
                        axes=("Head", "Span512"),
                    ),
                )
            )
        },
    )
    assert non_tiled_row_scale((hbm_cap,), visa.ops[OpId(0)].items, {"Row": 1}) == 0.05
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
