"""RED-to-GREEN TDD suite for inner-loop Scaled<Trf,Vrf> Shift, Switch<Sub>, and engine cuts."""

from __future__ import annotations

import math
from types import MappingProxyType

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.cost.floor import floor as cost_floor
from furiosa_opt_scheduler.cost.transfer_synth import switch_params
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
    DirectMethod,
    SwitchMethod,
    TdmaMethod,
    Transpose,
)
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection, Memory
from furiosa_opt_scheduler.machine import (
    Compiler,
    Duration,
    Interval,
    Machine,
    MemoryContention,
)
from furiosa_opt_scheduler.optimization.csp import (
    Bounded,
    Optimal,
    solve_program,
)
from furiosa_opt_scheduler.optimization.csp.objective import add_engine_load_cuts
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.certificate import Bounded as CertBounded
from furiosa_opt_scheduler.search.certificate import (
    Certificate,
    LeafProof,
    RegretBound,
    Target,
)
from furiosa_opt_scheduler.search.certify import certify
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.program.build import build_program
from furiosa_opt_scheduler.search.program.law import (
    Capacity,
    Demand,
    Guard,
    ObjectiveMetric,
    Precedence,
    ResourceId,
    ShiftScope,
    Span,
)
from furiosa_opt_scheduler.search.program.model import (
    BuildConfig,
    EdgeDomain,
    EdgeId,
    MethodSol,
    MethodVars,
    Objective,
    Parameters,
    Program,
    SequenceSol,
    SequenceVars,
    ShapeCost,
    ShapeTiming,
    Solution,
    TensorSol,
    TensorVars,
    Variables,
)
from furiosa_opt_scheduler.search.solver.derivation import (
    lower_derivation,
    validate_ranked_order,
)
from furiosa_opt_scheduler.search.solver.nest import project_selected
from furiosa_opt_scheduler.search.space.method import legal_methods
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.tensor import LayoutChoice, TransferKind, TransferPlan

ONE = Broadcast(size=1)
CL2 = Broadcast(size=2)


def ticks_cost(
    dur: int,
    engines: frozenset[ResourceId] = frozenset(),
    output: Memory | None = None,
) -> ShapeCost:
    """Creates an exact deterministic `ShapeCost` of `dur` ticks."""
    d = Duration.from_ticks(dur)
    return ShapeCost(Interval(d, d), output or Memory(), Memory(), engines)


def make_scaled_trf_fold(
    *,
    k_cols: int = 128,
    rows: int = 128,
    row_max: int = 512,
) -> tuple[ScheduleIr, VisaIr, Envelope]:
    """Builds a synthetic tiled Fold: HbmLoad -> Quantize -> StoTrf -> Contract -> HbmStore."""
    hbm_in = Hbm(
        scalar=Scalar.BF16,
        chip=ONE,
        element=Pair(left=Symbol(symbol="Row", size=row_max), right=Symbol(symbol="K", size=4096)),
    )
    hbm_out = Hbm(
        scalar=Scalar.BF16,
        chip=ONE,
        element=Pair(left=Symbol(symbol="Row", size=row_max), right=Symbol(symbol="N", size=4096)),
    )
    dm_x = Dm(
        scalar=Scalar.BF16,
        chip=ONE,
        cluster=CL2,
        slice=Stride(inner=Symbol(symbol="K", size=4096), stride=16),
        element=Pair(
            left=Symbol(symbol="RowTile", size=rows),
            right=Modulo(inner=Symbol(symbol="K", size=4096), modulo=16),
        ),
    )
    dm_q_data = Dm(
        scalar=Scalar.F8E4M3,
        chip=ONE,
        cluster=CL2,
        slice=Pair(
            left=Broadcast(size=8),
            right=Stride(inner=Symbol(symbol="K", size=4096), stride=128),
        ),
        element=Pair(
            left=Modulo(inner=Symbol(symbol="RowTile", size=rows), modulo=8),
            right=Pair(
                left=Stride(inner=Symbol(symbol="RowTile", size=rows), stride=8),
                right=Modulo(inner=Symbol(symbol="K", size=4096), modulo=k_cols),
            ),
        ),
    )
    dm_q_sc = Dm(
        scalar=Scalar.F32,
        chip=ONE,
        cluster=CL2,
        slice=dm_q_data.slice,
        element=Pair(
            left=Broadcast(size=max(1, k_cols // 128)),
            right=Symbol(symbol="RowTile", size=rows),
        ),
    )
    sc_dm = Scaled(data=dm_q_data, scale=dm_q_sc, format=ScaleFormat.FP8_BLOCK)
    trf_data = Trf(
        scalar=Scalar.F8E4M3,
        chip=ONE,
        cluster=CL2,
        slice=dm_q_data.slice,
        lane=Modulo(inner=Symbol(symbol="RowTile", size=rows), modulo=8),
        element=Pair(
            left=Stride(inner=Symbol(symbol="RowTile", size=rows), stride=8),
            right=Modulo(inner=Symbol(symbol="K", size=4096), modulo=k_cols),
        ),
    )
    vrf_sc = Vrf(
        scalar=Scalar.F32,
        chip=ONE,
        cluster=CL2,
        slice=dm_q_data.slice,
        element=dm_q_sc.element,
    )
    sc_trf = Scaled(data=trf_data, scale=vrf_sc, format=ScaleFormat.FP8_BLOCK)
    dm_y = Dm(
        scalar=Scalar.BF16,
        chip=ONE,
        cluster=CL2,
        slice=Stride(inner=Symbol(symbol="N", size=4096), stride=16),
        element=Pair(
            left=Symbol(symbol="RowTile", size=rows),
            right=Modulo(inner=Symbol(symbol="N", size=4096), modulo=16),
        ),
    )
    values: dict[ValId, ValueType] = {
        ValId(0): hbm_in,
        ValId(1): hbm_out,
        ValId(2): hbm_out,
        ValId(3): dm_x,
        ValId(4): sc_dm,
        ValId(5): sc_trf,
        ValId(6): dm_y,
        ValId(7): hbm_out,
        ValId(8): hbm_out,
    }
    fold = Fold(
        axis="Row",
        tile=rows,
        start=Start(axis="Row"),
        end=End(axis="Row"),
        var="t",
        carries=(Carry(init=ValId(1), param=ValId(2), result=ValId(7), out=ValId(8)),),
        body=(
            Op(
                id=OpId(0),
                op="Transfer",
                method=TdmaMethod(),
                args=(Val(val=ValId(0)), Idx(index=Loop(var="t"))),
                outs=(ValId(3),),
            ),
            Op(
                id=OpId(1),
                op="Transfer",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(3)),),
                outs=(ValId(4),),
            ),
            Op(
                id=OpId(2),
                op="Transfer",
                method=DirectMethod(tu=ComputeUnit.SUB),
                args=(Val(val=ValId(4)),),
                outs=(ValId(5),),
            ),
            Op(
                id=OpId(3),
                op="Contract",
                method=DirectMethod(tu=ComputeUnit.MAIN),
                args=(Val(val=ValId(5)),),
                outs=(ValId(6),),
            ),
            Op(
                id=OpId(4),
                op="Transfer",
                method=TdmaMethod(),
                args=(Val(val=ValId(2)), Idx(index=Loop(var="t")), Val(val=ValId(6))),
                outs=(ValId(7),),
                aliases=((0, 0),),
            ),
        ),
    )
    sched = ScheduleIr(
        family="test::trf_shift",
        chips=1,
        inputs=(ValId(0), ValId(1)),
        outputs=(ValId(8),),
        values=values,
        body=(fold,),
    )
    assert isinstance(sched.check(), Ok)
    visa = VisaIr(
        function="test::trf_shift",
        chips=1,
        ops={
            OpId(0): OpWork(
                items=(
                    work.Hbm(
                        "op:0", rows * 4096 * 2, 32, HbmDirection.READ, Engine.TDMA, 2, 8, 512
                    ),
                )
            ),
            OpId(1): OpWork(
                items=(work.Ve("op:1", rows * 4096, 4, ComputeUnit.MAIN, dtype=Scalar.BF16),)
            ),
            OpId(2): OpWork(
                items=(
                    work.Sram(
                        "op:2",
                        rows * k_cols * 512,
                        16,
                        False,
                        512,
                        slice_bytes=rows * k_cols,
                        unit=ComputeUnit.SUB,
                    ),
                )
            ),
            OpId(3): OpWork(
                items=(work.Dpe("op:3", rows * 4096 * 4096, Scalar.F8E4M3, ComputeUnit.MAIN, rows),)
            ),
            OpId(4): OpWork(
                items=(
                    work.Hbm(
                        "op:4", rows * 4096 * 2, 32, HbmDirection.WRITE, Engine.TDMA, 2, 8, 512
                    ),
                )
            ),
        },
    )
    env = Envelope((AxisRange("Row", range(row_max, row_max + 1)),))
    return sched, visa, env


def test_inner_shift_pipelines_scaled_trf_across_inserted_transfer_and_certifies() -> None:
    """Inner-loop Shift must propagate across InsertTransfer and shift Scaled<Trf,Vrf> + certify."""
    machine = Machine()
    compiler = Compiler.rngd()
    sched, visa, env = make_scaled_trf_fold(k_cols=128, rows=128, row_max=512)
    prog = build_program(sched, visa, env, machine, BuildConfig(compiler=compiler))

    # Pick coalesced L1 on op:0 (triggers InsertTransfer between op:0 and op:1) and shift 0,1,2.
    assert len(prog.variables.tensor.layouts[OpId(0)]) >= 2
    assert prog.variables.sequence.shift_max[OpId(2)] >= 1

    tm_per = 1_000_000
    layouts = {0: 1, 1: 0, 2: 0, 3: 0, 4: 0}
    methods = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    hoists = {i: False for i in range(5)}
    shifts = {0: 1, 1: 1, 2: 1, 3: 0, 4: 0}

    # Resolve durations directly from prog.parameters so timing matches Program exactly.
    durs = {
        i: prog.parameters.op_costs[OpId(i)][(128, layouts[i], methods[i], False)][0].duration_ticks
        for i in range(5)
    }
    edge0 = next(
        e for e in prog.variables.tensor.edges if e.producer == OpId(0) and e.consumer == OpId(1)
    )
    e_dur = prog.parameters.edge_costs[edge0.id][(128, 1, 0, 0)][0].duration_ticks

    # Place unshifted Contract(3) -> Store(4) first, and shifted 0 -> edge0 -> 1 -> 2 behind/after.
    st3, en3 = 0, durs[3]
    st4, en4 = en3, en3 + durs[4]
    st0, en0 = 0, durs[0]
    es0 = en0
    st1, en1 = max(en3, es0 + e_dur), max(en3, es0 + e_dur) + durs[1]
    st2, en2 = en1, en1 + durs[2]
    per = max(en4, en2)
    assert per <= tm_per

    sol = Solution(
        SequenceSol(
            {0: 128},
            hoists,
            shifts,
            (
                ShapeTiming(
                    0,
                    per,
                    {0: st0, 1: st1, 2: st2, 3: st3, 4: st4},
                    {0: en0, 1: en1, 2: en2, 3: en3, 4: en4},
                    {int(edge0.id): es0},
                ),
            ),
            ranks={((0, 0),): (3, 0, 1, 2, 4)},
            edge_ranks={int(edge0.id): 2},
            edge_shifts={int(edge0.id): 1},
        ),
        TensorSol(layouts, {int(edge0.id): 0}),
        MethodSol(methods),
    )
    assert isinstance(check_solution(prog, sol), Ok)

    deriv_res = lower_derivation(sched, prog, sol, machine, {"Row": 512})
    assert isinstance(deriv_res, Ok), f"lower_derivation failed: {deriv_res}"
    deriv = deriv_res.value
    shift_steps = [st for st in deriv.steps if isinstance(st, rw.Shift)]
    assert len(shift_steps) == 1
    shifted_ops = {int(oid) for oid, off in shift_steps[0].shifts if off == 1}
    assert {0, 1, 2}.issubset(shifted_ops), f"op:1/2 dropped from Shift: {shifted_ops}"
    assert len(shifted_ops) == 4, f"expected inserted transfer to be shifted too: {shifted_ops}"

    _sel_prog, sel_sol = project_selected(prog, sol)
    fl_dur = cost_floor(sched, visa, env.corners()[0], machine, single_period=True).duration
    tgt_ticks = max(1, fl_dur.to_ticks())
    reg = math.ceil((per * 1000) / tgt_ticks) / 1000
    leaf = LeafProof(env, deriv.steps, sel_sol, ((env.corners()[0], fl_dur),), 1.0, reg)
    outcome = CertBounded(
        deriv.value,
        RegretBound(1.0, reg),
        Certificate(leaf, 1.0, reg),
    )
    cert_res = certify(outcome, sched, visa, env, Target(machine, compiler))
    assert isinstance(cert_res, Ok), f"certify failed: {cert_res}"


def test_inner_shift_scaled_trf_enforces_double_buffer_wrap_capacity() -> None:
    """Shifting >32 KiB Scaled<Trf,Vrf> sets wrap=True on TRF and rejects >64 KiB double-buffer."""
    machine = Machine()
    compiler = Compiler.rngd()
    # k_cols=384, rows=128 => 49,152 B TRF per half; 2 * 49,152 = 98,304 > 65,536 B TRF!
    sched, visa, env = make_scaled_trf_fold(k_cols=384, rows=128, row_max=512)
    prog = build_program(sched, visa, env, machine, BuildConfig(compiler=compiler))

    trf_cap = next(
        c for c in prog.constraints if isinstance(c, Capacity) and c.resource == int(ResourceId.TRF)
    )
    op2_live = [d for d in trf_cap.demands if d.owner == 2 and len(d.span.ends) > 1]
    assert op2_live and all(d.span.wrap for d in op2_live), (
        f"TRF live span for inner-shift op:2 must have wrap=True: {op2_live}"
    )

    # Now verify check_solution rejects sh[2]=1 when op:2(t+1) overlaps op:3(t) (98 KiB > 64 KiB).
    durs = {
        i: prog.parameters.op_costs[OpId(i)][(128, 0, 0, False)][0].duration_ticks
        for i in range(5)
    }
    st3, en3 = 0, durs[3]
    st0, en0 = 0, durs[0]
    st1, en1 = en3, en3 + durs[1]
    st2, en2 = 10, 10 + durs[2]  # overlaps op:3 => both TRF copies simultaneously live!
    st4, en4 = en3, en3 + durs[4]
    per = max(en1, en2, en4)
    bad_sol = Solution(
        SequenceSol(
            {0: 128},
            {i: False for i in range(5)},
            {0: 1, 1: 1, 2: 1, 3: 0, 4: 0},
            (
                ShapeTiming(
                    0,
                    per,
                    {0: st0, 1: st1, 2: st2, 3: st3, 4: st4},
                    {0: en0, 1: en1, 2: en2, 3: en3, 4: en4},
                    {},
                ),
            ),
        ),
        TensorSol({i: 0 for i in range(5)}, {}),
        MethodSol({i: 0 for i in range(5)}),
    )
    assert isinstance(check_solution(prog, bad_sol), Err), (
        "check_solution must reject overlapping 48 KiB double-buffered TRF (> 64 KiB)"
    )


def test_dm_switch_configs_unlocks_scaled_transpose_at_rescaled_tile() -> None:
    """`legal_methods` on Scaled<Dm,Dm> Tdma offers Switch<Sub>(Transpose) when packet-aligned."""
    machine = Machine()
    rt = Symbol(symbol="RowTile", size=64)
    hd = Symbol(symbol="K", size=4096)
    rt_s = Modulo(inner=Stride(inner=rt, stride=8), modulo=8)
    src_sl = Pair(left=Stride(inner=hd, stride=128), right=rt_s)
    dst_sl = Pair(left=rt_s, right=Stride(inner=hd, stride=128))
    el_d = Pair(
        left=Modulo(inner=rt, modulo=8),
        right=Pair(left=Stride(inner=rt, stride=64), right=Modulo(inner=hd, modulo=128)),
    )
    el_s = Pair(left=Stride(inner=rt, stride=64), right=Modulo(inner=rt, modulo=8))
    src_sc = Scaled(
        data=Dm(scalar=Scalar.F8E4M3, chip=ONE, cluster=CL2, slice=src_sl, element=el_d),
        scale=Dm(scalar=Scalar.F32, chip=ONE, cluster=CL2, slice=src_sl, element=el_s),
        format=ScaleFormat.FP8_BLOCK,
    )
    dst_sc = Scaled(
        data=Dm(scalar=Scalar.F8E4M3, chip=ONE, cluster=CL2, slice=dst_sl, element=el_d),
        scale=Dm(scalar=Scalar.F32, chip=ONE, cluster=CL2, slice=dst_sl, element=el_s),
        format=ScaleFormat.FP8_BLOCK,
    )
    op = Op(
        id=OpId(0),
        op="Transfer",
        method=TdmaMethod(),
        args=(Val(val=ValId(0)),),
        outs=(ValId(1),),
    )
    lc = LayoutChoice(MappingProxyType({ValId(0): src_sc}), dst_sc)
    visa = VisaIr(function="test::transpose", chips=1, ops={})
    methods = legal_methods(op, lc, visa, machine).items
    assert any(
        isinstance(m, SwitchMethod) and m.tu is ComputeUnit.SUB and isinstance(m.switch, Transpose)
        for m in methods
    ), f"expected Switch<Sub>(Transpose) in legal_methods, got: {methods}"


def test_order_block_ops_respects_priority_for_double_buffered_escaping_trf() -> None:
    """Escaping TRF fill <= 32 KiB must honor CP-SAT priority instead of sinking past all ops."""
    rows, k_cols = 128, 128  # 16 KiB <= 32 KiB half-bank
    dm_ty = Dm(
        scalar=Scalar.BF16,
        chip=ONE,
        cluster=CL2,
        slice=Broadcast(size=8),
        element=Pair(
            left=Symbol(symbol="RowTile", size=rows),
            right=Symbol(symbol="K", size=k_cols),
        ),
    )
    trf_ty = Trf(
        scalar=Scalar.F8E4M3,
        chip=ONE,
        cluster=CL2,
        slice=Broadcast(size=8),
        lane=Modulo(inner=Symbol(symbol="RowTile", size=rows), modulo=8),
        element=Pair(
            left=Stride(inner=Symbol(symbol="RowTile", size=rows), stride=8),
            right=Symbol(symbol="K", size=k_cols),
        ),
    )
    op_contract = Op(
        id=OpId(0),
        op="Contract",
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(0)),),
        outs=(ValId(1),),
    )
    op_tail = Op(
        id=OpId(1),
        op="Add",
        method=DirectMethod(tu=ComputeUnit.MAIN),
        args=(Val(val=ValId(1)),),
        outs=(ValId(2),),
    )
    op_next_trf = Op(
        id=OpId(2),
        op="Transfer",
        method=DirectMethod(tu=ComputeUnit.SUB),
        args=(Val(val=ValId(3)),),
        outs=(ValId(4),),
    )
    ir = ScheduleIr(
        family="test::trf_order",
        chips=1,
        inputs=(ValId(0), ValId(3)),
        outputs=(ValId(2), ValId(4)),
        values={
            ValId(0): dm_ty,
            ValId(1): dm_ty,
            ValId(2): dm_ty,
            ValId(3): dm_ty,
            ValId(4): trf_ty,
        },
        body=(op_contract, op_tail, op_next_trf),
    )
    ranked = (OpId(0), OpId(2), OpId(1))
    assert validate_ranked_order(ir.body, ranked) is None
    reordered = rw.apply(ir, rw.Reorder("", ranked), Machine())
    assert isinstance(reordered, Ok)
    assert tuple(o.id for o in collect_ops(reordered.value.body)) == ranked


def test_engine_load_cuts_sound_and_tighten_dual_lower() -> None:
    """Exclusive-engine load cuts must satisfy dual_lower <= optimal_primal and tighten dual."""
    one = Broadcast(size=1)
    vt: ValueType = Dm(
        scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=Symbol(symbol="A", size=16)
    )
    lc0 = LayoutChoice({}, vt)
    lc1 = LayoutChoice({}, vt)
    m_main = DirectMethod(tu=ComputeUnit.MAIN)
    m_sub = DirectMethod(tu=ComputeUnit.SUB)
    # 8 flexible ops (100 ticks on MAIN or SUB), 2 fixed MAIN ops (100 each), 1 MAIN edge (50).
    # True optimum: 3 flex + 2 fixed + edge on MAIN (550), 5 flex on SUB (500) => 550 ticks.
    op_ids = tuple(OpId(i) for i in range(10))
    layouts = {
        OpId(0): (lc0,),
        OpId(1): (lc1,),
        **{OpId(i): (lc0,) for i in range(2, 10)},
    }
    methods = {
        OpId(0): (m_main,),
        OpId(1): (m_main,),
        **{OpId(i): (m_main, m_sub) for i in range(2, 10)},
    }
    plan = TransferPlan(TransferKind.DIRECT, None, (), unit=ComputeUnit.MAIN)
    edge = EdgeDomain(EdgeId(0), OpId(0), OpId(1), ValId(0), {(0, 0): (plan,)}, 0, ShiftScope.NONE)

    op_costs: dict[OpId, dict[tuple[int, int, int, bool], tuple[ShapeCost, ...]]] = {
        OpId(0): {(0, 0, 0, False): (ticks_cost(100, frozenset({ResourceId.MAIN})),)},
        OpId(1): {(0, 0, 0, False): (ticks_cost(100, frozenset({ResourceId.MAIN})),)},
    }
    for i in range(2, 10):
        op_costs[OpId(i)] = {
            (0, 0, 0, False): (ticks_cost(100, frozenset({ResourceId.MAIN})),),
            (0, 0, 1, False): (ticks_cost(100, frozenset({ResourceId.SUB})),),
        }
    edge_costs = {
        EdgeId(0): {(0, 0, 0, 0): (ticks_cost(50, frozenset({ResourceId.MAIN})),)}
    }
    main_dems = [
        Demand(0, Span(0, (0,)), 1, Guard()),
        Demand(1, Span(1, (1,)), 1, Guard()),
        *(Demand(i, Span(i, (i,)), 1, Guard(method=0)) for i in range(2, 10)),
    ]
    sub_dems = [Demand(i, Span(i, (i,)), 1, Guard(method=1)) for i in range(2, 10)]
    constraints = (
        Precedence(0, 1, 0, 0, ShiftScope.NONE),
        Capacity(int(ResourceId.MAIN), 0, 1, tuple(main_dems), enforce_zero_duration=False),
        Capacity(int(ResourceId.SUB), 0, 1, tuple(sub_dems), enforce_zero_duration=False),
    )
    vars_p = Variables(
        op_ids,
        SequenceVars({}, frozenset(), {oid: 0 for oid in op_ids}, {oid: None for oid in op_ids}),
        TensorVars(layouts, (edge,)),
        MethodVars(methods),
    )
    params = Parameters(
        (Shape(()),),
        op_costs,
        edge_costs,
        (5000,),
        {int(ResourceId.MAIN): 1, int(ResourceId.SUB): 1},
    )
    prog = Program(
        vars_p,
        params,
        constraints,
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(100),), 1, 1000),
    )
    # Solve with very short budget: with sound engine-load cuts (MAIN + SUB >= 1050 => P >= 525),
    # dual_lower must be >= 5.25 and <= optimal_primal (5.50).
    res = solve_program(prog, budget=1.0)
    assert isinstance(res, Optimal | Bounded)
    assert res.dual <= res.primal + 1e-6
    assert res.primal <= 5.50 + 1e-6
    assert res.dual >= 5.25 - 1e-6, f"expected engine-load cut dual >= 5.25, got {res.dual}"
    assert callable(add_engine_load_cuts)


def test_build_program_enumerates_max_corner_sharded_layouts_on_wide_envelope() -> None:
    """Multi-corner `build_program` must enumerate layouts valid at max-corner tile, not min."""
    machine = Machine()
    compiler = Compiler.rngd()
    sched, visa, _ = make_scaled_trf_fold(k_cols=128, rows=64, row_max=512)
    sc4 = sched.values[ValId(4)]
    assert isinstance(sc4, Scaled) and isinstance(sc4.data, Dm) and isinstance(sc4.scale, Dm)
    pad_sl = Pair(
        left=Stride(inner=Symbol(symbol="K", size=4096), stride=128),
        right=Padding(inner=ONE, padding=8),
    )
    new_vals = dict(sched.values)
    new_vals[ValId(4)] = Scaled(
        data=sc4.data.model_copy(update={"slice": pad_sl}),
        scale=sc4.scale.model_copy(update={"slice": pad_sl}),
        format=ScaleFormat.FP8_BLOCK,
    )
    sched_pad = sched.model_copy(update={"values": new_vals})
    wide_env = Envelope((AxisRange("Row", range(17, 513)),))
    hi_env = Envelope((AxisRange("Row", range(512, 513)),))
    prog_wide = build_program(sched_pad, visa, wide_env, machine, BuildConfig(compiler=compiler))
    prog_hi = build_program(sched_pad, visa, hi_env, machine, BuildConfig(compiler=compiler))
    assert len(prog_wide.variables.tensor.layouts[OpId(1)]) == len(
        prog_hi.variables.tensor.layouts[OpId(1)]
    )


def test_sub_switch_transpose_and_dm_broadcast_preserve_slice0_and_sub_scale() -> None:
    """`Transpose` must preserve `slice0`, and `Sub` DM commits must apply `sub_switch_scale`."""
    machine = Machine()
    compiler = Compiler.rngd()
    ring, s0 = switch_params(Transpose(slice1=8, slice0=32), machine.chip.cluster.pes)
    assert s0 == 32 and ring == 256
    tr_item = work.Switch(
        "op:0", 2048 * 512, ring, "Transpose", s0, 2048, ComputeUnit.SUB, slice1=8
    )
    tr_us = duration(tr_item, MemoryContention.UNCONTENDED, machine, compiler).midpoint.microseconds
    assert tr_us >= 12.0, f"expected Transpose(8,32) on Sub >= 12 us, got {tr_us:.2f} us"
    bc_main = work.Switch(
        "op:1", 2048 * 512, 8, "Broadcast1", 1, 2048, ComputeUnit.MAIN, slice1=8
    )
    bc_sub = work.Switch(
        "op:1", 2048 * 512, 8, "Broadcast1", 1, 2048, ComputeUnit.SUB, slice1=8
    )
    us_main = duration(
        bc_main, MemoryContention.UNCONTENDED, machine, compiler
    ).midpoint.microseconds
    us_sub = duration(
        bc_sub, MemoryContention.UNCONTENDED, machine, compiler
    ).midpoint.microseconds
    assert us_sub > us_main * 3.0, (
        f"expected Sub Broadcast1(8,1) > 3x Main, got sub={us_sub:.2f} vs main={us_main:.2f}"
    )
