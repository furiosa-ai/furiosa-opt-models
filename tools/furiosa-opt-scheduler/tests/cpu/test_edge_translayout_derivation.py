"""End-to-end TDD tests for Axis 2+3 Program -> CP-SAT -> Derivation -> Certify -> Unquote."""

from __future__ import annotations

from dataclasses import replace

from furiosa_opt_scheduler import search
from furiosa_opt_scheduler.ir import visa, work
from furiosa_opt_scheduler.ir.mapping import Broadcast, Modulo, Pair, Scalar, Stride, Symbol
from furiosa_opt_scheduler.ir.schedule import (
    At,
    Branch,
    ClusterSwapMethod,
    CountLe,
    CrossoverReason,
    DirectMethod,
    Each,
    HbmMulticastMethod,
    Index,
    InsertTransfer,
    Operand,
    RemoveTransfer,
    Run,
    ScheduleIr,
    SwitchMethod,
    TdmaMethod,
    Tu,
    bridge,
    ssa,
    unquote_ssa,
)
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.layout import Broadcast1, DmTensor, HbmTensor, TrfTensor
from furiosa_opt_scheduler.ir.schedule.rewrite import HbmLayout, SliceFactor
from furiosa_opt_scheduler.machine import Duration, Machine
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search import Bounded, Optimal, certify, solve, solve_region
from furiosa_opt_scheduler.search import program as pg
from furiosa_opt_scheduler.search.certify import check_assignment, check_realization, check_scope
from furiosa_opt_scheduler.search.program import (
    AxisRange,
    ChoiceId,
    Envelope,
    build,
    spacetime,
)
from furiosa_opt_scheduler.search.program.boundary import build_edge_transfers
from furiosa_opt_scheduler.search.solver import lower_derivation

ONE = Broadcast(size=1)
BUDGET = Duration.parse("5s")
READ = work.HbmDirection.READ


def dm_sym(
    name: str,
    rows: int = 16,
    cols: int = 256,
    *,
    scalar: Scalar = Scalar.BF16,
    cluster_mod: int = 1,
    slice_mod: int = 1,
) -> DmTensor:
    """Builds a symbolic `DmTensor` on `(Row, Hidden)` with optional cluster/slice sharding."""
    row_s = Symbol(symbol="Row", size=rows)
    col_s = Symbol(symbol="Hidden", size=cols)
    cl = Modulo(inner=col_s, modulo=cluster_mod) if cluster_mod > 1 else ONE
    sl = Modulo(inner=col_s, modulo=slice_mod) if slice_mod > 1 else ONE
    el = Pair(left=row_s, right=Stride(inner=col_s, stride=slice_mod) if slice_mod > 1 else col_s)
    return DmTensor(name=name, scalar=scalar, chip=ONE, cluster=cl, slice=sl, element=el)


def hbm_sym(
    name: str, rows: int = 16, cols: int = 256, *, scalar: Scalar = Scalar.BF16
) -> HbmTensor:
    """Builds a symbolic `HbmTensor` on `(Row, Hidden)`."""
    el = Pair(left=Symbol(symbol="Row", size=rows), right=Symbol(symbol="Hidden", size=cols))
    return HbmTensor(name=name, scalar=scalar, chip=ONE, element=el)


def test_boundary_transfer_lowers_to_insert_transfer_certifies_and_unquotes() -> None:
    """Solved `BoundaryTransfer` lowers to `InsertTransfer` (`ClusterSwap`/`HbmMulticast`)."""
    machine = Machine()
    cl_cols = Modulo(inner=Symbol(symbol="Cols", size=4096), modulo=2)
    cl_k = Modulo(inner=Symbol(symbol="Reduce", size=4096), modulo=2)
    sl_cols = Modulo(inner=Symbol(symbol="Cols", size=4096), modulo=256)
    el_pair = Pair(left=Symbol(symbol="Row", size=16), right=Symbol(symbol="Reduce", size=4096))

    t_in = DmTensor(
        name="inp", scalar=Scalar.BF16, chip=ONE, cluster=cl_cols, slice=sl_cols, element=el_pair
    )
    t_mid_a = t_in.model_copy(update={"name": "mid"})
    t_mid_b = t_mid_a.model_copy(update={"cluster": cl_k})
    t_out = t_in.model_copy(update={"name": "out"})

    src_ssa = ssa.SsaSchedule(
        family="unit::edge_lower",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(2),),
        tensors={ssa.ValId(0): t_in, ssa.ValId(1): t_mid_a, ssa.ValId(2): t_out},
        body=(
            ssa.OpStep(
                id=ssa.StepId(0),
                op="OpU",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(0)),),
                outs=(ssa.ValId(1),),
            ),
            ssa.OpStep(
                id=ssa.StepId(1),
                op="OpV",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(1)),),
                outs=(ssa.ValId(2),),
            ),
        ),
    )
    sched = bridge.to_schedule_ir(src_ssa)
    v_ir = visa.VisaIr(
        "edge_lower",
        1,
        work.Graph(
            (
                work.Ve("op:0", 10**6, 1, work.ComputeUnit.MAIN),
                work.Ve("op:1", 10**6, 1, work.ComputeUnit.MAIN),
            ),
            (work.Edge("op:0", "op:1", "data"),),
        ),
    )
    env = Envelope(
        (
            AxisRange("Row", range(16, 17)),
            AxisRange("Cols", range(4096, 4097)),
            AxisRange("Reduce", range(4096, 4097)),
        )
    )
    prog = build(sched, v_ir, env, machine)
    u_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op:0")
    v_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op:1")

    real_u_a = spacetime.TensorRealization(
        spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.ACTIVATION, t_mid_a, 0, ()
    )
    real_v_b = spacetime.TensorRealization(
        spacetime.ClusterSharding.REDUCE_CLUSTER,
        spacetime.TrfOperand.ACTIVATION,
        t_out,
        0,
        (),
        input_layouts=(("mid", t_mid_b),),
    )
    u_base = next(c for c in prog.parameters.choices[u_idx] if c.memory is work.MemorySpace.DM)
    v_base = next(c for c in prog.parameters.choices[v_idx] if c.memory is work.MemorySpace.DM)
    choices = list(prog.parameters.choices)
    choices[u_idx] = (replace(u_base, id=ChoiceId(0), mapping=real_u_a),)
    choices[v_idx] = (replace(v_base, id=ChoiceId(0), mapping=real_v_b),)
    layouts = {t.name: t for t in sched.tensors}
    base_params = replace(prog.parameters, choices=tuple(choices), edge_transfers=())
    all_edges = build_edge_transfers(base_params, layouts)
    assert all_edges

    sites, _, _ = pg.loops.collect_sites(sched.body, sched.counts, layouts)
    sites.sort(key=lambda site: (site.run.named, site.run.bind))

    for kind, expected_cls, expected_rust in (
        (spacetime.TransferKind.CLUSTER_SWAP, ClusterSwapMethod, "ClusterSwap>::new(), &mid)"),
        (spacetime.TransferKind.HBM_MULTICAST, HbmMulticastMethod, "Tdma>::new(), &mid)"),
    ):
        filtered = tuple(bt for bt in all_edges if bt.plan.kind is kind)
        assert filtered
        params_k = replace(base_params, edge_transfers=filtered)
        laws_k = (
            *pg.emit.allowed_laws(sites, params_k.choices, ()),
            *pg.emit.duration_laws(params_k.choices, len(params_k.shapes)),
            *pg.emit.precedence_laws(params_k, sites, v_ir),
            *pg.emit.capacity_laws(params_k, sites, params_k.compiler, v_ir),
        )
        prog_k = replace(prog, parameters=params_k, laws=laws_k)
        sol = solve_region(prog_k, BUDGET)
        assert isinstance(sol, search.RegionSolution)
        assert check_assignment(prog_k, sol.assignment) is None

        emitted, deriv = lower_derivation(sched, prog_k, sol.assignment)
        ins_rules = [r for r in deriv if isinstance(r, InsertTransfer)]
        assert len(ins_rules) == 1
        assert isinstance(ins_rules[0].method, expected_cls)
        assert check_realization(prog_k, sol.assignment, emitted, sched, deriv).items == ()
        assert check_scope(emitted, sched, include_counts=False).items == ()

        out_ssa = bridge.to_ssa(emitted, src_ssa)
        assert ssa.SsaSchedule.model_validate_json(out_ssa.model_dump_json()) == out_ssa
        rust = unquote_ssa(out_ssa)
        assert "Transfer::<mapping::" in rust
        assert expected_rust in rust


def test_residency_spill_emits_boundary_transfer_and_insert_transfer() -> None:
    """`build_edge_transfers` emits `Tdma` reload on `Residency(HBM)` producer -> `DM` consumer."""
    machine = Machine()
    t_in = dm_sym("x", rows=16, cols=256)
    t_mid = dm_sym("mid", rows=16, cols=256)
    t_out = dm_sym("out", rows=16, cols=256)

    src_ssa = ssa.SsaSchedule(
        family="unit::res_edge",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(2),),
        tensors={ssa.ValId(0): t_in, ssa.ValId(1): t_mid, ssa.ValId(2): t_out},
        body=(
            ssa.OpStep(
                id=ssa.StepId(0),
                op="OpU",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(0)),),
                outs=(ssa.ValId(1),),
            ),
            ssa.OpStep(
                id=ssa.StepId(1),
                op="OpV",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(1)),),
                outs=(ssa.ValId(2),),
            ),
        ),
    )
    sched = bridge.to_schedule_ir(src_ssa)
    v_ir = visa.VisaIr(
        "res_edge",
        1,
        work.Graph(
            (
                work.Ve("op:0", 10**6, 1, work.ComputeUnit.MAIN),
                work.Ve("op:1", 10**6, 1, work.ComputeUnit.MAIN),
            ),
            (work.Edge("op:0", "op:1", "data"),),
        ),
    )
    env = Envelope((AxisRange("Row", range(16, 17)), AxisRange("Hidden", range(256, 257))))
    prog = build(sched, v_ir, env, machine)
    u_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op:0")
    v_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op:1")
    hbm_u = next(c for c in prog.parameters.choices[u_idx] if c.memory is work.MemorySpace.HBM)
    dm_v = next(c for c in prog.parameters.choices[v_idx] if c.memory is work.MemorySpace.DM)

    assert any(
        int(bt.producer) == u_idx
        and int(bt.consumer) == v_idx
        and bt.producer_choice == hbm_u.id
        and bt.consumer_choice == dm_v.id
        and bt.plan.kind is spacetime.TransferKind.DMA_COPY
        for bt in prog.parameters.edge_transfers
    )

    pinned = replace(
        prog,
        laws=(
            *prog.laws,
            pg.law.Allowed("pin_u_hbm", (u_idx,), ((int(hbm_u.id),),)),
            pg.law.Allowed("pin_v_dm", (v_idx,), ((int(dm_v.id),),)),
        ),
    )
    sol = solve_region(pinned, BUDGET)
    assert isinstance(sol, search.RegionSolution)
    emitted, deriv = lower_derivation(sched, pinned, sol.assignment)
    assert any(isinstance(r, rw.Residency) and r.tensor == "mid" for r in deriv)
    ins_rules = [r for r in deriv if isinstance(r, InsertTransfer)]
    assert len(ins_rules) == 1
    assert isinstance(ins_rules[0].method, TdmaMethod)
    assert isinstance(ins_rules[0].dst, DmTensor)
    assert check_realization(pinned, sol.assignment, emitted, sched, deriv).items == ()
    assert check_scope(emitted, sched, include_counts=False).items == ()

    out_ssa = bridge.to_ssa(emitted, src_ssa)
    rust = unquote_ssa(out_ssa)
    assert "Transfer::<mapping::" in rust
    assert "Tdma>::new(), &mid)" in rust


def test_scaled_insert_and_remove_transfer_roundtrip_and_unquote_ssa() -> None:
    """`InsertTransfer` and `RemoveTransfer` preserve `Scaled` tensors through `unquote_ssa`."""
    machine = Machine()
    row_s = Symbol(symbol="Row", size=16)
    col_s = Symbol(symbol="Hidden", size=256)
    sc_s = Symbol(symbol="HiddenSc", size=2)
    d_in = DmTensor(
        name="x",
        scalar=Scalar.F8E4M3,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=Pair(left=row_s, right=col_s),
    )
    s_in = DmTensor(
        name="x_scales",
        scalar=Scalar.BF16,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=Pair(left=row_s, right=sc_s),
    )
    d_mid = d_in.model_copy(update={"name": "mid"})
    s_mid = s_in.model_copy(update={"name": "mid_scales"})
    d_out = dm_sym("out", rows=16, cols=256)

    src_ssa = ssa.SsaSchedule(
        family="unit::scaled_edge",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(2),),
        tensors={
            ssa.ValId(0): ssa.ScaledTensor(name="x", data=d_in, scale=s_in),
            ssa.ValId(1): ssa.ScaledTensor(name="mid", data=d_mid, scale=s_mid),
            ssa.ValId(2): d_out,
        },
        body=(
            ssa.OpStep(
                id=ssa.StepId(0),
                op="Quant",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(0)),),
                outs=(ssa.ValId(1),),
            ),
            ssa.OpStep(
                id=ssa.StepId(1),
                op="UseScaled",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(1)),),
                outs=(ssa.ValId(2),),
            ),
        ),
    )
    sched = bridge.to_schedule_ir(src_ssa)
    dst_hbm = hbm_sym("mid_hbm", rows=16, cols=256, scalar=Scalar.F8E4M3)
    ins_res = rw.apply(
        sched, InsertTransfer("mid", "out", "mid_hbm", dst_hbm, TdmaMethod()), machine
    )
    assert isinstance(ins_res, Ok)
    tmap = {t.name: t for t in ins_res.value.tensors}
    assert isinstance(tmap.get("mid_hbm"), HbmTensor)
    assert isinstance(tmap.get("mid_hbm_scales"), HbmTensor)

    out_ssa = bridge.to_ssa(ins_res.value, src_ssa)
    assert any(
        isinstance(t, ssa.ScaledTensor) and t.name == "mid_hbm" and isinstance(t.data, HbmTensor)
        for t in out_ssa.tensors.values()
    )
    rust = unquote_ssa(out_ssa)
    assert "pub type MidHbmScaled = Scaled<HbmTensor<" in rust
    assert "Transfer::<mapping::MidHbmScaled, Tdma>::new(), &mid)" in rust

    same_dm = d_mid.model_copy(update={"name": "mid_dup"})
    rt = rw.replay(
        sched,
        (
            InsertTransfer("mid", "out", "mid_dup", same_dm, DirectMethod(tu=Tu.SUB)),
            RemoveTransfer("mid_dup"),
        ),
        machine,
    )
    assert rt == Ok(sched)


def test_slice_factor_and_hbm_layout_derivation_proof_and_unquote_ssa() -> None:
    """`Derivation` emits `SliceFactor` & `HbmLayout`, passes `proof` and `unquote_ssa`."""
    machine = Machine()
    t_in = hbm_sym("inp", rows=16, cols=256)
    t_mid = dm_sym("mid", rows=16, cols=256, slice_mod=1)
    t_mid_sf4 = dm_sym("mid", rows=16, cols=256, slice_mod=4)
    t_out = hbm_sym("out", rows=16, cols=256)
    t_out_strided = t_out.model_copy(update={"element": Stride(inner=t_out.element, stride=2)})

    src_ssa = ssa.SsaSchedule(
        family="unit::space_rw",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(2),),
        tensors={ssa.ValId(0): t_in, ssa.ValId(1): t_mid, ssa.ValId(2): t_out},
        body=(
            ssa.OpStep(
                id=ssa.StepId(0),
                op="Transfer",
                method=TdmaMethod(),
                args=(ssa.TensorRef(val=ssa.ValId(0)),),
                outs=(ssa.ValId(1),),
            ),
            ssa.OpStep(
                id=ssa.StepId(1),
                op="Transfer",
                method=TdmaMethod(),
                args=(ssa.TensorRef(val=ssa.ValId(1)),),
                outs=(ssa.ValId(2),),
            ),
        ),
    )
    sched = bridge.to_schedule_ir(src_ssa)
    v_ir = visa.VisaIr(
        "space_rw",
        1,
        work.Graph(
            (
                work.Hbm("op:0", 16 * 256 * 2, 256, READ, work.Engine.TDMA),
                work.Hbm("op:1", 16 * 256 * 2, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (work.Edge("op:0", "op:1", "data"),),
        ),
    )
    env = Envelope((AxisRange("Row", range(16, 17)), AxisRange("Hidden", range(256, 257))))
    prog = build(sched, v_ir, env, machine)
    u_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op:0")
    v_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op:1")

    real_sf = spacetime.TensorRealization(
        spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.ACTIVATION, t_mid_sf4, 0, ()
    )
    real_hbm = spacetime.TensorRealization(
        spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.ACTIVATION, t_out_strided, 0, ()
    )
    u_ch = replace(prog.parameters.choices[u_idx][0], id=ChoiceId(0), mapping=real_sf)
    v_ch = replace(prog.parameters.choices[v_idx][0], id=ChoiceId(0), mapping=real_hbm)
    choices = list(prog.parameters.choices)
    choices[u_idx] = (u_ch,)
    choices[v_idx] = (v_ch,)
    layouts = {t.name: t for t in sched.tensors}
    params = replace(prog.parameters, choices=tuple(choices), edge_transfers=())
    edges = build_edge_transfers(params, layouts)
    params = replace(params, edge_transfers=edges)
    sites, _, _ = pg.loops.collect_sites(sched.body, sched.counts, layouts)
    sites.sort(key=lambda site: (site.run.named, site.run.bind))
    laws = (
        *pg.emit.allowed_laws(sites, params.choices, ()),
        *pg.emit.duration_laws(params.choices, len(params.shapes)),
        *pg.emit.precedence_laws(params, sites, v_ir),
        *pg.emit.capacity_laws(params, sites, params.compiler, v_ir),
    )
    prog_rw = replace(prog, parameters=params, laws=laws)
    sol = solve_region(prog_rw, BUDGET)
    assert isinstance(sol, search.RegionSolution)
    assert check_assignment(prog_rw, sol.assignment) is None

    emitted, deriv = lower_derivation(sched, prog_rw, sol.assignment)
    assert any(isinstance(r, SliceFactor) and r.tensor == "mid" and r.factor == 4 for r in deriv)
    assert any(isinstance(r, HbmLayout) and r.tensor == "out" and r.stride == 2 for r in deriv)
    assert check_realization(prog_rw, sol.assignment, emitted, sched, deriv).items == ()
    assert check_scope(emitted, sched, include_counts=False).items == ()

    out_ssa = bridge.to_ssa(emitted, src_ssa)
    assert ssa.SsaSchedule.model_validate_json(out_ssa.model_dump_json()) == out_ssa
    rust = unquote_ssa(out_ssa)
    assert "Hidden % 4" in rust
    assert "Hidden / 4" in rust
    assert "(Row, Hidden) / 2" in rust


def test_remove_transfer_end_to_end_solve_certify_and_unquote_ssa() -> None:
    """Redundant matching-layout `Transfer` elides via `RemoveTransfer` and `certify()==Ok`."""
    machine = Machine()
    t_x = dm_sym("x", rows=16, cols=256)
    t_a = dm_sym("a", rows=16, cols=256)
    t_dup = dm_sym("a_dup", rows=16, cols=256)
    t_b = dm_sym("b", rows=16, cols=256)

    src_ssa = ssa.SsaSchedule(
        family="unit::rm_e2e",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(3),),
        tensors={ssa.ValId(0): t_x, ssa.ValId(1): t_a, ssa.ValId(2): t_dup, ssa.ValId(3): t_b},
        body=(
            ssa.OpStep(
                id=ssa.StepId(0),
                op="Proj",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(0)),),
                outs=(ssa.ValId(1),),
            ),
            ssa.OpStep(
                id=ssa.StepId(1),
                op="Transfer",
                method=TdmaMethod(),
                args=(ssa.TensorRef(val=ssa.ValId(1)),),
                outs=(ssa.ValId(2),),
            ),
            ssa.OpStep(
                id=ssa.StepId(2),
                op="Act",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(2)),),
                outs=(ssa.ValId(3),),
            ),
        ),
    )
    sched = bridge.to_schedule_ir(src_ssa)
    v_ir = visa.VisaIr(
        "rm_e2e",
        1,
        work.Graph(
            (
                work.Ve("op:0", 2 * 10**6, 1, work.ComputeUnit.MAIN),
                work.Sram("op:1", 4 * 1024 * 1024, 1, False, 1),
                work.Ve("op:2", 2 * 10**6, 1, work.ComputeUnit.MAIN),
            ),
            (work.Edge("op:0", "op:1", "data"), work.Edge("op:1", "op:2", "data")),
        ),
    )
    env = Envelope((AxisRange("Row", range(16, 17)), AxisRange("Hidden", range(256, 257))))
    out = solve(sched, v_ir, env, machine, BUDGET)
    assert isinstance(out, Optimal | Bounded)
    deriv = out.certificate.regimes[0].derivation
    assert any(isinstance(r, RemoveTransfer) and r.bind == "a_dup" for r in deriv)

    cert = certify(out, sched, v_ir, env, machine)
    assert isinstance(cert, Ok), cert

    out_ssa = bridge.to_ssa(out.schedule, src_ssa)
    assert ssa.SsaSchedule.model_validate_json(out_ssa.model_dump_json()) == out_ssa
    assert all(t.name != "a_dup" for t in out_ssa.tensors.values())
    rust = unquote_ssa(out_ssa)
    assert "a_dup" not in rust
    assert "ADupDm" not in rust
    assert "s.op(Act::new(), &a)" in rust

    # Forged RemoveTransfer without identity choice must be rejected by proof.py
    prog = build(sched, v_ir, env, machine)
    non_id_ops = tuple(
        pg.OperationChoice(
            dec.operation,
            next(
                c.id
                for c in prog.parameters.choices[dec.operation]
                if not pg.boundary.is_identity_choice(c)
            ),
            dec.shift,
        )
        for dec in out.certificate.regimes[0].assignment.operations
    )
    forged_assign = replace(out.certificate.regimes[0].assignment, operations=non_id_ops)
    bad = check_realization(prog, forged_assign, out.schedule, sched, deriv)
    assert bad.items


def test_remove_transfer_rewires_tuple_each_and_branch_and_tile_load() -> None:
    """`RemoveTransfer` rewires tuple `Each` (`init`/`carry`/`result`), `Branch`, and `TileLoad`."""
    t_x = dm_sym("x", rows=16, cols=256)
    t_acc = dm_sym("acc", rows=16, cols=256)
    t_a = dm_sym("a", rows=16, cols=256)
    t_dup = dm_sym("a_dup", rows=16, cols=256)
    t_b = dm_sym("b", rows=16, cols=256)

    r_init_cp = Run(
        bind="a_dup",
        op="TileLoad",
        named="ld_same",
        position=(At(step=0),),
        operands=(Operand(name="a"),),
        output="a_dup",
        exec_method=TdmaMethod(),
    )
    r_a = Run(
        bind="a",
        op="Proj",
        named="proj",
        position=(At(step=0),),
        operands=(Operand(name="x"),),
        output="a",
        tu=Tu.MAIN,
    )
    r_b = Run(
        bind="b",
        op="Act",
        named="act",
        position=(Index(var="t"),),
        operands=(Operand(name="a_dup"), Operand(name="c0")),
        output="b",
        tu=Tu.MAIN,
    )
    br = Branch(
        axis="Row",
        threshold=8,
        reason=CrossoverReason(low_label="lo", high_label="hi"),
        guard=CountLe(axis="Row", threshold=8, count="rows"),
        then_body=(r_b,),
        else_body=(r_b,),
    )
    loop = Each(
        axis="Row",
        tile=16,
        count="rows",
        var="t",
        carry="(c0, c1)",
        init="(acc, a_dup)",
        bind="(out0, out1)",
        result="(c0, a_dup)",
        body=(br,),
    )
    sched = ScheduleIr(
        family="unit::rm_tuple",
        chips=1,
        counts=(("Row", "rows", 16),),
        tensors=(t_x, t_acc, t_a, t_dup, t_b),
        body=(r_a, r_init_cp, loop),
    )
    res = rw.apply(sched, RemoveTransfer("a_dup"))
    assert isinstance(res, Ok), res
    assert check_scope(res.value, sched, include_counts=False).items == ()
    out_loop = res.value.body[1]
    assert isinstance(out_loop, Each)
    assert out_loop.init == "(acc, a)"
    assert out_loop.result == "(c0, a)"
    out_br = out_loop.body[0]
    assert isinstance(out_br, Branch)
    assert isinstance(out_br.then_body[0], Run) and out_br.then_body[0].operands[0].name == "a"
    assert isinstance(out_br.else_body[0], Run) and out_br.else_body[0].operands[0].name == "a"
    assert all(t.name != "a_dup" for t in res.value.tensors)


def test_external_io_sink_transfer_is_not_elided_and_direct_switch_unquote() -> None:
    """External sink `Transfer` stays pinned; `Direct`/`Switch` `InsertTransfer` unquote."""
    machine = Machine()
    t_x = dm_sym("x", rows=16, cols=256)
    t_out = dm_sym("out", rows=16, cols=256)
    src_ssa = ssa.SsaSchedule(
        family="unit::pin_sink",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(1),),
        tensors={ssa.ValId(0): t_x, ssa.ValId(1): t_out},
        body=(
            ssa.OpStep(
                id=ssa.StepId(0),
                op="Transfer",
                method=TdmaMethod(),
                args=(ssa.TensorRef(val=ssa.ValId(0)),),
                outs=(ssa.ValId(1),),
            ),
        ),
    )
    sched = bridge.to_schedule_ir(src_ssa)
    v_ir = visa.VisaIr(
        "pin_sink",
        1,
        work.Graph((work.Sram("op:0", 16 * 256 * 2, 1, False, 1),), ()),
    )
    env = Envelope((AxisRange("Row", range(16, 17)), AxisRange("Hidden", range(256, 257))))
    out = solve(sched, v_ir, env, machine, BUDGET)
    assert isinstance(out, Optimal | Bounded)
    assert not any(isinstance(r, RemoveTransfer) for r in out.certificate.regimes[0].derivation)
    assert isinstance(certify(out, sched, v_ir, env, machine), Ok)

    # Also verify Switch<Main>, Switch<Sub>, Direct<Main>, Direct<Sub> InsertTransfer unquoting
    t_mid = dm_sym("mid", rows=16, cols=256)
    t_trf = TrfTensor(
        name="mid_trf",
        scalar=Scalar.BF16,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        lane=ONE,
        element=t_mid.element,
    )
    chain_ssa = ssa.SsaSchedule(
        family="unit::methods",
        chips=1,
        inputs=(ssa.ValId(0),),
        outputs=(ssa.ValId(2),),
        tensors={ssa.ValId(0): t_x, ssa.ValId(1): t_mid, ssa.ValId(2): t_out},
        body=(
            ssa.OpStep(
                id=ssa.StepId(0),
                op="OpU",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(0)),),
                outs=(ssa.ValId(1),),
            ),
            ssa.OpStep(
                id=ssa.StepId(1),
                op="OpV",
                method=DirectMethod(tu=Tu.MAIN),
                args=(ssa.TensorRef(val=ssa.ValId(1)),),
                outs=(ssa.ValId(2),),
            ),
        ),
    )
    chain_ir = bridge.to_schedule_ir(chain_ssa)
    sw_cfg = Broadcast1(slice1=4, slice0=4)
    for tag, dst, method, needle in (
        (
            "m_sw_main",
            t_mid,
            SwitchMethod(tu=Tu.MAIN, switch=sw_cfg),
            "Switch<Main>>::new(), &mid)",
        ),
        ("m_sw_sub", t_mid, SwitchMethod(tu=Tu.SUB, switch=sw_cfg), "Switch<Sub>>::new(), &mid)"),
        ("m_dir_main", t_trf, DirectMethod(tu=Tu.MAIN), "Direct<Main>>::new(), &mid)"),
        ("m_dir_sub", t_trf, DirectMethod(tu=Tu.SUB), "Direct<Sub>>::new(), &mid)"),
    ):
        res = rw.apply(chain_ir, InsertTransfer("mid", "out", tag, dst, method), machine)
        assert isinstance(res, Ok), res
        out_s = bridge.to_ssa(res.value, chain_ssa)
        assert ssa.SsaSchedule.model_validate_json(out_s.model_dump_json()) == out_s
        rs = unquote_ssa(out_s)
        assert needle in rs, rs
