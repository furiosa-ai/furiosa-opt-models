"""TDD tests for Phase 3A (`InsertTransfer`/`RemoveTransfer`) and 3B (`edge_transfers`/Fission)."""

from __future__ import annotations

from dataclasses import replace

from furiosa_opt_scheduler import search
from furiosa_opt_scheduler.ir import visa, work
from furiosa_opt_scheduler.ir.mapping import Broadcast, Modulo, Pair, Scalar, Symbol
from furiosa_opt_scheduler.ir.schedule import (
    At,
    Dma,
    Each,
    Index,
    InsertTransfer,
    IteratorKind,
    Operand,
    OpRole,
    RemoveTransfer,
    Run,
    ScheduleIr,
    TdmaMethod,
    Tu,
    unquote,
)
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor, HbmTensor, VrfTensor
from furiosa_opt_scheduler.machine import Duration, Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import Bounded, Optimal, certify, solve, solve_region
from furiosa_opt_scheduler.search import program as pg
from furiosa_opt_scheduler.search.certify import check_assignment
from furiosa_opt_scheduler.search.program import (
    AxisRange,
    BoundaryTransfer,
    ChoiceId,
    Envelope,
    build,
    fission,
    spacetime,
)
from furiosa_opt_scheduler.search.program.boundary import build_edge_transfers

ONE = Broadcast(size=1)
BUDGET = Duration.parse("5s")
READ = work.HbmDirection.READ
WRITE = work.HbmDirection.WRITE


def dm_tensor(
    name: str,
    elements: int,
    *,
    scalar: Scalar = Scalar.BF16,
    clusters: int = 1,
    slices: int = 1,
) -> DmTensor:
    """Builds a minimal `DmTensor` with explicit cluster/slice/element extents."""
    return DmTensor(
        name=name,
        scalar=scalar,
        chip=ONE,
        cluster=Broadcast(size=clusters),
        slice=Broadcast(size=slices),
        element=Broadcast(size=elements),
    )


def hbm_tensor(name: str, elements: int, *, scalar: Scalar = Scalar.BF16) -> HbmTensor:
    """Builds a minimal 1-chip `HbmTensor`."""
    return HbmTensor(name=name, scalar=scalar, chip=ONE, element=Broadcast(size=elements))


def chain_schedule() -> ScheduleIr:
    """Builds a 2-op `p -> c` schedule inside a tiled `Row` loop for rewrite testing."""
    pos = (Index(var="t"),)
    r_p = Run(
        bind="a",
        op="Proj",
        named="op_a",
        position=pos,
        operands=(Operand(name="x"),),
        output="a",
        axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    r_c = Run(
        bind="b",
        op="Act",
        named="op_b",
        position=pos,
        operands=(Operand(name="a"),),
        output="b",
        axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    loop = Each(
        axis="Row",
        tile=32,
        count="rows",
        var="t",
        carry="()",
        init=None,
        bind=None,
        result=None,
        body=(r_p, r_c),
    )
    return ScheduleIr(
        family="unit::xfer_rw",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(dm_tensor("x", 1024), dm_tensor("a", 1024), dm_tensor("b", 1024)),
        body=(loop,),
    )


def test_insert_transfer_valid_capacity_and_missing_edge() -> None:
    """`InsertTransfer` inserts after producer or before consumer, checking edges and capacity."""
    base = chain_schedule()
    machine = Machine()
    dst_hbm = hbm_tensor("a_hbm", 1024)
    ins = InsertTransfer("a", "b", "a_hbm", dst_hbm, TdmaMethod())

    res = rw.apply(base, ins, machine)
    assert isinstance(res, Ok)
    loop = res.value.body[0]
    assert isinstance(loop, Each)
    assert len(loop.body) == 3
    r_prod, r_xfer, r_cons = loop.body
    assert isinstance(r_prod, Run) and isinstance(r_xfer, Run) and isinstance(r_cons, Run)
    assert r_xfer.bind == "a_hbm"
    assert r_xfer.op == "Transfer"
    assert r_xfer.operands == (Operand(name="a"),)
    assert r_xfer.output == "a_hbm"
    assert r_xfer.role is OpRole.STORE
    assert r_xfer.exec_method == TdmaMethod()
    assert r_xfer.synthesized_dst is True
    assert r_xfer.dst_tensor == "a_hbm"
    assert r_cons.operands == (Operand(name="a_hbm"),)
    assert any(t.name == "a_hbm" and isinstance(t, HbmTensor) for t in res.value.tensors)

    r_w = Run(bind="w", op="Load", named="lw", position=(), operands=(), output="w", dma=Dma.TENSOR)
    r_use = Run(
        bind="y",
        op="Proj",
        named="mm",
        position=(Index(var="t"),),
        operands=(Operand(name="x"), Operand(name="w")),
        output="y",
        axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    outer_sched = ScheduleIr(
        family="unit::outer_xfer",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(dm_tensor("x", 1024), dm_tensor("w", 1024), dm_tensor("y", 1024)),
        body=(
            r_w,
            Each(axis="Row", tile=32, count="rows", var="t", carry="()", body=(r_use,)),
        ),
    )
    cross = rw.apply(
        outer_sched, InsertTransfer("w", "y", "w_copy", dm_tensor("w_copy", 1024), TdmaMethod())
    )
    assert isinstance(cross, Ok)
    assert len(cross.value.body) == 2
    inner_loop = cross.value.body[1]
    assert isinstance(inner_loop, Each) and len(inner_loop.body) == 2
    assert isinstance(inner_loop.body[0], Run) and inner_loop.body[0].bind == "w_copy"
    assert isinstance(inner_loop.body[1], Run)
    assert inner_loop.body[1].operands == (Operand(name="x"), Operand(name="w_copy"))

    huge_vrf = VrfTensor(
        name="a_vrf",
        scalar=Scalar.BF16,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=Broadcast(size=16 * 1024),
    )
    over = rw.apply(base, InsertTransfer("a", "b", "a_vrf", huge_vrf, TdmaMethod()), machine)
    assert isinstance(over, Err) and over.error.rule == "InsertTransfer"

    missing = rw.apply(base, InsertTransfer("b", "a", "bad", dst_hbm, TdmaMethod()), machine)
    assert isinstance(missing, Err) and missing.error.rule == "InsertTransfer"

    dup = rw.apply(base, InsertTransfer("a", "b", "a", dst_hbm, TdmaMethod()), machine)
    assert isinstance(dup, Err) and dup.error.rule == "InsertTransfer"


def test_remove_transfer_matching_elision_and_mismatch_rejection() -> None:
    """`RemoveTransfer` elides matching-layout transfers and rejects mismatched layouts."""
    pos = (Index(var="t"),)
    r_p = Run(bind="a", op="Proj", named="op_a", position=pos, operands=(), output="a", tu=Tu.MAIN)
    r_t = Run(
        bind="a_dup",
        op="Transfer",
        named="cp_a",
        position=pos,
        operands=(Operand(name="a"),),
        output="a_dup",
        exec_method=TdmaMethod(),
    )
    r_c = Run(
        bind="b",
        op="Act",
        named="op_b",
        position=pos,
        operands=(Operand(name="a_dup"),),
        output="b",
        tu=Tu.MAIN,
    )
    loop = Each(
        axis="Row",
        tile=32,
        count="rows",
        var="t",
        carry="()",
        result="a_dup",
        body=(r_p, r_t, r_c),
    )
    matching = ScheduleIr(
        family="unit::rm_xfer",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(dm_tensor("a", 1024), dm_tensor("a_dup", 1024), dm_tensor("b", 1024)),
        body=(loop,),
    )
    elided = rw.apply(matching, RemoveTransfer("a_dup"))
    assert isinstance(elided, Ok)
    out_loop = elided.value.body[0]
    assert isinstance(out_loop, Each)
    assert len(out_loop.body) == 2
    assert out_loop.result == "a"
    assert isinstance(out_loop.body[1], Run) and out_loop.body[1].operands == (Operand(name="a"),)
    assert all(t.name != "a_dup" for t in elided.value.tensors)

    mismatch_res = matching.model_copy(
        update={"tensors": (dm_tensor("a", 1024), hbm_tensor("a_dup", 1024), dm_tensor("b", 1024))}
    )
    bad_res = rw.apply(mismatch_res, RemoveTransfer("a_dup"))
    assert isinstance(bad_res, Err) and bad_res.error.rule == "RemoveTransfer"

    mismatch_lay = matching.model_copy(
        update={
            "tensors": (
                dm_tensor("a", 1024, slices=1),
                dm_tensor("a_dup", 1024, slices=2),
                dm_tensor("b", 1024),
            )
        }
    )
    bad_lay = rw.apply(mismatch_lay, RemoveTransfer("a_dup"))
    assert isinstance(bad_lay, Err) and bad_lay.error.rule == "RemoveTransfer"

    non_xfer = rw.apply(matching, RemoveTransfer("b"))
    assert isinstance(non_xfer, Err) and non_xfer.error.rule == "RemoveTransfer"


def test_rewrite_replay_residency_insert_remove_roundtrip() -> None:
    """`replay` combines `InsertTransfer`, `Residency`, and `RemoveTransfer` into a clean loop."""
    base = chain_schedule()
    machine = Machine()

    same_dst = dm_tensor("a_tmp", 1024)
    ident = rw.replay(
        base,
        (InsertTransfer("a", "b", "a_tmp", same_dst, TdmaMethod()), RemoveTransfer("a_tmp")),
        machine,
    )
    assert ident == Ok(base)

    hbm_dst = hbm_tensor("a_stage", 1024)
    inserted = rw.apply(base, InsertTransfer("a", "b", "a_stage", hbm_dst, TdmaMethod()), machine)
    assert isinstance(inserted, Ok)
    assert isinstance(rw.apply(inserted.value, RemoveTransfer("a_stage"), machine), Err)

    round_trip = rw.replay(
        base,
        (
            InsertTransfer("a", "b", "a_stage", hbm_dst, TdmaMethod()),
            rw.Residency("a_stage", work.MemorySpace.DM),
            RemoveTransfer("a_stage"),
        ),
        machine,
    )
    assert round_trip == Ok(base)


def test_boundary_edge_transfers_cpsat_conditional_activation() -> None:
    """Boundary `edge_transfers` activates in CP-SAT iff producer/consumer layouts differ."""
    machine = Machine()
    cl_cols = Modulo(inner=Symbol(symbol="Cols", size=4096), modulo=2)
    cl_k = Modulo(inner=Symbol(symbol="Reduce", size=4096), modulo=2)
    sl_cols = Modulo(inner=Symbol(symbol="Cols", size=4096), modulo=256)
    el_pair = Pair(left=Symbol(symbol="Row", size=16), right=Symbol(symbol="Reduce", size=4096))

    t_mid_a = DmTensor(
        name="mid", scalar=Scalar.BF16, chip=ONE, cluster=cl_cols, slice=sl_cols, element=el_pair
    )
    t_mid_b = t_mid_a.model_copy(update={"cluster": cl_k})
    t_out = DmTensor(
        name="out", scalar=Scalar.BF16, chip=ONE, cluster=cl_cols, slice=sl_cols, element=el_pair
    )
    t_aux = DmTensor(
        name="aux", scalar=Scalar.BF16, chip=ONE, cluster=cl_cols, slice=sl_cols, element=el_pair
    )
    t_sw = DmTensor(
        name="sw", scalar=Scalar.BF16, chip=ONE, cluster=cl_cols, slice=sl_cols, element=el_pair
    )

    pos0 = (At(step=0),)
    r_u = Run(
        bind="mid", op="OpU", named="op_u", position=pos0, operands=(), output="mid", tu=Tu.MAIN
    )
    r_v = Run(
        bind="out",
        op="OpV",
        named="op_v",
        position=pos0,
        operands=(Operand(name="mid"),),
        output="out",
        tu=Tu.MAIN,
    )
    r_bg = Run(
        bind="aux",
        op="Transfer",
        named="op_bg",
        position=pos0,
        operands=(),
        output="aux",
        dma=Dma.TENSOR,
    )
    r_sw = Run(
        bind="sw",
        op="BgSw",
        named="op_sw",
        position=pos0,
        operands=(),
        output="sw",
        tu=Tu.SUB,
    )
    sched = ScheduleIr(
        family="unit::boundary_edge",
        chips=1,
        counts=(("Row", "rows", 16), ("Cols", "cols", 4096), ("Reduce", "ks", 4096)),
        tensors=(t_mid_a, t_out, t_aux, t_sw),
        body=(r_u, r_v, r_bg, r_sw),
    )
    v_ir = visa.VisaIr(
        "boundary_edge",
        1,
        work.Graph(
            (
                work.Ve("op_u", 10**6, 1, work.ComputeUnit.MAIN),
                work.Ve("op_v", 10**6, 1, work.ComputeUnit.MAIN),
                work.Hbm("op_bg", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Switch("op_sw", 8 * 1024 * 1024, 4, "Broadcast1"),
            ),
            (),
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
    assert prog.constraints == prog.laws

    u_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op_u")
    v_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op_v")
    bg_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op_bg")
    sw_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "op_sw")

    real_u_a = spacetime.TensorRealization(
        spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.ACTIVATION, t_mid_a, 0, ()
    )
    real_u_b = spacetime.TensorRealization(
        spacetime.ClusterSharding.REDUCE_CLUSTER, spacetime.TrfOperand.ACTIVATION, t_mid_b, 0, ()
    )
    real_v_a = spacetime.TensorRealization(
        spacetime.ClusterSharding.OUT_CLUSTER,
        spacetime.TrfOperand.ACTIVATION,
        t_out,
        0,
        (),
        input_layouts=(("mid", t_mid_a),),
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
    bg_base = prog.parameters.choices[bg_idx][0]
    sw_base = next(c for c in prog.parameters.choices[sw_idx] if c.memory is work.MemorySpace.DM)

    new_choices = list(prog.parameters.choices)
    new_choices[u_idx] = (
        replace(u_base, id=ChoiceId(0), mapping=real_u_a),
        replace(u_base, id=ChoiceId(1), mapping=real_u_b),
    )
    new_choices[v_idx] = (
        replace(v_base, id=ChoiceId(0), mapping=real_v_a),
        replace(v_base, id=ChoiceId(1), mapping=real_v_b),
    )
    new_choices[bg_idx] = (replace(bg_base, id=ChoiceId(0)),)
    new_choices[sw_idx] = (replace(sw_base, id=ChoiceId(0)),)

    params_no_et = replace(prog.parameters, choices=tuple(new_choices), edge_transfers=())
    layouts = {t.name: t for t in sched.tensors}
    edge_xfers = build_edge_transfers(params_no_et, layouts)
    assert edge_xfers
    assert all(isinstance(et, BoundaryTransfer) for et in edge_xfers)
    pairs = {(int(et.producer_choice), int(et.consumer_choice)) for et in edge_xfers}
    assert (0, 0) not in pairs and (1, 1) not in pairs
    assert (0, 1) in pairs and (1, 0) in pairs
    assert all(et.costs[0].duration.upper.nanoseconds > 0 for et in edge_xfers)

    params_with_et = replace(params_no_et, edge_transfers=edge_xfers)
    sites, _, _ = pg.loops.collect_sites(sched.body, sched.counts, layouts)
    sites.sort(key=lambda site: (site.run.named, site.run.bind))
    laws = (
        *pg.emit.allowed_laws(sites, params_with_et.choices, ()),
        *pg.emit.duration_laws(params_with_et.choices, len(params_with_et.shapes)),
        *pg.emit.precedence_laws(params_with_et, sites, v_ir),
        *pg.emit.capacity_laws(params_with_et, sites, params_with_et.compiler, v_ir),
    )
    base_prog = replace(prog, parameters=params_with_et, laws=laws)

    pin_match = (
        pg.law.Allowed("pin_u_match", (u_idx,), ((0,),)),
        pg.law.Allowed("pin_v_match", (v_idx,), ((0,),)),
    )
    sol_match = solve_region(replace(base_prog, laws=(*laws, *pin_match)), BUDGET)
    assert isinstance(sol_match, search.RegionSolution)
    period_match = sol_match.assignment.shapes[0].period.to_ticks()

    pin_diff = (
        pg.law.Allowed("pin_u_diff", (u_idx,), ((0,),)),
        pg.law.Allowed("pin_v_diff", (v_idx,), ((1,),)),
    )
    sol_diff = solve_region(replace(base_prog, laws=(*laws, *pin_diff)), BUDGET)
    assert isinstance(sol_diff, search.RegionSolution)
    period_diff = sol_diff.assignment.shapes[0].period.to_ticks()
    min_bt_ticks = min(
        et.costs[0].duration.upper.to_ticks()
        for et in edge_xfers
        if int(et.producer_choice) == 0 and int(et.consumer_choice) == 1
    )
    u_dur = u_base.costs[0].duration.upper.to_ticks()
    v_dur = v_base.costs[0].duration.upper.to_ticks()
    assert period_diff >= u_dur + min_bt_ticks + v_dur
    assert period_diff > period_match

    sol_free = solve_region(base_prog, BUDGET)
    assert isinstance(sol_free, search.RegionSolution)
    u_pick = int(sol_free.assignment.operations[u_idx].choice)
    v_pick = int(sol_free.assignment.operations[v_idx].choice)
    assert u_pick == v_pick
    assert sol_free.assignment.shapes[0].period.to_ticks() == period_match

    hbm_only = tuple(
        et for et in edge_xfers if et.plan.kind is spacetime.TransferKind.HBM_MULTICAST
    )
    assert hbm_only
    params_tdma = replace(params_no_et, edge_transfers=hbm_only)
    laws_tdma = (
        *pg.emit.allowed_laws(sites, params_tdma.choices, ()),
        *pg.emit.duration_laws(params_tdma.choices, len(params_tdma.shapes)),
        *pg.emit.precedence_laws(params_tdma, sites, v_ir),
        *pg.emit.capacity_laws(params_tdma, sites, params_tdma.compiler, v_ir),
    )
    prog_tdma = replace(prog, parameters=params_tdma, laws=(*laws_tdma, *pin_diff))
    sol_tdma = solve_region(prog_tdma, BUDGET)
    assert isinstance(sol_tdma, search.RegionSolution)
    bt_tdma = next(
        et for et in hbm_only if int(et.producer_choice) == 0 and int(et.consumer_choice) == 1
    )
    bg_dur = bg_base.costs[0].duration.upper.to_ticks()
    bt_dur = bt_tdma.costs[0].duration.upper.to_ticks()
    assert sol_tdma.assignment.shapes[0].period.to_ticks() >= bg_dur + bt_dur
    assert check_assignment(prog_tdma, sol_tdma.assignment) is None

    sw_only = tuple(et for et in edge_xfers if et.plan.kind is spacetime.TransferKind.CLUSTER_SWAP)
    assert sw_only
    params_sw = replace(params_no_et, edge_transfers=sw_only)
    laws_sw = (
        *pg.emit.allowed_laws(sites, params_sw.choices, ()),
        *pg.emit.duration_laws(params_sw.choices, len(params_sw.shapes)),
        *pg.emit.precedence_laws(params_sw, sites, v_ir),
        *pg.emit.capacity_laws(params_sw, sites, params_sw.compiler, v_ir),
    )
    prog_sw = replace(prog, parameters=params_sw, laws=(*laws_sw, *pin_diff))
    sol_sw = solve_region(prog_sw, BUDGET)
    assert isinstance(sol_sw, search.RegionSolution)
    bt_sw = next(
        et for et in sw_only if int(et.producer_choice) == 0 and int(et.consumer_choice) == 1
    )
    sw_dur = sw_base.costs[0].duration.upper.to_ticks()
    bt_sw_dur = bt_sw.costs[0].duration.upper.to_ticks()
    assert sol_sw.assignment.shapes[0].period.to_ticks() >= sw_dur + bt_sw_dur
    assert check_assignment(prog_sw, sol_sw.assignment) is None


def test_multitensor_residual_mlp_fission_solve_and_certify() -> None:
    """Unified residual 3-weight MLP exceeding slice DM fissions at `mid` and passes `certify`."""
    machine = Machine()
    el_h = Pair(left=Symbol(symbol="RowCap", size=1024), right=Broadcast(size=4096))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el_h)
    l_pos, lt_pos = (Index(var="l"),), (Index(var="l"), Index(var="t"))
    ar = (("Row", IteratorKind.PARALLEL),)

    r_in = Run(
        bind="x",
        op="Transfer",
        named="load_x",
        position=lt_pos,
        operands=(Operand(name="inp"),),
        output="x",
        axes=ar,
        dma=Dma.TENSOR,
    )
    r_norm = Run(
        bind="xn",
        op="RmsNorm",
        named="norm",
        position=lt_pos,
        operands=(Operand(name="x"),),
        output="xn",
        axes=ar,
        tu=Tu.MAIN,
    )
    r_wg = Run(
        bind="wg",
        op="Transfer",
        named="load_wg",
        position=l_pos,
        operands=(),
        output="wg",
        dma=Dma.TENSOR,
    )
    r_gate = Run(
        bind="g",
        op="Contract",
        named="gate_proj",
        position=lt_pos,
        operands=(Operand(name="xn"), Operand(name="wg")),
        output="g",
        axes=ar,
        tu=Tu.MAIN,
    )
    r_wu = Run(
        bind="wu",
        op="Transfer",
        named="load_wu",
        position=l_pos,
        operands=(),
        output="wu",
        dma=Dma.TENSOR,
    )
    r_up = Run(
        bind="u",
        op="Contract",
        named="up_proj",
        position=lt_pos,
        operands=(Operand(name="xn"), Operand(name="wu")),
        output="u",
        axes=ar,
        tu=Tu.MAIN,
    )
    r_swiglu = Run(
        bind="mid",
        op="SwiGlu",
        named="swiglu",
        position=lt_pos,
        operands=(Operand(name="g"), Operand(name="u")),
        output="mid",
        axes=ar,
        tu=Tu.MAIN,
    )
    r_wd = Run(
        bind="wd",
        op="Transfer",
        named="load_wd",
        position=l_pos,
        operands=(),
        output="wd",
        dma=Dma.TENSOR,
    )
    r_down = Run(
        bind="down",
        op="Contract",
        named="down_proj",
        position=lt_pos,
        operands=(Operand(name="mid"), Operand(name="wd")),
        output="down",
        axes=ar,
        tu=Tu.MAIN,
    )
    r_add = Run(
        bind="y",
        op="ResidualAdd",
        named="residual_add",
        position=lt_pos,
        operands=(Operand(name="x"), Operand(name="down")),
        output="y",
        axes=ar,
        tu=Tu.MAIN,
    )
    r_out = Run(
        bind="out",
        op="Transfer",
        named="store_y",
        position=lt_pos,
        operands=(Operand(name="y"), Operand(name="inp")),
        output="out",
        move_operands=("inp",),
        axes=ar,
        dma=Dma.TENSOR,
    )

    row_loop = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="inp",
        bind="row_out",
        init="inp",
        result="out",
        body=(r_in, r_norm, r_wg, r_gate, r_wu, r_up, r_swiglu, r_wd, r_down, r_add, r_out),
    )
    layer_loop = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="inp",
        bind="layer_out",
        init="inp",
        result="row_out",
        body=(row_loop,),
    )

    wt_elems = 200 * 1024
    sched = ScheduleIr(
        family="unit::residual_mlp",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 1024)),
        tensors=(
            hbm_in,
            dm_tensor("x", 4096, clusters=2, slices=128),
            dm_tensor("xn", 4096, clusters=2, slices=128),
            dm_tensor("wg", wt_elems, scalar=Scalar.U8, clusters=1, slices=256),
            dm_tensor("g", 12288, clusters=2, slices=128),
            dm_tensor("wu", wt_elems, scalar=Scalar.U8, clusters=1, slices=256),
            dm_tensor("u", 12288, clusters=2, slices=128),
            dm_tensor("mid", 12288, clusters=2, slices=128),
            dm_tensor("wd", wt_elems, scalar=Scalar.U8, clusters=1, slices=256),
            dm_tensor("down", 4096, clusters=2, slices=128),
            dm_tensor("y", 4096, clusters=2, slices=128),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(layer_loop,),
    )
    v_ir = visa.VisaIr(
        "residual_mlp",
        1,
        work.Graph(
            (
                work.Hbm("load_x", 512 * 1024, 256, READ, work.Engine.TDMA),
                work.Ve("norm", 2 * 10**6, 1, work.ComputeUnit.MAIN),
                work.Hbm("load_wg", 50 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("gate_proj", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("load_wu", 50 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("up_proj", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("swiglu", 2 * 10**6, 1, work.ComputeUnit.MAIN),
                work.Hbm("load_wd", 50 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("down_proj", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("residual_add", 2 * 10**6, 1, work.ComputeUnit.MAIN),
                work.Hbm("store_y", 512 * 1024, 256, WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(256, 257)),))
    layouts = {t.name: t for t in sched.tensors}

    sp_mid = fission.split_steps(row_loop, "mid", layouts)
    assert sp_mid is not None
    assert sp_mid.spills == ("mid",) and sp_mid.reload_carry is True
    sp_gate = fission.split_steps(row_loop, "g", layouts)
    assert sp_gate is not None
    assert set(sp_gate.spills) == {"xn", "g"} and sp_gate.reload_carry is True

    cuts = fission.find_cuts(sched, v_ir, env, machine)
    assert cuts == ("mid",)

    out = solve(sched, v_ir, env, machine, BUDGET)
    assert isinstance(out, Optimal | Bounded)
    assert out.certificate.regimes[0].fission == ("mid",)
    cert = certify(out, sched, v_ir, env, machine)
    assert isinstance(cert, Ok), f"certify failed: {cert}"
    src = unquote(out.schedule)
    assert src.count("Tile<Row, 64>") == 2
    assert "mid_p2" in src and "mid_hbm" in src

    f_gate = fission.apply_fission(sched, ("g",))
    assert f_gate is not None
    prog_gate = build(f_gate, v_ir, env, machine, pg.BuildOptions(floor_schedule=sched))
    sol_gate = solve_region(prog_gate, BUDGET)
    assert isinstance(sol_gate, search.RegionSolution)
    assert check_assignment(prog_gate, sol_gate.assignment) is None
    assert unquote(f_gate).count("Tile<Row, 64>") == 2
