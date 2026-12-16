"""Proof Axiom 1, 2, and 6 gates: solver/oracle/verifier, monotonicity, physics separation."""

from __future__ import annotations

import ast
import inspect
import itertools
from dataclasses import replace
from pathlib import Path

import pytest

from furiosa_opt_scheduler import cost, search
from furiosa_opt_scheduler import optimization as opt
from furiosa_opt_scheduler.cost import duration as dur_mod
from furiosa_opt_scheduler.ir import mapping, schedule, visa, work
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor, HbmTensor, TrfTensor, VrfTensor
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search import program as pg
from furiosa_opt_scheduler.search.certify import check_assignment
from furiosa_opt_scheduler.search.program.assignment import OperationChoice, ShapeTiming

ONE = mapping.Broadcast(size=1)
BUDGET = Duration.parse("5s")


def dm_t(name: str, byte_count: int) -> DmTensor:
    """Builds a minimal DM tensor of `byte_count` chip bytes, sharded across 512 slices if large."""
    cl, sl, rem = (
        (mapping.Broadcast(size=2), mapping.Broadcast(size=256), byte_count // 512)
        if byte_count > 512 * 1024 and byte_count % 512 == 0
        else (ONE, ONE, byte_count)
    )
    return DmTensor(
        name=name, scalar=mapping.Scalar.U8, chip=ONE, cluster=cl, slice=sl,
        element=mapping.Broadcast(size=rem),
    )  # fmt: skip


def hbm_t(name: str, byte_count: int) -> HbmTensor:
    """Builds a minimal 1-chip HBM tensor of `byte_count` bytes."""
    el = mapping.Broadcast(size=byte_count)
    return HbmTensor(name=name, scalar=mapping.Scalar.U8, chip=ONE, element=el)


def mk_run(
    bind: str,
    named: str,
    inputs: tuple[str, ...] = (),
    *,
    tu: schedule.Tu | None = None,
    dma: schedule.Dma | None = None,
) -> schedule.Run:
    """Builds a zero-position `Run` with optional `tu` or `dma`."""
    ops = tuple(schedule.Operand(name=n) for n in inputs)
    return schedule.Run(
        bind=bind, op="Op", named=named, position=(), operands=ops, output=bind, tu=tu, dma=dma
    )


def test_axiom1_small_dag_solver_matches_exhaustive_oracle_and_verifier() -> None:
    """Axiom 1: CP-SAT matches exhaustive oracle on small DAGs and rejects duplicate unit caps."""
    durs = (2, 3, 2)
    best_oracle = min(
        max(s[i] + durs[i] for i in range(3))
        for s in itertools.product(range(8), repeat=3)
        if s[0] + durs[0] <= s[2] and (s[0] + durs[0] <= s[1] or s[1] + durs[1] <= s[0])
    )
    dems = (opt.CspDemand(0, (0,), 1), opt.CspDemand(1, (1,), 1))
    spec = opt.CspSpec(
        num_ops=3, num_shapes=1, choice_shift_max=((0,), (0,), (0,)), shape_floors=(1,),
        durations=tuple(opt.CspDuration(f"d{i}", i, 0, ((0, durs[i]),)) for i in range(3)),
        precedences=(opt.CspPrecedence("p02", 0, 2, 0),),
        capacities=(opt.CspCapacity("eng", 0, 1, dems),),
    )  # fmt: skip
    res = opt.solve_csp(spec)
    assert isinstance(res, opt.CspOptimal) and res.shapes[0].period == best_oracle

    dup_dems = (opt.CspDemand(0, (0,), 1), opt.CspDemand(0, (0,), 1))
    dup = opt.CspSpec(
        num_ops=1, num_shapes=1, choice_shift_max=((0,),), shape_floors=(1,),
        durations=(opt.CspDuration("d0", 0, 0, ((0, 1),)),),
        capacities=(opt.CspCapacity("cap1", 0, 1, dup_dems),),
    )  # fmt: skip
    assert isinstance(opt.solve_csp(dup), opt.CspProvenInfeasible)


def test_axiom1_zero_limit_zero_tick_memory_and_empty_program_infeasibility() -> None:
    """Axiom 1: Zero-tick DM at `limit=0` and empty program with `pinned_outer_ppns=1` fail."""
    machine, env = Machine(), pg.Envelope(())
    zero_c = Compiler(sram_reserve=0.95, enforce_ppn=True)
    assert zero_c.ppn_limit(machine) == 0

    z_op = mk_run("z_dm", "zero_op", dma=schedule.Dma.TENSOR)
    sched_z = schedule.ScheduleIr(
        family="unit::zero_tick_mem", chips=1, counts=(),
        tensors=(dm_t("z_dm", 16 << 20),), body=(z_op,),
    )  # fmt: skip
    v_z = visa.VisaIr(
        "zero_tick_mem", 1, work.Graph((), ()),
        origin_output_dm={"zero_op": 16 << 20}, origin_peak_ppns={"zero_op": 2},
    )  # fmt: skip
    prog_z = pg.build(sched_z, v_z, env, pg.Target(machine, zero_c))
    assert isinstance(search.solve_region(prog_z, BUDGET), search.ProvenInfeasible)
    bogus = pg.Assignment(
        (), (), (OperationChoice(0, pg.ChoiceId(0), 0),), (),
        (ShapeTiming(0, Duration.ZERO, (Duration.ZERO,), (Duration.ZERO,)),),
    )  # fmt: skip
    assert check_assignment(prog_z, bogus) is not None

    empty_s = schedule.ScheduleIr(family="unit::empty", chips=1, counts=(), tensors=(), body=())
    v_e = visa.VisaIr("empty_pinned", 1, work.Graph((), ()), pinned_outer_ppns=1)
    assert isinstance(
        search.solve_region(pg.build(empty_s, v_e, env, pg.Target(machine, zero_c)), BUDGET),
        search.ProvenInfeasible,
    )
    empty_csp = opt.CspSpec(
        num_ops=0, num_shapes=1, choice_shift_max=(), shape_floors=(1,),
        capacities=(opt.CspCapacity("ppn", 0, 0, (opt.CspDemand(None, (), 1),), True),),
    )  # fmt: skip
    assert isinstance(opt.solve_csp(empty_csp), opt.CspProvenInfeasible)


def test_axiom2_resource_monotonicity_exact_gcd_and_zero_ppn_gate() -> None:
    """Axiom 2: Exact GCD is monotonic (`65536` vs `65537`), and `ppn_limit=0` stays infeasible."""
    for limit in (65536, 65537):
        dems = (opt.CspDemand(0, (0,), 65535), opt.CspDemand(0, (0,), 1))
        spec = opt.CspSpec(
            num_ops=1, num_shapes=1, choice_shift_max=((0,),), shape_floors=(1,),
            durations=(opt.CspDuration("d0", 0, 0, ((0, 1),)),),
            capacities=(opt.CspCapacity("cap", 0, limit, dems),),
        )  # fmt: skip
        assert isinstance(opt.solve_csp(spec), opt.CspOptimal)

    machine, env = Machine(), pg.Envelope(())
    body = (
        mk_run("a_dm", "load_a", dma=schedule.Dma.TENSOR),
        mk_run("y_hbm", "comp", ("a_dm",), tu=schedule.Tu.MAIN),
    )
    sched = schedule.ScheduleIr(
        family="unit::ppn_zero_gate", chips=1, counts=(),
        tensors=(dm_t("a_dm", 8 << 20), hbm_t("y_hbm", 4096)), body=body,
    )  # fmt: skip
    items = (
        work.Hbm("load_a", 8 << 20, 256, work.HbmDirection.READ, work.Engine.TDMA),
        work.Dpe("comp", 10**9, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
    )
    v_ir = visa.VisaIr(
        "ppn_zero_gate", 1, work.Graph(items, ()),
        origin_peak_dm={"load_a": 8 << 20, "comp": 8 << 20},
        origin_output_dm={"load_a": 8 << 20}, origin_peak_ppns={"comp": 1},
    )  # fmt: skip
    loose = pg.build(sched, v_ir, env, pg.Target(machine, Compiler(enforce_ppn=True)))
    assert isinstance(search.solve_region(loose, BUDGET), search.RegionSolution)
    zero_t = pg.Target(machine, Compiler(sram_reserve=0.95, enforce_ppn=True))
    assert isinstance(
        search.solve_region(pg.build(sched, v_ir, env, zero_t), BUDGET), search.ProvenInfeasible
    )

    compiler = Compiler()
    assert not hasattr(compiler, "dm_ppn_bytes")
    assert compiler.ppn_bytes(machine) == 16 << 20 and compiler.ppn_limit(machine) == 32
    pe = machine.chip.cluster.pe
    tiny_pe = replace(pe, slices=1, sram=replace(pe.sram, dm=1))
    tiny_cl = replace(machine.chip.cluster, pes=1, pe=tiny_pe)
    tiny_m = replace(machine, chip=replace(machine.chip, clusters=1, cluster=tiny_cl))
    assert Compiler(sram_reserve=0.9).dm_limit(tiny_m) == 0
    bad_pe = replace(pe, sram=replace(pe.sram, page=0))
    bad_m = replace(
        machine, chip=replace(machine.chip, cluster=replace(machine.chip.cluster, pe=bad_pe))
    )
    with pytest.raises(ValueError, match="positive"):
        compiler.ppn_bytes(bad_m)


def test_single_scheduler_lexicographic_pdma_critical_chain() -> None:
    """Option A: Magic-free `(z, sum(shifts), sum(start))` solves Oracle chain in `102` ticks."""
    exact_spec = opt.CspSpec(
        num_ops=4, num_shapes=1, choice_shift_max=((0,), (0,), (0,), (0,)), shape_floors=(100,),
        durations=(
            opt.CspDuration("dA", 0, 0, ((0, 1),)), opt.CspDuration("dQ", 1, 0, ((0, 1),)),
            opt.CspDuration("dB", 2, 0, ((0, 100),)), opt.CspDuration("dP", 3, 0, ((0, 100),)),
        ),
        precedences=(opt.CspPrecedence("AQ", 0, 1, 0), opt.CspPrecedence("QB", 1, 2, 0)),
        capacities=(
            opt.CspCapacity("main", 0, 1, (opt.CspDemand(0, (0,), 1), opt.CspDemand(2, (2,), 1))),
            opt.CspCapacity("pdma", 0, 1, (opt.CspDemand(1, (1,), 1), opt.CspDemand(3, (3,), 1))),
        ),
    )  # fmt: skip
    res = opt.solve_csp(exact_spec)
    assert isinstance(res, opt.CspOptimal) and res.shapes[0].period == 102
    assert res.shapes[0].starts == (0, 1, 2, 2)

    machine = Machine(chips=4)
    body = (
        mk_run("p", "op_p", dma=schedule.Dma.PCIE),
        mk_run("a", "op_a", tu=schedule.Tu.MAIN),
        mk_run("q", "op_q", ("a",), dma=schedule.Dma.PCIE),
        mk_run("b", "op_b", ("q",), tu=schedule.Tu.MAIN),
    )
    sched = schedule.ScheduleIr(family="unit::p1_8_hol", chips=4, counts=(), tensors=(), body=body)
    items = (
        work.Ve("op_a", 10**5, 1, work.ComputeUnit.MAIN),
        work.Link("op_q", 4096, 4, work.LinkKind.PCIE),
        work.Dpe("op_b", 2 * 10**11, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
        work.Link("op_p", 16 << 20, 4, work.LinkKind.PCIE),
    )
    v_ir = visa.VisaIr("p1_8_hol", 4, work.Graph(items, ()))
    out = search.solve(sched, v_ir, pg.Envelope(()), machine, BUDGET)
    assert isinstance(out, search.Optimal)
    assert isinstance(search.certify(out, sched, v_ir, pg.Envelope(()), machine), Ok)
    assert [s.bind for s in out.schedule.body if isinstance(s, schedule.Run)] == [
        "a",
        "q",
        "p",
        "b",
    ]


def test_axiom6_physics_compiler_separation_ground_truth_and_shared_ve() -> None:
    """Axiom 6: Zero unowned `duration.py` constants, `floor` compiler-invariant, VE shared."""
    tree = ast.parse(Path(inspect.getfile(dur_mod)).read_text(encoding="utf-8"))
    unowned = [
        t.id for s in tree.body if isinstance(s, ast.Assign)
        for t in s.targets if isinstance(t, ast.Name) and t.id != "__all__"
    ]  # fmt: skip
    assert not unowned, f"unowned constants in cost/duration.py: {unowned}"

    m = Machine()
    pe = m.chip.cluster.pe
    assert m.chip.core_clock == 2.0e9 and m.chip.tcp_clock == 1.0e9 and m.chip.clock == 1.0e9
    assert not hasattr(pe, "code")
    assert pe.sram.vrf == 8 * 1024 and pe.sram.vrf_cache == 1024 and pe.sram.vrf_usable == 7 * 1024
    assert pe.tu.dpe.mac_rows == 8 and pe.tu.dpe.fp8_cols == 64 and pe.tu.dpe.bf16_cols == 32
    assert m.chip.hbm.clock == 5.2e9 and m.chip.hbm.bus_width == 256
    assert m.chip.hbm.read_sector == 256 and m.chip.hbm.write_sector == 256

    body = (mk_run("a", "ve_m", tu=schedule.Tu.MAIN), mk_run("b", "ve_s", tu=schedule.Tu.SUB))
    sched = schedule.ScheduleIr(family="unit::shared_ve", chips=1, counts=(), tensors=(), body=body)
    ve_m = work.Ve("ve_m", 10**8, 1, work.ComputeUnit.MAIN)
    ve_s = work.Ve("ve_s", 10**8, 1, work.ComputeUnit.SUB)
    v_ir = visa.VisaIr("shared_ve", 1, work.Graph((ve_m, ve_s), ()))
    assert cost.floor(sched, v_ir, cost.Shape(()), m).bottleneck is cost.Resource.VE
    solo = cost.estimate(visa.VisaIr("v", 1, work.Graph((ve_m,), ())), cost.Shape(()), m)
    both = cost.estimate(v_ir, cost.Shape(()), m)
    assert both.total.midpoint.microseconds >= 2.0 * solo.total.midpoint.microseconds - 1e-6
    prog = pg.build(sched, v_ir, pg.Envelope(()), m)
    ve_caps = [
        e for e in prog.laws if isinstance(e, pg.law.Capacity) and e.resource == pg.ResourceId.VE
    ]
    assert len(ve_caps) == 1 and ve_caps[0].limit == 1
    assert len({d.owner for d in ve_caps[0].demands}) == 2

    dpe_m = work.Dpe("dpe_m", 10**10, mapping.Scalar.BF16, work.ComputeUnit.MAIN)
    dpe_s = work.Dpe("dpe_s", 10**10, mapping.Scalar.BF16, work.ComputeUnit.SUB)
    dpe_sched = schedule.ScheduleIr(
        family="unit::shared_dpe",
        chips=1,
        counts=(),
        tensors=(),
        body=(mk_run("a", "dpe_m", tu=schedule.Tu.MAIN), mk_run("b", "dpe_s", tu=schedule.Tu.SUB)),
    )
    dpe_vir = visa.VisaIr("shared_dpe", 1, work.Graph((dpe_m, dpe_s), ()))
    dpe_solo = cost.estimate(visa.VisaIr("d", 1, work.Graph((dpe_m,), ())), cost.Shape(()), m)
    dpe_both = cost.estimate(dpe_vir, cost.Shape(()), m)
    assert dpe_both.total.midpoint.microseconds >= 2.0 * dpe_solo.total.midpoint.microseconds - 1e-6
    dpe_prog = pg.build(dpe_sched, dpe_vir, pg.Envelope(()), m)
    dpe_caps = [
        e
        for e in dpe_prog.laws
        if isinstance(e, pg.law.Capacity) and e.resource == pg.ResourceId.DPE
    ]
    assert len(dpe_caps) == 1 and dpe_caps[0].limit == 1
    assert len({d.owner for d in dpe_caps[0].demands}) == 2

    ve_bf16 = cost.duration(
        work.Ve("v", 16 * 10**6, 1, work.ComputeUnit.MAIN, dtype=mapping.Scalar.BF16),
        MemoryContention.UNCONTENDED,
        m,
    )
    ve_f32 = cost.duration(
        work.Ve("v", 16 * 10**6, 1, work.ComputeUnit.MAIN, dtype=mapping.Scalar.F32),
        MemoryContention.UNCONTENDED,
        m,
    )
    assert pe.tu.ve.ways == 8 and pe.tu.ve.fp_ways == 4
    assert ve_f32.midpoint.microseconds > 1.7 * ve_bf16.midpoint.microseconds

    fill_sub = work.Sram("f", 2 * 256 * 4096, 8, False, slice_bytes=4096, unit=work.ComputeUnit.SUB)
    ideal_fill = cost.duration(fill_sub, MemoryContention.UNCONTENDED, m, Compiler.ideal())
    slow_fill = cost.duration(
        fill_sub, MemoryContention.UNCONTENDED, m, Compiler(sub_trf_scale=3.0)
    )
    assert slow_fill.midpoint.microseconds > 2.4 * ideal_fill.midpoint.microseconds


def test_tensor_mapping_slice_factor_discovers_idle_slice_scatter() -> None:
    """`Space[TensorMapping]` discovers idle-slice row scattering while obeying HW caps."""
    m = Machine()
    el_16x256 = mapping.Pair(
        left=mapping.Symbol(symbol="Row", size=16), right=mapping.Broadcast(size=256)
    )
    hbm_src = HbmTensor(
        name="x_hbm", scalar=mapping.Scalar.BF16, chip=ONE,
        element=mapping.Pair(left=mapping.Symbol(symbol="Red", size=16), right=el_16x256),
    )  # fmt: skip
    red_sl = mapping.Symbol(symbol="Red", size=16)
    dm_base = DmTensor(
        name="x_dm", scalar=mapping.Scalar.BF16, chip=ONE,
        cluster=mapping.Broadcast(size=2), slice=red_sl, element=el_16x256,
    )  # fmt: skip
    spec = search.space.LayoutSpec(dm_base, "Row", hbm_aligned=True, reduce_axes=frozenset({"Red"}))
    sp = search.space.slice_factor_space(spec, {"Row": 16, "Red": 16}, m)
    assert [c.slice_factor for c in sp.items] == [1, 2, 4, 8, 16]
    for cand in sp.items:
        assert cand.tensor.slice.allocated({"Row": 16, "Red": 16}) <= 256
        assert cand.trf_bytes <= m.chip.cluster.pe.sram.trf
        assert cand.vrf_bytes <= m.chip.cluster.pe.sram.vrf_usable
        assert cand.tensor.slice_size({"Row": 16, "Red": 16}) % 256 == 0
        if cand.slice_factor > 1:
            assert isinstance(cand.tensor.slice, mapping.Pair) and cand.tensor.slice.right == red_sl
    base_choice = next(c for c in sp.items if c.slice_factor == 1)
    best_choice = next(c for c in sp.items if c.slice_factor == 16)
    assert base_choice.reduce_pass == 2 and best_choice.reduce_pass == 1

    ranked = search.space.scored_slice_layouts(hbm_src, spec, {"Row": 16, "Red": 16}, m)
    assert ranked[0][0].slice_factor == 16
    assert ranked[0][2].midpoint.microseconds < ranked[-1][2].midpoint.microseconds

    strict_sp = search.space.slice_factor_space(
        search.space.LayoutSpec(dm_base, "Row", hbm_aligned=True, allow_multi_pass=False),
        {"Row": 16, "Red": 16}, m,
    )  # fmt: skip
    assert 1 not in [c.slice_factor for c in strict_sp.items]
    assert 16 in [c.slice_factor for c in strict_sp.items]


def test_regfile_outer_shift_wrap_and_scaled_vrf_gates() -> None:
    """`Scaled<Trf, Vrf>` VRF scales, outer TRF shift gate, and inner VRF carry cap."""
    m, env = Machine(), pg.Envelope((pg.AxisRange("Layer", range(4, 5)),))
    one = ONE

    def trf_t(name: str, byte_count: int) -> TrfTensor:
        return TrfTensor(
            name=name, scalar=mapping.Scalar.U8, chip=one, cluster=one, slice=one,
            lane=one, element=mapping.Broadcast(size=byte_count),
        )  # fmt: skip

    def vrf_t(name: str, byte_count: int) -> VrfTensor:
        return VrfTensor(
            name=name, scalar=mapping.Scalar.U8, chip=one, cluster=one, slice=one,
            element=mapping.Broadcast(size=byte_count),
        )  # fmt: skip

    l_pos = (schedule.Index(var="l", shift=0),)
    w_dm = schedule.Run(
        bind="w_dm", op="Load", named="w_dm", position=l_pos, operands=(),
        output="w_dm", dma=schedule.Dma.TENSOR,
    )  # fmt: skip
    w_trf = schedule.Run(
        bind="w_trf", op="Transfer", named="w_trf", position=l_pos,
        operands=(schedule.Operand(name="w_dm"),), output="w_trf",
        outputs=("w_trf", "w_trf_scales"), tu=schedule.Tu.SUB,
    )  # fmt: skip
    attn = schedule.Run(
        bind="attn", op="Attend", named="attn", position=l_pos,
        operands=(schedule.Operand(name="x"),), output="attn", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    proj = schedule.Run(
        bind="y", op="Contract", named="proj", position=l_pos,
        operands=(schedule.Operand(name="attn"), schedule.Operand(name="w_trf")),
        output="y", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    layer = schedule.Each(
        axis="Layer", tile=None, count="layers", var="l", carry="x",
        bind="l_out", init="x", result="y", body=(w_dm, w_trf, attn, proj),
    )  # fmt: skip
    sched = schedule.ScheduleIr(
        family="unit::outer_reg_gate", chips=1, counts=(("Layer", "layers", 4),),
        tensors=(
            dm_t("x", 4096), dm_t("w_dm", 32768), trf_t("w_trf", 32768),
            vrf_t("w_trf_scales", 1024), dm_t("attn", 4096), dm_t("y", 4096),
        ),
        body=(layer,),
    )  # fmt: skip
    v_ir = visa.VisaIr(
        "outer_reg_gate", 1,
        work.Graph(
            (
                work.Hbm("w_dm", 4 << 20, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Sram("w_trf", 2 << 20, 8, False),
                work.Dpe("attn", 2 * 10**8, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("proj", 2 * 10**8, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
            (
                work.Allocation("attn", work.MemorySpace.TRF, 32768, 32768),
                work.Allocation("attn", work.MemorySpace.VRF, 4096, 4096),
            ),
        ),
    )  # fmt: skip
    prog = pg.build(sched, v_ir, env, m)
    idx = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    w_trf_ch = prog.parameters.choices[idx["w_trf"]][0]
    assert w_trf_ch.trf_live_to_consumers and w_trf_ch.vrf_live_to_consumers
    assert w_trf_ch.costs[0].trf == 32768 and w_trf_ch.costs[0].vrf == 1024
    assert all(c.shift_max == 0 for c in prog.parameters.choices[idx["w_trf"]])
    assert any(c.shift_max == 1 for c in prog.parameters.choices[idx["w_dm"]])
    out = search.solve(sched, v_ir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, v_ir, env, m), Ok)
    assert out.certificate.regimes[0].assignment.operations[idx["w_trf"]].shift == 0
    patched_choices = tuple(
        tuple(replace(c, shift_max=1) for c in row) if i == idx["w_trf"] else row
        for i, row in enumerate(prog.parameters.choices)
    )
    sites, _, _ = pg.loops.collect_sites(
        sched.body, sched.counts, {t.name: t for t in sched.tensors}
    )
    sites.sort(key=lambda st: (st.run.named, st.run.bind))
    wrapped_laws = tuple(
        pg.emit.capacity_laws(replace(prog.parameters, choices=patched_choices), sites)
    )
    trf_cap = next(c for c in wrapped_laws if c.resource == pg.ResourceId.TRF)
    vrf_cap = next(c for c in wrapped_laws if c.resource == pg.ResourceId.VRF)
    assert any(d.owner == idx["w_trf"] and d.wrap for d in trf_cap.demands)
    assert any(d.owner == idx["w_trf"] and d.wrap for d in vrf_cap.demands)

    lt_pos = (schedule.Index(var="l", shift=0), schedule.Index(var="t", shift=0))
    lto_pos = (*lt_pos, schedule.Index(var="o", shift=0))
    w1_l = schedule.Run(
        bind="w1_dm", op="Load", named="w1_dm", position=l_pos, operands=(),
        output="w1_dm", dma=schedule.Dma.TENSOR,
    )  # fmt: skip
    w2_l = schedule.Run(
        bind="w2_dm", op="Load", named="w2_dm", position=l_pos, operands=(),
        output="w2_dm", dma=schedule.Dma.TENSOR,
    )  # fmt: skip
    w3_l = schedule.Run(
        bind="w3_dm", op="Load", named="w3_dm", position=l_pos, operands=(),
        output="w3_dm", dma=schedule.Dma.TENSOR,
    )  # fmt: skip
    act = schedule.Run(
        bind="act", op="Transfer", named="act", position=lt_pos,
        operands=(schedule.Operand(name="x"),), output="act",
        outputs=("act", "act_scales"), tu=schedule.Tu.SUB,
    )  # fmt: skip
    s1 = schedule.Run(
        bind="s1", op="Transfer", named="s1", position=lt_pos,
        operands=(schedule.Operand(name="w1_dm"),), output="s1", tu=schedule.Tu.SUB,
    )  # fmt: skip
    c1 = schedule.Run(
        bind="c1", op="Contract", named="c1", position=lt_pos,
        operands=(schedule.Operand(name="act"), schedule.Operand(name="s1")),
        output="c1", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    s2 = schedule.Run(
        bind="s2", op="Transfer", named="s2", position=lt_pos,
        operands=(schedule.Operand(name="w2_dm"),), output="s2", tu=schedule.Tu.SUB,
    )  # fmt: skip
    c2 = schedule.Run(
        bind="c2", op="Contract", named="c2", position=lt_pos,
        operands=(schedule.Operand(name="act"), schedule.Operand(name="s2")),
        output="c2", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    mid = schedule.Run(
        bind="mid", op="Act", named="mid", position=lt_pos,
        operands=(schedule.Operand(name="c1"), schedule.Operand(name="c2")),
        output="mid", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    da = schedule.Run(
        bind="da", op="Transfer", named="da", position=lto_pos,
        operands=(schedule.Operand(name="mid"),), output="da",
        outputs=("da", "da_scales"), tu=schedule.Tu.SUB,
    )  # fmt: skip
    s3 = schedule.Run(
        bind="s3", op="Transfer", named="s3", position=lto_pos,
        operands=(schedule.Operand(name="w3_dm"),), output="s3", tu=schedule.Tu.SUB,
    )  # fmt: skip
    c3 = schedule.Run(
        bind="c3", op="Contract", named="c3", position=lto_pos,
        operands=(schedule.Operand(name="da"), schedule.Operand(name="s3")),
        output="c3", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    out_loop = schedule.Each(
        axis="OutTile", tile=None, count="out_tiles", var="o", carry="()",
        bind="o_out", init="()", result="c3", body=(da, s3, c3),
    )  # fmt: skip
    row_loop = schedule.Each(
        axis="Row", tile=256, count="rows", var="t", carry="x",
        bind="r_out", init="x", result="o_out",
        body=(act, s1, c1, s2, c2, mid, out_loop),
    )  # fmt: skip
    outer_l = schedule.Each(
        axis="Layer", tile=None, count="layers", var="l", carry="x",
        bind="l_out", init="x", result="r_out", body=(w1_l, w2_l, w3_l, row_loop),
    )  # fmt: skip
    sched_in = schedule.ScheduleIr(
        family="unit::inner_vrf_carry", chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 512), ("OutTile", "out_tiles", 4)),
        tensors=(
            dm_t("x", 4096), dm_t("w1_dm", 4096), dm_t("w2_dm", 4096), dm_t("w3_dm", 4096),
            trf_t("act", 32768), vrf_t("act_scales", 1024),
            vrf_t("s1", 3072), dm_t("c1", 4096), vrf_t("s2", 3072), dm_t("c2", 4096),
            dm_t("mid", 4096), trf_t("da", 24576), vrf_t("da_scales", 768),
            vrf_t("s3", 3072), dm_t("c3", 4096),
        ),
        body=(outer_l,),
    )  # fmt: skip
    v_in = visa.VisaIr(
        "inner_vrf_carry", 1,
        work.Graph(
            (
                work.Hbm("w1_dm", 1 << 20, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Hbm("w2_dm", 1 << 20, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Hbm("w3_dm", 1 << 20, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Sram("act", 2 << 20, 8, False),
                work.Sram("s1", 2 << 20, 8, False),
                work.Dpe("c1", 10**8, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Sram("s2", 2 << 20, 8, False),
                work.Dpe("c2", 10**8, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("mid", 10**7, 1, work.ComputeUnit.MAIN),
                work.Sram("da", 1 << 20, 8, False),
                work.Sram("s3", 2 << 20, 8, False),
                work.Dpe("c3", 10**8, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )  # fmt: skip
    env_in = pg.Envelope(
        (
            pg.AxisRange("Layer", range(4, 5)),
            pg.AxisRange("Row", range(512, 513)),
            pg.AxisRange("OutTile", range(4, 5)),
        )
    )
    prog_in = pg.build(sched_in, v_in, env_in, m)
    idx_in = {op.named: i for i, op in enumerate(prog_in.parameters.operations)}
    assert prog_in.parameters.operations[idx_in["s1"]].inner_shift
    assert prog_in.parameters.operations[idx_in["s2"]].inner_shift
    da_ch = prog_in.parameters.choices[idx_in["da"]][0]
    assert da_ch.vrf_live_to_consumers and da_ch.costs[0].vrf == 768
    sol_in = search.solve_region(prog_in, BUDGET)
    assert isinstance(sol_in, search.RegionSolution)
    assert check_assignment(prog_in, sol_in.assignment) is None
    sh1 = sol_in.assignment.operations[idx_in["s1"]].shift
    sh2 = sol_in.assignment.operations[idx_in["s2"]].shift
    assert sh1 + sh2 <= 1

    s1_sh = next(c.id for c in prog_in.parameters.choices[idx_in["s1"]] if c.shift_max == 1)
    s2_sh = next(c.id for c in prog_in.parameters.choices[idx_in["s2"]] if c.shift_max == 1)
    bad_ops = tuple(
        OperationChoice(o.operation, s1_sh, 1)
        if o.operation == idx_in["s1"]
        else OperationChoice(o.operation, s2_sh, 1)
        if o.operation == idx_in["s2"]
        else o
        for o in sol_in.assignment.operations
    )
    bad_assign = replace(sol_in.assignment, operations=bad_ops)
    viol = check_assignment(prog_in, bad_assign)
    assert viol is not None and viol.site.startswith("cap_vrf")


def test_warmstart_cycle_safe_iterative_traversal() -> None:
    """Warmstart handles self-loops, mutual cycles, and deep deferred chains without recursion."""
    cyc_spec = opt.CspSpec(
        num_ops=3, num_shapes=1, choice_shift_max=((0,), (0,), (0,)), shape_floors=(1,),
        durations=tuple(opt.CspDuration(f"d{i}", i, 0, ((0, 1),)) for i in range(3)),
        precedences=(
            opt.CspPrecedence("self0", 0, 0, 0),
            opt.CspPrecedence("c01", 0, 1, 0),
            opt.CspPrecedence("c10", 1, 0, 0),
            opt.CspPrecedence("c12", 1, 2, 0),
        ),
        hint_choices=(0, 0, 0),
        deferred_ops=frozenset({0, 1}),
    )  # fmt: skip
    assert isinstance(opt.solve_csp(cyc_spec), opt.CspProvenInfeasible)

    self_spec = opt.CspSpec(
        num_ops=2, num_shapes=1, choice_shift_max=((0,), (0,)), shape_floors=(1,),
        durations=(opt.CspDuration("d0", 0, 0, ((0, 2),)), opt.CspDuration("d1", 1, 0, ((0, 2),))),
        precedences=(opt.CspPrecedence("self0", 0, 0, 0), opt.CspPrecedence("e01", 0, 1, 0)),
        hint_choices=(0, 0),
        deferred_ops=frozenset({0}),
    )  # fmt: skip
    assert isinstance(opt.solve_csp(self_spec), opt.CspProvenInfeasible)

    depth = 1200
    deep_spec = opt.CspSpec(
        num_ops=depth + 1, num_shapes=1,
        choice_shift_max=tuple((0,) for _ in range(depth + 1)),
        shape_floors=(depth,),
        durations=tuple(opt.CspDuration(f"d{i}", i, 0, ((0, 1),)) for i in range(depth + 1)),
        precedences=tuple(opt.CspPrecedence(f"e{i}", i, i + 1, 0) for i in range(depth)),
        hint_choices=tuple(0 for _ in range(depth + 1)),
        deferred_ops=frozenset(range(depth)),
        budget_seconds=1.0,
    )  # fmt: skip
    res = opt.solve_csp(deep_spec)
    assert isinstance(res, opt.CspOptimal | opt.CspFeasible | opt.CspUnknown)


def test_scaled_companion_scales_vrf_and_padded_norm_cap() -> None:
    """Companion `{out}_scales` tracks live VRF while keeping `all_outputs()` at length 1."""
    m = Machine()
    env = pg.Envelope((pg.AxisRange("Row", range(256, 257)),))
    one = ONE

    def trf_t(name: str, byte_count: int) -> TrfTensor:
        return TrfTensor(
            name=name, scalar=mapping.Scalar.U8, chip=one, cluster=one, slice=one,
            lane=one, element=mapping.Broadcast(size=byte_count),
        )  # fmt: skip

    def vrf_t(name: str, byte_count: int) -> VrfTensor:
        return VrfTensor(
            name=name, scalar=mapping.Scalar.U8, chip=one, cluster=one, slice=one,
            element=mapping.Broadcast(size=byte_count),
        )  # fmt: skip

    pos = (schedule.Index(var="r", shift=0),)
    norm = schedule.Run(
        bind="norm", op="Normalize", named="norm", position=pos,
        operands=(schedule.Operand(name="x"),), output="norm", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    act = schedule.Run(
        bind="act", op="Transfer", named="act", position=pos,
        operands=(schedule.Operand(name="norm"),), output="act", outputs=(),
        tu=schedule.Tu.SUB,
    )  # fmt: skip
    s1 = schedule.Run(
        bind="s1", op="Transfer", named="s1", position=pos, operands=(),
        output="s1", tu=schedule.Tu.SUB,
    )  # fmt: skip
    s2 = schedule.Run(
        bind="s2", op="Transfer", named="s2", position=pos, operands=(),
        output="s2", tu=schedule.Tu.SUB,
    )  # fmt: skip
    mm1 = schedule.Run(
        bind="y1", op="Contract", named="mm1", position=pos,
        operands=(schedule.Operand(name="act"), schedule.Operand(name="s1")),
        output="y1", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    mm2 = schedule.Run(
        bind="y2", op="Contract", named="mm2", position=pos,
        operands=(schedule.Operand(name="act"), schedule.Operand(name="s2")),
        output="y2", tu=schedule.Tu.MAIN,
    )  # fmt: skip
    loop = schedule.Each(
        axis="Row", tile=256, count="rows", var="r", carry="x",
        bind="loop_out", init="x", result="y2", body=(norm, act, s1, s2, mm1, mm2),
    )  # fmt: skip
    assert len(act.all_outputs()) == 1
    sched = schedule.ScheduleIr(
        family="unit::scaled_companion_vrf", chips=1, counts=(("Row", "rows", 256),),
        tensors=(
            dm_t("x", 4096), dm_t("norm", 4096), trf_t("act", 32768),
            vrf_t("act_scales", 1024), vrf_t("s1", 3072), vrf_t("s2", 3072),
            dm_t("y1", 4096), dm_t("y2", 4096),
        ),
        body=(loop,),
    )  # fmt: skip
    v_ir = visa.VisaIr(
        "scaled_companion_vrf", 1,
        work.Graph(
            (
                work.Ve("norm", 10**6, 1, work.ComputeUnit.MAIN),
                work.Sram("act", 32768, 8, False, slice_bytes=32768, unit=work.ComputeUnit.SUB),
                work.Sram("s1", 3072, 8, False, slice_bytes=3072, unit=work.ComputeUnit.SUB),
                work.Sram("s2", 3072, 8, False, slice_bytes=3072, unit=work.ComputeUnit.SUB),
                work.Dpe("mm1", 10**8, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("mm2", 10**8, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
            (work.Allocation("norm", work.MemorySpace.VRF, 4096, 4096),),
        ),
    )  # fmt: skip
    prog = pg.build(sched, v_ir, env, m)
    idx = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    act_ch = prog.parameters.choices[idx["act"]][0]
    norm_ch = prog.parameters.choices[idx["norm"]][0]
    assert act_ch.trf_live_to_consumers and act_ch.vrf_live_to_consumers
    assert act_ch.costs[0].trf == 32768 and act_ch.costs[0].vrf == 1024
    assert norm_ch.costs[0].vrf == 4096
    sol = search.solve_region(prog, BUDGET)
    assert isinstance(sol, search.RegionSolution)
    assert check_assignment(prog, sol.assignment) is None
    st, en = sol.assignment.shapes[0].starts, sol.assignment.shapes[0].ends
    assert not (st[idx["s1"]] < en[idx["norm"]] and st[idx["s2"]] < en[idx["norm"]])


def test_per_slice_dm_capacity_serializes_nonuniform_tensors_below_chip_cap() -> None:
    """`cap_sl_s*` serializes ops exceeding `512 KiB/slice` even when chip DM `< 224 MiB`."""
    m, env = Machine(), pg.Envelope(())
    comp = Compiler(sram_reserve=0.125)
    assert comp.slice_dm_limit(m) == 448 * 1024

    def partial_dm(name: str, slice_bytes: int, slices: int = 16) -> DmTensor:
        return DmTensor(
            name=name,
            scalar=mapping.Scalar.U8,
            chip=ONE,
            cluster=ONE,
            slice=mapping.Broadcast(size=slices),
            element=mapping.Broadcast(size=slice_bytes),
        )

    ld_a = mk_run("a", "ld_a", dma=schedule.Dma.TENSOR)
    use_a = mk_run("ya", "use_a", ("a",), tu=schedule.Tu.MAIN)
    ld_b = mk_run("b", "ld_b", dma=schedule.Dma.TENSOR)
    use_b = mk_run("yb", "use_b", ("b",), tu=schedule.Tu.SUB)
    sched = schedule.ScheduleIr(
        family="unit::per_slice_dm_serialize",
        chips=1,
        counts=(),
        tensors=(
            partial_dm("a", 300 * 1024),
            partial_dm("b", 300 * 1024),
            hbm_t("ya", 4096),
            hbm_t("yb", 4096),
        ),
        body=(ld_a, use_a, ld_b, use_b),
    )
    v_ir = visa.VisaIr(
        "per_slice_dm_serialize",
        1,
        work.Graph(
            (
                work.Hbm("ld_a", 300 * 1024 * 16, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("use_a", 2 * 10**9, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("ld_b", 300 * 1024 * 16, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("use_b", 2 * 10**9, mapping.Scalar.F8E4M3, work.ComputeUnit.SUB),
            ),
            (),
        ),
    )
    prog = pg.build(sched, v_ir, env, pg.Target(m, comp))
    assert any(
        isinstance(lw, pg.law.Capacity) and lw.resource == pg.ResourceId.SLICE_DM
        for lw in prog.laws
    )
    out = search.solve(sched, v_ir, env, pg.Target(m, comp), BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, v_ir, env, pg.Target(m, comp)), Ok)
    idx = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    sh = out.certificate.regimes[0].assignment.shapes[0]
    a_span = (sh.starts[idx["ld_a"]].to_ticks(), sh.ends[idx["use_a"]].to_ticks())
    b_span = (sh.starts[idx["ld_b"]].to_ticks(), sh.ends[idx["use_b"]].to_ticks())
    assert a_span[1] <= b_span[0] or b_span[1] <= a_span[0]

    oom_op = mk_run("w", "oom_op", tu=schedule.Tu.MAIN)
    sched_oom = schedule.ScheduleIr(
        family="unit::per_slice_scratch_oom",
        chips=1,
        counts=(),
        tensors=(partial_dm("w", 165 * 1024, slices=272),),
        body=(oom_op,),
    )
    v_oom = visa.VisaIr(
        "per_slice_scratch_oom",
        1,
        work.Graph((work.Dpe("oom_op", 10**9, mapping.Scalar.F8E4M3, work.ComputeUnit.MAIN),), ()),
        dm_lives=(
            visa.liveness.DmLive(
                "oom_op",
                165 * 1024 * 272,
                165 * 1024 * 272,
                0,
                2,
                ("ext",),
                (),
                (),
                None,
                1,
                165 * 1024,
            ),
            visa.liveness.DmLive(
                "oom_op",
                320 * 1024 * 512,
                320 * 1024 * 512,
                1,
                2,
                ("oom_op",),
                (),
                (),
                None,
                2,
                320 * 1024,
            ),
        ),
    )
    assert isinstance(
        search.solve_region(pg.build(sched_oom, v_oom, env, pg.Target(m, comp)), BUDGET),
        search.ProvenInfeasible,
    )
