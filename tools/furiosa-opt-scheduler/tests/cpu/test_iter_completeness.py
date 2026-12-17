"""TDD completeness tests for Axis-1 (`Fuse`, `SubTile`) and Axis-4 (v1 SSA `Hoist`)."""

from __future__ import annotations

from furiosa_opt_scheduler.ir import ScheduleIr, VisaIr, work
from furiosa_opt_scheduler.ir.mapping import Broadcast, Pair, Scalar, Symbol
from furiosa_opt_scheduler.ir.schedule import (
    Access,
    Dma,
    Each,
    Index,
    IteratorKind,
    Operand,
    OpRole,
    Run,
    Tu,
)
from furiosa_opt_scheduler.ir.schedule import layout as ly
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.machine import Duration, Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import (
    AxisRange,
    Bounded,
    Envelope,
    Optimal,
    Target,
    solve,
)
from furiosa_opt_scheduler.search import certify as verify
from furiosa_opt_scheduler.search.certify import check_scope
from furiosa_opt_scheduler.search.program import build, loops
from furiosa_opt_scheduler.search.program.spacetime import fuse as fuse_mod
from furiosa_opt_scheduler.search.program.spacetime import split as split_mod
from furiosa_opt_scheduler.search.space import topology

ONE = Broadcast(size=1)
READ = work.HbmDirection.READ
WRITE = work.HbmDirection.WRITE


def make_hbm(name: str, elems: int, axis: str = "Row", size: int = 64) -> ly.HbmTensor:
    rem = max(1, elems // max(1, size))
    elem = Pair(left=Symbol(symbol=axis, size=size), right=Symbol(symbol="Col", size=rem))
    return ly.HbmTensor(name=name, scalar=Scalar.BF16, chip=ONE, element=elem)


def make_dm(name: str, elems: int, axis: str | None = "Row", size: int = 64) -> ly.DmTensor:
    if axis is None:
        elem = Symbol(symbol="Wt", size=elems)
    else:
        rem = max(1, elems // max(1, size))
        elem = Pair(left=Symbol(symbol=axis, size=size), right=Symbol(symbol="Col", size=rem))
    return ly.DmTensor(
        name=name, scalar=Scalar.BF16, chip=ONE, cluster=ONE, slice=ONE, element=elem
    )


def make_vrf(name: str, rows: int, cols: int, axis: str = "RowTile") -> ly.VrfTensor:
    elem = Pair(left=Symbol(symbol=axis, size=rows), right=Symbol(symbol="Col", size=cols))
    return ly.VrfTensor(
        name=name, scalar=Scalar.BF16, chip=ONE, cluster=ONE, slice=ONE, element=elem
    )


def make_trf(name: str, rows: int, cols: int, axis: str = "RowTile") -> ly.TrfTensor:
    elem = Pair(left=Symbol(symbol=axis, size=rows), right=Symbol(symbol="Col", size=cols))
    return ly.TrfTensor(
        name=name, scalar=Scalar.BF16, chip=ONE, cluster=ONE, slice=ONE, lane=ONE, element=elem
    )


def build_two_stage_pipeline(
    *, live_mid: bool = False, mid_load_shift: int = 0, direct_mid_consumer: bool = False,
    reduction_axis: bool = False, var_b: str = "t", indirect_mid: bool = False,
) -> tuple[ScheduleIr, VisaIr]:  # fmt: skip
    """Builds a generic two-loop tiled pipeline (`stage_a` -> HBM `t_mid` -> `stage_b`)."""
    kind = IteratorKind.REDUCTION if reduction_axis else IteratorKind.PARALLEL
    r_ld_x = Run(
        bind="x_dm", op="TileLoad", named="ld_x", position=(Index(var="t"),),
        operands=(Operand(name="x_hbm"),), output="x_dm", role=OpRole.LOAD,
        axes=(("Row", kind),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_mm1 = Run(
        bind="y1_dm", op="Contract<Tile64>", named="mm1", position=(Index(var="t"),),
        operands=(Operand(name="x_dm"), Operand(name="w1_hbm")), output="y1_dm",
        axes=(("Row", kind),), tu=Tu.MAIN,
    )  # fmt: skip
    r_st1 = Run(
        bind="st1", op="TileStore", named="st1", position=(Index(var="t"),),
        operands=(Operand(name="y1_dm"), Operand(name="h_buf")), output="st1",
        role=OpRole.STORE, axes=(("Row", kind),), dma=Dma.TENSOR,
    )  # fmt: skip
    loop_a = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="h_buf", init="h_init", bind="t_mid", result="st1",
        body=(r_ld_x, r_mm1, r_st1),
    )  # fmt: skip
    mid_acc = Access.INDIRECT if indirect_mid else Access.AFFINE
    r_ld_mid = Run(
        bind="y1_ld", op="TileLoad", named="ld_mid",
        position=(Index(var=var_b, shift=mid_load_shift),),
        operands=(Operand(name="t_mid", access=mid_acc),), output="y1_ld",
        role=OpRole.LOAD, axes=(("Row", kind),), dma=Dma.TENSOR,
    )  # fmt: skip
    mm2_in = Operand(name="t_mid" if direct_mid_consumer else "y1_ld", access=mid_acc)
    r_mm2 = Run(
        bind="y2_dm", op="Contract<Tile64>", named="mm2", position=(Index(var=var_b),),
        operands=(mm2_in, Operand(name="w2_hbm")), output="y2_dm",
        axes=(("Row", kind),), tu=Tu.MAIN,
    )  # fmt: skip
    r_st2 = Run(
        bind="st2", op="TileStore", named="st2", position=(Index(var=var_b),),
        operands=(Operand(name="y2_dm"), Operand(name="z_buf")), output="st2",
        role=OpRole.STORE, axes=(("Row", kind),), dma=Dma.TENSOR,
    )  # fmt: skip
    body_b: tuple[Run, ...] = (r_mm2, r_st2) if direct_mid_consumer else (r_ld_mid, r_mm2, r_st2)
    loop_b = Each(
        axis="Row", tile=64, count="rows", var=var_b,
        carry="z_buf", init="z_init", bind="z_out", result="st2",
        body=body_b,
    )  # fmt: skip
    steps: list[Each | Run] = [loop_a, loop_b]
    if live_mid:
        steps.append(
            Run(
                bind="post_out",
                op="PostOp",
                named="post_op",
                position=(),
                operands=(Operand(name="t_mid"), Operand(name="z_out")),
                output="post_out",
                tu=Tu.MAIN,
            )  # fmt: skip
        )
    tensors = (
        make_hbm("x_hbm", 4096), make_hbm("w1_hbm", 4096), make_hbm("w2_hbm", 4096),
        make_hbm("h_init", 4096), make_hbm("h_buf", 4096), make_hbm("st1", 4096),
        make_hbm("t_mid", 4096), make_hbm("z_init", 4096), make_hbm("z_buf", 4096),
        make_hbm("st2", 4096), make_hbm("z_out", 4096),
        make_dm("x_dm", 4096), make_dm("y1_dm", 4096), make_dm("y1_ld", 4096),
        make_dm("y2_dm", 4096), make_dm("post_out", 4096),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::two_stage", chips=1, counts=(("Row", "rows", 256),),
        tensors=tensors, body=tuple(steps),
    )  # fmt: skip
    mb = 1024 * 1024
    items: list[work.Item] = [
        work.Hbm("ld_x", 4 * mb, 256, READ, work.Engine.TDMA),
        work.Dpe("mm1", 2 * 10**9, Scalar.BF16, work.ComputeUnit.MAIN),
        work.Hbm("st1", 64 * mb, 256, WRITE, work.Engine.TDMA),
        work.Hbm("ld_mid", 64 * mb, 256, READ, work.Engine.TDMA),
        work.Dpe("mm2", 2 * 10**9, Scalar.BF16, work.ComputeUnit.MAIN),
        work.Hbm("st2", 4 * mb, 256, WRITE, work.Engine.TDMA),
    ]
    if live_mid:
        items.append(work.Ve("post_op", 10**6, 1, work.ComputeUnit.MAIN))
    allocs = (work.Allocation("mm1", work.MemorySpace.VRF, 5120, 5120, ("Row",)),)
    return sched, VisaIr("two_stage", 1, work.Graph(tuple(items), (), allocs))


def test_v1_ssa_external_weight_load_hoist_and_certify() -> None:
    """v1 SSA external weight load gets `HoistKind.INVARIANT`, `hoisted=(F,T)`, and certifies."""
    r_w = Run(
        bind="w_dm", op="Load", named="ld_w", position=(),
        operands=(Operand(name="w_hbm"),), output="w_dm", role=OpRole.LOAD,
        axes=(), dma=Dma.TENSOR,
    )  # fmt: skip
    r_x = Run(
        bind="x_dm", op="TileLoad", named="ld_x", position=(Index(var="t"),),
        operands=(Operand(name="x_hbm"),), output="x_dm", role=OpRole.LOAD,
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_mm = Run(
        bind="y_dm", op="FixedMm", named="mm", position=(Index(var="t"),),
        operands=(Operand(name="x_dm"), Operand(name="w_dm")), output="y_dm",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r_st = Run(
        bind="out_st", op="TileStore", named="st_y", position=(Index(var="t"),),
        operands=(Operand(name="y_dm"), Operand(name="out_buf")), output="out_st",
        role=OpRole.STORE, axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    loop = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="out_buf", init="out_init", bind="out_done", result="out_st",
        body=(r_w, r_x, r_mm, r_st),
    )  # fmt: skip
    tensors = (
        make_hbm("w_hbm", 4096), make_hbm("x_hbm", 4096),
        make_hbm("out_init", 4096), make_hbm("out_buf", 4096),
        make_hbm("out_st", 4096), make_hbm("out_done", 4096),
        make_dm("w_dm", 4096, axis=None), make_dm("x_dm", 4096, axis="RowTile", size=64),
        make_dm("y_dm", 4096, axis="RowTile", size=64),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::v1_hoist", chips=1, counts=(("Row", "rows", 256),),
        tensors=tensors, body=(loop,),
    )  # fmt: skip
    mb = 1024 * 1024
    visa = VisaIr(
        "v1_hoist", 1,
        work.Graph(
            (
                work.Hbm("ld_w", 64 * mb, 256, READ, work.Engine.TDMA),
                work.Hbm("ld_x", 2 * mb, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 2 * 10**10, Scalar.BF16, work.ComputeUnit.MAIN),
                work.Hbm("st_y", 2 * mb, 256, WRITE, work.Engine.TDMA),
            ),
            (),
            (work.Allocation("mm", work.MemorySpace.VRF, 5120, 5120, ("Row",)),),
        ),
    )  # fmt: skip
    layouts = {t.name: t for t in sched.tensors}
    sites, _, _ = loops.collect_sites(sched.body, sched.counts, layouts)
    by_bind = {s.run.bind: s for s in sites}
    assert by_bind["w_dm"].hoist_kind == loops.HoistKind.INVARIANT
    assert by_bind["x_dm"].hoist_kind == loops.HoistKind.NONE
    assert by_bind["y_dm"].hoist_kind == loops.HoistKind.NONE
    assert by_bind["out_st"].hoist_kind == loops.HoistKind.NONE

    env = Envelope((AxisRange("Row", range(256, 257)),))
    machine = Machine()
    prog = build(sched, visa, env, machine)
    w_op = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "ld_w")
    assert {ch.hoisted for ch in prog.parameters.choices[w_op]} == {False, True}

    hoisted_ir = rw.apply(sched, rw.Hoist("w_dm", "Row"), machine)
    assert isinstance(hoisted_ir, Ok)
    assert not check_scope(hoisted_ir.value, sched).items

    outcome = solve(sched, visa, env, machine, Duration.parse("3s"))
    assert isinstance(outcome, Optimal | Bounded)
    assert any(
        isinstance(r, rw.Hoist) and r.bind == "w_dm"
        for r in outcome.certificate.regimes[0].derivation
    )
    assert isinstance(outcome.schedule.body[0], Run) and outcome.schedule.body[0].bind == "w_dm"
    assert isinstance(verify(outcome, sched, visa, env, machine), Ok)


def test_v1_ssa_hoist_rejects_local_and_indexed_runs() -> None:
    """v1 SSA `classify_hoist` rejects runs consuming loop-local values or indexing `inner.var`."""
    r_local = Run(
        bind="tmp", op="Prep", named="prep", position=(Index(var="t"),),
        operands=(Operand(name="x_hbm"),), output="tmp", axes=(), tu=Tu.MAIN,
    )  # fmt: skip
    r_dep = Run(
        bind="use_tmp", op="Use", named="use_tmp", position=(),
        operands=(Operand(name="tmp"),), output="use_tmp", axes=(), tu=Tu.MAIN,
    )  # fmt: skip
    r_carry = Run(
        bind="use_c", op="UseCarry", named="use_c", position=(),
        operands=(Operand(name="c_in"),), output="use_c", axes=(), tu=Tu.MAIN,
    )  # fmt: skip
    loop = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="c_in", init="c0", bind="c_out", result="use_c",
        body=(r_local, r_dep, r_carry),
    )  # fmt: skip
    sites, _, _ = loops.collect_sites((loop,), (("Row", "rows", 256),))
    assert all(s.hoist_kind == loops.HoistKind.NONE for s in sites)


def test_fuse_bypasses_dead_intermediate_hbm_store_and_load() -> None:
    """`Fuse` merges adjacent `Each(Row)` loops, eliminating dead HBM `TileStore` + `TileLoad`."""
    sched, _ = build_two_stage_pipeline(live_mid=False, var_b="u")
    res = rw.apply(sched, rw.Fuse("Row", 0))
    assert isinstance(res, Ok)
    fused = res.value
    assert len(fused.body) == 1 and isinstance(loop := fused.body[0], Each)
    binds = [s.bind for s in loop.body if isinstance(s, Run)]
    assert binds == ["x_dm", "y1_dm", "y2_dm", "st2"]
    mm2 = next(s for s in loop.body if isinstance(s, Run) and s.bind == "y2_dm")
    assert mm2.operands[0].name == "y1_dm"
    assert all(
        not (isinstance(p, Index) and p.var == "u")
        for s in loop.body if isinstance(s, Run) for p in s.position
    )  # fmt: skip
    assert loop.carry == "z_buf" and loop.bind == "z_out" and loop.result == "st2"
    assert not check_scope(fused, sched).items


def test_fuse_keeps_store_and_packs_tuple_carry_when_intermediate_live_out() -> None:
    """When intermediate HBM output is read after Loop B, `Fuse` keeps store and drops load."""
    sched, _ = build_two_stage_pipeline(live_mid=True)
    res = rw.apply(sched, rw.Fuse("Row", 0))
    assert isinstance(res, Ok)
    fused = res.value
    assert len(fused.body) == 2 and isinstance(loop := fused.body[0], Each)
    binds = [s.bind for s in loop.body if isinstance(s, Run)]
    assert binds == ["x_dm", "y1_dm", "st1", "y2_dm", "st2"]
    mm2 = next(s for s in loop.body if isinstance(s, Run) and s.bind == "y2_dm")
    assert mm2.operands[0].name == "y1_dm"
    assert loop.carry == "(h_buf, z_buf)"
    assert loop.bind == "(t_mid, z_out)"
    assert loop.result == "(st1, st2)"
    assert not check_scope(fused, sched).items


def test_fuse_rejects_illegal_cross_tile_dependencies() -> None:
    """`Fuse` rejects reduction axes, shifted reads, direct cross-tile reads, and indirect reads."""
    machine = Machine()
    bad_cases = (
        build_two_stage_pipeline(reduction_axis=True)[0],
        build_two_stage_pipeline(mid_load_shift=1)[0],
        build_two_stage_pipeline(direct_mid_consumer=True)[0],
        build_two_stage_pipeline(indirect_mid=True)[0],
    )
    for sched in bad_cases:
        assert isinstance(rw.apply(sched, rw.Fuse("Row", 0)), Err)
        assert fuse_mod.fuse_plans(sched, {t.name: t for t in sched.tensors}, machine) == ()


def test_solve_and_certify_selects_fused_topology() -> None:
    """Disjunctive search enumerates `Fuse`, selects fused over unfused, and certifies `Ok`."""
    sched, visa = build_two_stage_pipeline(live_mid=False)
    env = Envelope((AxisRange("Row", range(256, 257)),))
    machine = Machine()
    expanded = topology.expand(topology.Topology(sched), visa, env, Target(machine))
    assert any(c.fusions == (rw.Fuse("Row", 0),) for c in expanded.items)

    outcome = solve(sched, visa, env, machine, Duration.parse("3s"))
    assert isinstance(outcome, Optimal | Bounded)
    reg = outcome.certificate.regimes[0]
    assert reg.fusions == (rw.Fuse("Row", 0),)
    emitted_binds = {
        s.bind for s in (
            outcome.schedule.body[0].body
            if len(outcome.schedule.body) == 1 and isinstance(outcome.schedule.body[0], Each)
            else outcome.schedule.body
        ) if isinstance(s, Run)
    }  # fmt: skip
    assert "st1" not in emitted_binds and "y1_ld" not in emitted_binds
    assert isinstance(verify(outcome, sched, visa, env, machine), Ok)


def test_subtile_rewrite_widens_outer_and_rescales_inner() -> None:
    """`SubTile` widens outer tile with invariant prefix lifting and rescales down cleanly."""
    r_w = Run(
        bind="w_dm", op="Load", named="ld_w", position=(),
        operands=(Operand(name="w_hbm"),), output="w_dm", role=OpRole.LOAD,
        axes=(), dma=Dma.TENSOR,
    )  # fmt: skip
    r_op = Run(
        bind="y_vrf", op="VecOp::<Tile64>", named="vec", position=(Index(var="t"),),
        operands=(Operand(name="w_dm"),), output="y_vrf",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    loop = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="()", init=None, bind=None, result=None, body=(r_w, r_op),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::subtile_rw", chips=1, counts=(("Row", "rows", 256),),
        tensors=(
            make_hbm("w_hbm", 4096), make_dm("w_dm", 4096, axis=None), make_vrf("y_vrf", 64, 40),
        ),
        body=(loop,),
    )  # fmt: skip
    widened = rw.apply(sched, rw.SubTile("Row", 64, outer=128), Machine())
    assert isinstance(widened, Ok)
    outer = widened.value.body[0]
    assert isinstance(outer, Each) and outer.tile == 128
    assert isinstance(outer.body[0], Run) and outer.body[0].bind == "w_dm"
    assert isinstance(inner := outer.body[1], Each) and inner.axis == "RowSub" and inner.tile == 64
    assert any(c.axis == "RowSub" and c.bound == 128 for c in widened.value.counts)
    assert not check_scope(widened.value, sched, include_counts=False).items

    shrunk = rw.apply(sched, rw.SubTile("Row", 32), Machine())
    assert isinstance(shrunk, Ok)
    y_t = next(t for t in shrunk.value.tensors if t.name == "y_vrf")
    assert y_t.slice_size() == 32 * 40 * 2


def test_subtile_plans_enumerates_for_vrf_trf_and_certifies_oversized_base() -> None:
    """`subtile_plans` handles VRF/TRF limits and makes an oversized `tile=128` loop feasible."""
    machine = Machine()
    env = Envelope((AxisRange("Row", range(256, 257)),))
    r_w = Run(
        bind="w_dm", op="Load", named="ld_w", position=(),
        operands=(Operand(name="w_hbm"),), output="w_dm", role=OpRole.LOAD,
        axes=(), dma=Dma.TENSOR,
    )  # fmt: skip
    r_v = Run(
        bind="y_vrf", op="VecOp::<Tile64>", named="vec", position=(Index(var="t"),),
        operands=(Operand(name="w_dm"),), output="y_vrf",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    sched_vrf = ScheduleIr(
        family="unit::subtile_vrf", chips=1, counts=(("Row", "rows", 256),),
        tensors=(
            make_hbm("w_hbm", 4096), make_dm("w_dm", 4096, axis=None), make_vrf("y_vrf", 64, 40),
        ),
        body=(Each(axis="Row", tile=64, count="rows", var="t", carry="()", body=(r_w, r_v)),),
    )  # fmt: skip
    visa_vrf = VisaIr(
        "subtile_vrf", 1,
        work.Graph(
            (
                work.Hbm("ld_w", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Ve("vec", 10**7, 1, work.ComputeUnit.MAIN),
            ),
            (),
            (work.Allocation("vec", work.MemorySpace.VRF, 5120, 5120, ("Row",)),),
        ),
    )  # fmt: skip
    plans_vrf = split_mod.subtile_plans(sched_vrf, visa_vrf, env, Target(machine))
    assert any(st == (rw.SubTile("Row", 64, outer=128),) for _, st in plans_vrf)

    r_trf_ld = Run(
        bind="a_trf", op="LoadTrf::<Tile64>", named="ld_a", position=(Index(var="t"),),
        operands=(Operand(name="a_hbm"),), output="a_trf", role=OpRole.LOAD,
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_mm = Run(
        bind="out_dm", op="Contract<Tile64>", named="mm", position=(Index(var="t"),),
        operands=(Operand(name="a_trf"),), output="out_dm",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    sched_trf = ScheduleIr(
        family="unit::subtile_trf", chips=1, counts=(("Row", "rows", 256),),
        tensors=(
            make_hbm("a_hbm", 4096), make_trf("a_trf", 64, 192),
            make_dm("out_dm", 4096, axis="RowTile", size=64),
        ),
        body=(Each(axis="Row", tile=64, count="rows", var="t", carry="()", body=(r_trf_ld, r_mm)),),
    )  # fmt: skip
    visa_trf = VisaIr(
        "subtile_trf", 1,
        work.Graph(
            (
                work.Hbm("ld_a", 4 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 2 * 10**10, Scalar.BF16, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )  # fmt: skip
    plans_trf = split_mod.subtile_plans(sched_trf, visa_trf, env, Target(machine))
    assert any(st == (rw.SubTile("Row", 64, outer=128),) for _, st in plans_trf)

    r_big = Run(
        bind="y_vrf", op="VecOp::<Tile128>", named="vec", position=(Index(var="t"),),
        operands=(), output="y_vrf", axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    sched_big = ScheduleIr(
        family="unit::subtile_big", chips=1, counts=(("Row", "rows", 256),),
        tensors=(make_vrf("y_vrf", 128, 40),),
        body=(Each(axis="Row", tile=128, count="rows", var="t", carry="()", body=(r_big,)),),
    )  # fmt: skip
    visa_big = VisaIr(
        "subtile_big", 1,
        work.Graph(
            (work.Ve("vec", 10**7, 1, work.ComputeUnit.MAIN),),
            (),
            (work.Allocation("vec", work.MemorySpace.VRF, 10240, 10240, ("Row",)),),
        ),
    )  # fmt: skip
    out_big = solve(sched_big, visa_big, env, machine, Duration.parse("3s"))
    assert isinstance(out_big, Optimal | Bounded)
    assert out_big.certificate.regimes[0].subtiles == (rw.SubTile("Row", 64),)
    assert isinstance(verify(out_big, sched_big, visa_big, env, machine), Ok)


def test_fuse_independent_loops_and_fission_inverse_bridge() -> None:
    """`Fuse` merges independent loops with distinct carries and inverts fission in-place carry."""
    r_a = Run(
        bind="st_a", op="TileStore", named="sta", position=(Index(var="t0"),),
        operands=(Operand(name="x_a"), Operand(name="ca")), output="st_a",
        role=OpRole.STORE, axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_b = Run(
        bind="st_b", op="TileStore", named="stb", position=(Index(var="t1"),),
        operands=(Operand(name="x_b"), Operand(name="cb")), output="st_b",
        role=OpRole.STORE, axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    indep = ScheduleIr(
        family="unit::fuse_indep", chips=1, counts=(("Row", "rows", 128),),
        tensors=(
            make_dm("x_a", 4096), make_dm("x_b", 4096), make_hbm("ia", 4096), make_hbm("ca", 4096),
            make_hbm("st_a", 4096), make_hbm("oa", 4096), make_hbm("ib", 4096),
            make_hbm("cb", 4096), make_hbm("st_b", 4096), make_hbm("ob", 4096),
        ),
        body=(
            Each(
                axis="Row", tile=64, count="rows", var="t0", carry="ca", init="ia",
                bind="oa", result="st_a", body=(r_a,),
            ),
            Each(
                axis="Row", tile=64, count="rows", var="t1", carry="cb", init="ib",
                bind="ob", result="st_b", body=(r_b,),
            ),
        ),
    )  # fmt: skip
    res_indep = rw.apply(indep, rw.Fuse("Row", 0))
    assert isinstance(res_indep, Ok)
    fused_i = res_indep.value
    assert len(fused_i.body) == 1 and isinstance(lp := fused_i.body[0], Each)
    assert lp.carry == "(ca, cb)" and lp.init == "(ia, ib)" and lp.bind == "(oa, ob)"
    assert not check_scope(fused_i, indep).items

    r1_mm = Run(
        bind="mid_dm", op="Contract<Tile64>", named="mm1", position=(Index(var="t"),),
        operands=(Operand(name="x_in"),), output="mid_dm",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r1_st = Run(
        bind="p1_st", op="TileStore", named="st1", position=(Index(var="t"),),
        operands=(Operand(name="mid_dm"), Operand(name="buf")), output="p1_st",
        role=OpRole.STORE, axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r2_ld = Run(
        bind="mid_ld", op="TileLoad", named="ld1", position=(Index(var="t"),),
        operands=(Operand(name="p1_out"),), output="mid_ld",
        role=OpRole.LOAD, axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r2_mm = Run(
        bind="out_dm", op="Contract<Tile64>", named="mm2", position=(Index(var="t"),),
        operands=(Operand(name="mid_ld"),), output="out_dm",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r2_st = Run(
        bind="p2_st", op="TileStore", named="st2", position=(Index(var="t"),),
        operands=(Operand(name="out_dm"), Operand(name="p1_out")), output="p2_st",
        role=OpRole.STORE, axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    inplace = ScheduleIr(
        family="unit::fuse_inplace", chips=1, counts=(("Row", "rows", 128),),
        tensors=(
            make_dm("x_in", 4096), make_dm("mid_dm", 4096), make_dm("mid_ld", 4096),
            make_dm("out_dm", 4096), make_hbm("buf", 4096), make_hbm("p1_st", 4096),
            make_hbm("p1_out", 4096), make_hbm("p2_st", 4096), make_hbm("p2_out", 4096),
        ),
        body=(
            Each(
                axis="Row", tile=64, count="rows", var="t", carry="buf", init="buf",
                bind="p1_out", result="p1_st", body=(r1_mm, r1_st),
            ),
            Each(
                axis="Row", tile=64, count="rows", var="t", carry="p1_out", init="p1_out",
                bind="p2_out", result="p2_st", body=(r2_ld, r2_mm, r2_st),
            ),
        ),
    )  # fmt: skip
    res_inp = rw.apply(inplace, rw.Fuse("Row", 0))
    assert isinstance(res_inp, Ok)
    fused_p = res_inp.value
    assert len(fused_p.body) == 1 and isinstance(lp2 := fused_p.body[0], Each)
    assert [s.bind for s in lp2.body if isinstance(s, Run)] == ["mid_dm", "out_dm", "p2_st"]
    assert lp2.carry == "buf" and lp2.bind == "p2_out" and lp2.result == "p2_st"
    assert not check_scope(fused_p, inplace).items


def test_subtile_reduce_rows_and_multishape_fused_envelope() -> None:
    """`subtile_plans` triggers on `te.reduce_rows` and multi-point fused envelopes certify `Ok`."""
    machine = Machine()
    env = Envelope((AxisRange("Row", range(256, 257)),))
    r_red = Run(
        bind="y_dm", op="RedOp::<Tile64>", named="red", position=(Index(var="t"),),
        operands=(), output="y_dm", axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    sched_red = ScheduleIr(
        family="unit::subtile_red", chips=1, counts=(("Row", "rows", 256),),
        tensors=(make_dm("y_dm", 4096, axis="RowTile", size=64),),
        body=(Each(axis="Row", tile=64, count="rows", var="t", carry="()", body=(r_red,)),),
    )  # fmt: skip
    visa_red = VisaIr(
        "subtile_red", 1,
        work.Graph(
            (work.Ve("red", 10**7, 1, work.ComputeUnit.MAIN, reduce_stages=1),),
            (),
            (work.Allocation("red", work.MemorySpace.VRF, 1024, 1024, ("Row",)),),
        ),
    )  # fmt: skip
    plans_red = split_mod.subtile_plans(sched_red, visa_red, env, Target(machine))
    assert any(st == (rw.SubTile("Row", 64, outer=128),) for _, st in plans_red)

    sched_f, visa_f = build_two_stage_pipeline(live_mid=False)
    range_env = Envelope((AxisRange("Row", range(64, 257)),))
    out_r = solve(sched_f, visa_f, range_env, machine, Duration.parse("3s"))
    assert isinstance(out_r, Optimal | Bounded)
    assert any(reg.fusions == (rw.Fuse("Row", 0),) for reg in out_r.certificate.regimes)
    assert isinstance(verify(out_r, sched_f, visa_f, range_env, machine), Ok)
