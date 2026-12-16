"""Proof Axiom 3, 4, and 5 gates: floor ladder, PPN rounding, and bijection/realization."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from ortools.sat.python import cp_model
from pydantic import ValidationError

from furiosa_opt_scheduler import cost, search
from furiosa_opt_scheduler import optimization as opt
from furiosa_opt_scheduler.cost.events import branch_levels, tile_ratios
from furiosa_opt_scheduler.cost.floor import ScaleFold
from furiosa_opt_scheduler.cost.scale import TileScale, item_tile_factor, scale_item
from furiosa_opt_scheduler.ir import mapping, visa
from furiosa_opt_scheduler.ir import schedule as sc
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.schedule import layout as ly
from furiosa_opt_scheduler.ir.schedule import lower as lw
from furiosa_opt_scheduler.ir.schedule import method as sm
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.visa.arms import write_burst
from furiosa_opt_scheduler.ir.visa.liveness import DmLive, DmScale
from furiosa_opt_scheduler.ir.visa.meta import (
    CallerSpan,
    RawOperatorMeta,
    RawStatementMeta,
    extract_origin,
)
from furiosa_opt_scheduler.ir.visa.schema import RawVisaShape
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine, MemoryContention
from furiosa_opt_scheduler.optimization.csp.modulo import configure_solver
from furiosa_opt_scheduler.optimization.csp.objective import compact_asap
from furiosa_opt_scheduler.optimization.csp.probe import seed_outer_shifts
from furiosa_opt_scheduler.optimization.csp.rules import add_rules, build_vars
from furiosa_opt_scheduler.optimization.csp.warmstart import add_warmstart_hint
from furiosa_opt_scheduler.result import Derivation, Err, Ok, Result, fold
from furiosa_opt_scheduler.search import program as pg
from furiosa_opt_scheduler.search.certify import check_assignment, check_realization, check_scope
from furiosa_opt_scheduler.search.program import pricing as pr
from furiosa_opt_scheduler.search.program import spacetime
from furiosa_opt_scheduler.search.solver import derivation as dv
from furiosa_opt_scheduler.search.solver import partition as part
from furiosa_opt_scheduler.search.solver.adapt import ModelInvalid
from furiosa_opt_scheduler.search.solver.partition import sweep as part_sweep
from furiosa_opt_scheduler.search.space import layout_space, switch
from furiosa_opt_scheduler.search.space.transfer import Transfer, TransferKind
from furiosa_opt_scheduler.space import Space
from furiosa_opt_scheduler.structures import break_cycles

ONE, READ, WRITE = mapping.Broadcast(size=1), wk.HbmDirection.READ, wk.HbmDirection.WRITE
BUDGET, FP8 = Duration.parse("5s"), mapping.Scalar.F8E4M3
MAIN, SUB = wk.ComputeUnit.MAIN, wk.ComputeUnit.SUB


def dm_t(name: str, byte_count: int, chips: int = 1) -> ly.DmTensor:
    cl, sl, rem = (
        (mapping.Broadcast(size=2), mapping.Broadcast(size=256), byte_count // 512)
        if byte_count > 512 * 1024 and byte_count % 512 == 0
        else (ONE, ONE, byte_count)
    )
    return ly.DmTensor(
        name=name, scalar=mapping.Scalar.U8, chip=mapping.Broadcast(size=chips),
        cluster=cl, slice=sl, element=mapping.Broadcast(size=rem),
    )  # fmt: skip


def hbm_t(name: str, byte_count: int) -> ly.HbmTensor:
    return ly.HbmTensor(
        name=name, scalar=mapping.Scalar.U8, chip=ONE, element=mapping.Broadcast(size=byte_count)
    )


def mk_run(bind: str, named: str, inputs: tuple[str, ...] = (), **kw: object) -> sc.Run:
    return sc.Run.model_validate({
        "bind": bind, "op": "Op", "named": named, "position": (),
        "operands": tuple(sc.Operand(name=n) for n in inputs), "output": bind, **kw,
    })  # fmt: skip


def mk_each(axis: str, count: str, var: str, body: tuple[sc.Step, ...], **kw: object) -> sc.Each:
    return sc.Each.model_validate({
        "axis": axis, "tile": None, "count": count, "var": var,
        "carry": "()", "body": body, **kw,
    })  # fmt: skip


def mk_hbm(origin: str, size: int, direction: wk.HbmDirection = READ) -> wk.Hbm:
    return wk.Hbm(origin, size, 256, direction, wk.Engine.TDMA)


def test_axiom4_per_allocation_multi_output_and_disjoint_ppn_bounds() -> None:
    """Axiom 4: Per-allocation, multi-output `Scaled`, and disjoint scratch PPN stay sound."""
    m, c, p0 = Machine(), Compiler(enforce_ppn=True), pr.price_shape
    lives = tuple(DmLive("op_a", 8 << 20, 8 << 20, 0, 1, ("op_a",), ("Row",)) for _ in range(4))
    items = (wk.Dpe("op_a", 10**9, FP8, MAIN),)
    v_ir = visa.VisaIr("ps", 1, wk.Graph(items, ()), dm_lives=lives, origin_peak_ppns={"op_a": 4})
    ctx = pr.OpContext(
        "op_a", "op_a", items, (), frozenset({"row"}), False, True, False, False, True,
        False, False, 1, None, v_ir, m, c,
    )  # fmt: skip
    hbm_c = pr.ChoiceConfig(MemoryContention.UNCONTENDED, wk.MemorySpace.HBM, False, 1)
    dm_c = pr.ChoiceConfig(MemoryContention.UNCONTENDED, wk.MemorySpace.DM, False, 1)
    tm_s = pr.TileMetrics(0, 0, 1.0, 1.0, 1, 1, 1, 0, 0, 0.5, 0.5, 1.0)
    tm_f = replace(tm_s, dm_frac=0.5, scale=1.0, dm_scale=1.0)
    no_l = replace(ctx, visa=replace(v_ir, dm_lives=(), origin_peak_ppns={"op_a": 4}))
    for cx, tm, exp in (
        (ctx, tm_s, 4), (ctx, tm_f, 4), (no_l, tm_s, 4), (no_l, tm_f, 4),
        (no_l, replace(tm_s, scale=2.0, dm_scale=2.0), 8),
    ):  # fmt: skip
        assert pr.price_shape(cx, tm, hbm_c, None).scratch_ppn == exp
    sc_l = (DmLive("s", 1024, 1024, 0, 2, ("c",), ()), DmLive("s", 1024, 1024, 1, 2, ("c",), ()))
    sc_it = (mk_hbm("s", 2048),)
    v_sc = visa.VisaIr("sc", 1, wk.Graph(sc_it, ()), dm_lives=sc_l, origin_peak_ppns={"s": 2})
    ctx_sc = pr.OpContext(
        "s", "s", sc_it, (), frozenset(), True, False, False, True, True,
        False, False, 1, pg.ResourceId.TDMA, v_sc, m, c,
    )  # fmt: skip
    tm_sc = pr.TileMetrics(2048, 2048, 1.0, 1.0, 1, 1, 1, 0, 0, 1.0, 1.0, 1.0, 1, (1024, 1024))
    assert p0(ctx_sc, tm_sc, dm_c, None).out_ppn == 2
    assert p0(replace(ctx_sc, visa=replace(v_sc, dm_lives=())), tm_sc, dm_c, None).out_ppn == 2
    assert p0(ctx_sc, tm_sc, hbm_c, None).scratch_ppn == 2
    dj_l = (
        DmLive("b", 24 << 20, 24 << 20, 0, 2, ("b",), ()),
        DmLive("b", 16 << 20, 16 << 20, 3, 5, ("c",), ()),
    )
    v_dj = visa.VisaIr("dj", 1, wk.Graph(items, ()), dm_lives=dj_l)
    tm_dj = replace(tm_s, raw_tb=16 << 20, tb=16 << 20, scale=1.0, dm_scale=1.0)
    dj = p0(replace(ctx, name="b", origin_key="b", visa=v_dj), tm_dj, dm_c, None)
    assert dj.out_ppn == 2 and dj.scratch_ppn == 4


def test_axiom3_period_floor_hoisted_carry_and_multichip_inner_weight() -> None:
    """Axiom 3: Single-period scope, `Block=1`/`16` carry, 4-chip DM (`B1`), inner weight (`B2`)."""
    m = Machine()
    o_b = mk_each("Block", "blocks", "b0", (mk_run("a", "op_a"),))
    n_b = mk_each("Sub", "subs", "s", (mk_each("Block", "blocks", "b1", (mk_run("b", "op_b"),)),))
    br = sc.Branch(
        axis="Block", threshold=4, reason=sc.CapacityReason(resource=wk.MemorySpace.DM, limit=1),
        then_body=(mk_run("t", "op_then"),), else_body=(mk_run("e", "op_else"),),
    )  # fmt: skip
    sched = sc.ScheduleIr(
        family="u::ps", chips=1, counts=(("Block", "blocks", 8), ("Sub", "subs", 2)),
        tensors=(), body=(o_b, n_b, br),
    )  # fmt: skip
    counts = sched.trip_counts({"Block": 8, "Sub": 2}, single_period=True)
    assert counts["op_a"] == 1 and counts["op_b"] == 8 and counts.get("op_else") == 1
    ps_it = (
        mk_hbm("op_a", 1 << 20), mk_hbm("op_b", 1 << 20),
        mk_hbm("op_then", 100 << 20), mk_hbm("op_else", 2 << 20),
    )  # fmt: skip
    fl = cost.floor(
        sched, visa.VisaIr("ps", 1, wk.Graph(ps_it, ())),
        cost.Shape((("Block", 8), ("Sub", 2))), m, single_period=True,
    )  # fmt: skip
    assert fl.duration.microseconds == pytest.approx(((11 << 20) / m.chip.hbm.peak) * 1e6, rel=1e-6)
    bp, el256 = (sc.Index(var="b"),), mapping.Broadcast(size=256 << 20)
    c_body = (
        mk_run("x_dm", "ld_c", ("x",), position=bp, role=sc.OpRole.LOAD, dma=sc.Dma.TENSOR),
        mk_run("y_dm", "body_op", ("x_dm",), position=bp, tu=sc.Tu.MAIN),
        mk_run("y", "st_c", ("y_dm", "x"), position=bp, role=sc.OpRole.STORE, dma=sc.Dma.TENSOR),
    )
    c_loop = mk_each("Block", "blocks", "b", c_body, carry="x", init="x", bind="o", result="y")
    hx = ly.HbmTensor(name="x", scalar=mapping.Scalar.U8, chip=ONE, element=el256)
    c_ts = (hx, dm_t("x_dm", 64 << 20), dm_t("y_dm", 64 << 20), hx.model_copy(update={"name": "y"}))
    c_s = sc.ScheduleIr(
        family="u::c", chips=1, counts=(("Block", "blocks", 16),), tensors=c_ts, body=(c_loop,)
    )
    c_v = visa.VisaIr(
        "c", 1, wk.Graph((mk_hbm("ld_c", 256 << 20), wk.Dpe("body_op", 2 * 10**9, FP8, MAIN),
                          mk_hbm("st_c", 256 << 20, WRITE)), ()),
    )  # fmt: skip
    for blocks in (1, 16):
        env = pg.Envelope((("Block", range(blocks, blocks + 1)),))
        out = search.solve(c_s, c_v, env, m, BUDGET)
        assert isinstance(out, search.Optimal | search.Bounded)
        assert isinstance(search.certify(out, c_s, c_v, env, m), Ok)
        lad = search.hierarchy(c_s, c_v, cost.Shape((("Block", blocks),)), m, BUDGET)
        assert isinstance(lad, Ok) and lad.value.primal is not None
        assert lad.value.stage(search.FloorLevel.PHYSICAL).lower <= lad.value.primal
    wt4 = dm_t("w4", 100 << 20, chips=4)
    assert wt4.per_chip_size() == 100 << 20 and wt4.total_size() == 400 << 20
    ld_g = mk_run("w4", "ld_g", (), position=(sc.Index(var="g"),), dma=sc.Dma.TENSOR)
    mm_g = mk_run(
        "y4", "mm_g", ("w4",), position=(sc.Index(var="t"), sc.Index(var="g")),
        axes=(("Row", sc.IteratorKind.PARALLEL),), tu=sc.Tu.MAIN,
    )  # fmt: skip
    row_e = mk_each("Row", "rows", "t", (mk_each("Group", "groups", "g", (ld_g, mm_g)),), tile=64)
    b12_s = sc.ScheduleIr(
        family="u::b12", chips=4, counts=(("Row", "rows", 64), ("Group", "groups", 4)),
        tensors=(wt4, dm_t("y4", 4 << 20, chips=4)), body=(row_e,),
    )  # fmt: skip
    b12_it = (mk_hbm("ld_g", 100 << 20), wk.Dpe("mm_g", 4 * 10**9, FP8, MAIN))
    lad4 = search.hierarchy(
        b12_s, visa.VisaIr("b12", 4, wk.Graph(b12_it, ())),
        cost.Shape((("Row", 8), ("Group", 4))), Machine(chips=4), BUDGET,
    )  # fmt: skip
    assert isinstance(lad4, Ok) and lad4.value.primal is not None


def test_axiom5_order_pipeline_render_broadcast_and_shift_closure(tmp_path: Path) -> None:
    """Axiom 5: Pure topo fail-closed, multi-out pipeline, `Each.result`, broadcast, B5 closure."""
    ch = pg.Choice(pg.ChoiceId(0), MAIN, MemoryContention.UNCONTENDED, wk.MemorySpace.DM)
    sm_m = lw.StepMeta
    meta = {
        ("e", "e"): sm_m(5), ("p", "p"): sm_m(10), ("t", "t"): sm_m(10), ("c", "c"): sm_m(10),
    }  # fmt: skip
    bs = (
        (mk_run("c", "c", exec_method=sm.DirectMethod(tu=sc.Tu.MAIN)),),
        (mk_run("t", "t", exec_method=sm.TdmaMethod()),),
        (mk_run("p", "p", exec_method=sm.PdmaMethod()),),
        (mk_run("e", "e", exec_method=sm.DirectMethod(tu=sc.Tu.MAIN)),),
    )
    assert [r.bind for r in lw.order_steps(bs, meta) if isinstance(r, sc.Run)] == [
        "e", "p", "t", "c"
    ]  # fmt: skip
    cyc = ((mk_run("a", "a", ("c",)),), (mk_run("b", "b", ("a",)),), (mk_run("c", "c", ("b",)),))
    with pytest.raises(ValueError, match="cyclic"):
        lw.order_steps(cyc, {})
    lp = mk_run(
        "v", "lp", (), position=(sc.Index(var="ot"),), outputs=("v", "scale"), tu=sc.Tu.SUB,
    )  # fmt: skip
    up = mk_run("part", "up", ("v", "scale", "acc"), position=(sc.Index(var="ot"),), tu=sc.Tu.MAIN)
    loop = mk_each(
        "OutTile", "tiles", "ot", (lp, up),
        carry="acc", init="Carry::zero()", bind="o", result="part",
    )  # fmt: skip
    upd, pros, epis, _ = lw.peel_shift(loop, (("v", 1),))
    assert upd.tile is None and not epis and isinstance(pros[0], sc.Run)
    assert pros[0].outputs == ("v_init", "scale_init")
    pp_s = sc.ScheduleIr(
        family="u::pp", chips=1, counts=(("OutTile", "tiles", 4),), tensors=(), body=(*pros, upd)
    )
    assert not check_scope(pp_s).items
    dep = mk_run("d", "d", ("acc",), position=(sc.Index(var="ot"),), tu=sc.Tu.MAIN)
    with pytest.raises(ValueError, match="loop-local operand"):
        lw.peel_shift(loop.model_copy(update={"body": (dep, up)}), (("d", 2),))
    r_p = mk_run("ld", "ld", ("x",), position=(sc.Index(var="l"),), dma=sc.Dma.TENSOR)
    r_c = mk_run("mm", "mm", ("ld",), position=(sc.Index(var="l"),), tu=sc.Tu.MAIN)
    b5 = mk_each("Layer", "layers", "l", (r_p, r_c), carry="x", init="x", bind="o", result="mm")
    rp = dv.RunPlan
    b5_p = {("ld", "ld"): rp(ch, 0, 0, False), ("mm", "mm"): rp(ch, 1, 1, False)}
    assert not dv.loop_shifts(b5, b5_p, True)
    res_e = mk_each(
        "Layer", "layers", "l", (), carry="a", init="Carry::zero()", bind="o", result="ext"
    )
    ren = sc.unquote(
        sc.ScheduleIr(
            family="u::res", chips=1, counts=(("Layer", "layers", 4),),
            tensors=(dm_t("ext", 4096),), body=(res_e,),
        )
    )  # fmt: skip
    assert "ext: S::Handle<mapping::ExtDm>" in ren[: ren.index("{", ren.index("forward"))]
    sram = {
        "region": "Sram", "mappings": {
            "Cluster": {"Broadcast": {"size": 2}}, "Partitioning": {"Broadcast": {"size": 256}},
            "InSlice": {"Broadcast": {"size": 1024}},
        },
    }  # fmt: skip
    bks = (
        ("tu_str", "TransposedDim1Broadcast", 1),
        ("tu_flat", {"kind": "TransposedDim1Broadcast", "dim0_volume": 8}, 2),
    )
    bd = [{"metadata": {"origin": o}, "kind": {"TensorOp": {"Tu": {"args": {"fetch_args": {
        "sram_input_shape": sram, "sram_input_element_type": "Bfloat16",
        "broadcast_kind": bk, "is_main_context": True,
    }}, "output": {"Fresh": i}}}}} for o, bk, i in bks]  # fmt: skip
    (p := tmp_path / "b.json").write_text(
        json.dumps({"launches": [["s", {"chip": 1}]], "functions": {"s": {"body": bd}}}), "utf-8"
    )
    loaded = visa.load(p)
    assert isinstance(loaded, Ok)
    for orig in ("tu_str", "tu_flat"):
        sws = [it for it in loaded.value.by_origin(orig) if isinstance(it, wk.Switch)]
        assert len(sws) == 1 and sws[0].config == "TransposedBroadcast1"
    sw_cfg = ly.TransposedBroadcast1(slice0=8, slice1=8)
    s_r = (
        sc.Run(
            bind="y", op="Transfer", named="tu_flat", position=(sc.At(step=0),),
            operands=(), output="y", exec_method=sm.SwitchMethod(tu=sc.Tu.MAIN, switch=sw_cfg),
        ),
        mk_run("w", "ld_w", dma=sc.Dma.TENSOR),
    )  # fmt: skip
    sw_s = sc.ScheduleIr(family="u::sw", chips=1, counts=(), tensors=(dm_t("y", 4096),), body=s_r)
    sw_it = (*loaded.value.by_origin("tu_flat"), mk_hbm("ld_w", 4 << 20))
    prog = pg.build(sw_s, visa.VisaIr("sw", 1, wk.Graph(sw_it, ())), pg.Envelope(()), Machine())
    by_n = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    sw_chs = prog.parameters.choices[by_n["tu_flat"]]
    m_d = min(c.costs[0].duration.midpoint.microseconds for c in sw_chs if c.unit is MAIN)
    s_d = min(c.costs[0].duration.midpoint.microseconds for c in sw_chs if c.unit is SUB)
    assert m_d == pytest.approx(s_d * 4.5, rel=1e-6)
    assert prog.parameters.operations[by_n["ld_w"]].legal_units == (MAIN,)


def test_inner_each_barrier_forbids_precedence_wrap_teleport() -> None:
    """Inner `Each(tile=None)` `inner_shift` never lets a consumer teleport before outer preds."""
    m = Machine()
    r_pre = mk_run("pre", "pre", (), position=(sc.At(step=0),), tu=sc.Tu.MAIN)
    r_ex = mk_run("ex", "ex", ("pre",), position=(sc.Index(var="t"),), dma=sc.Dma.PCIE)
    r_mm = mk_run("mm", "mm", ("ex",), position=(sc.Index(var="t"),), tu=sc.Tu.MAIN)
    loop = mk_each("Tile", "tiles", "t", (r_ex, r_mm), carry="()", init="()", bind="o", result="mm")
    r_post = mk_run("post", "post", ("o",), position=(sc.At(step=2),), tu=sc.Tu.MAIN)
    sched = sc.ScheduleIr(
        family="u::inner_bar",
        chips=1,
        counts=(("Tile", "tiles", 4),),
        tensors=(dm_t("pre", 4096), dm_t("ex", 4096), dm_t("mm", 4096), dm_t("post", 4096)),
        body=(r_pre, loop, r_post),
    )
    vir = visa.VisaIr(
        "inner_bar",
        1,
        wk.Graph(
            (
                wk.Dpe("pre", 5 * 10**10, mapping.Scalar.BF16, MAIN),
                wk.Link("ex", 8 << 20, 2, wk.LinkKind.PCIE),
                wk.Dpe("mm", 4 * 10**9, mapping.Scalar.BF16, MAIN),
                wk.Ve("post", 4 * 10**6, 1, MAIN),
            ),
            (),
        ),
    )
    env = pg.Envelope(())
    prog = pg.build(sched, vir, env, m)
    by_n = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    precs = {(e.producer, e.consumer) for e in prog.laws if isinstance(e, pg.law.Precedence)}
    assert (by_n["pre"], by_n["mm"]) in precs and (by_n["ex"], by_n["post"]) in precs
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    st = out.certificate.regimes[0].assignment.shapes[0]
    assert st.starts[by_n["mm"]] >= st.ends[by_n["pre"]]
    assert st.starts[by_n["post"]] >= st.ends[by_n["ex"]]


def test_chained_shift_inner_to_outer_and_nested_each_init_rewrite() -> None:
    """Chained `inner_shift=True->False` binds `_next`; outer shift rewrites `carry==init`."""
    m = Machine()
    r_ld = mk_run("x_dm", "ld_x", ("x_h",), position=(sc.Index(var="b"),), dma=sc.Dma.TENSOR)
    r_mm = mk_run("qk_dm", "qkv", ("x_dm",), position=(sc.Index(var="b"),), tu=sc.Tu.MAIN)
    r_ve = mk_run("y_dm", "norm", ("qk_dm",), position=(sc.Index(var="b"),), tu=sc.Tu.SUB)
    loop = mk_each(
        "Batch", "batches", "b", (r_ld, r_mm, r_ve), carry="()", init="()", bind="o", result="y_dm"
    )
    sched = sc.ScheduleIr(
        family="u::chain_sh",
        chips=1,
        counts=(("Batch", "batches", 8),),
        tensors=(hbm_t("x_h", 4096), dm_t("x_dm", 4096), dm_t("qk_dm", 4096), dm_t("y_dm", 4096)),
        body=(loop,),
    )
    vir = visa.VisaIr(
        "chain_sh",
        1,
        wk.Graph(
            (
                mk_hbm("ld_x", 4 << 20),
                wk.Dpe("qkv", 4 * 10**9, mapping.Scalar.BF16, MAIN),
                wk.Ve("norm", 8 * 10**6, 1, SUB),
            ),
            (),
        ),
    )
    out = search.solve(sched, vir, pg.Envelope(()), m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, pg.Envelope(()), m), Ok)

    inner_run = mk_run("acc", "step", ("acc",), position=(sc.Index(var="l"), sc.Index(var="g")))
    inner = mk_each(
        "Group", "groups", "g", (inner_run,), carry="acc", init="acc", bind="g_out", result="acc"
    )
    shifted_inner = lw.shift_nested_each(inner, "l", {"acc": "acc_next", "h": "h_out"})
    assert shifted_inner.init == "acc_next" and shifted_inner.carry == "acc"


def test_axis_split_residency_mismatch_and_nested_tiled_each_tiles() -> None:
    """`split_axis` refuses HBM/DM carry mismatch; nested tiled `Each` keeps per-loop tiles."""
    m = Machine()
    r_q = mk_run("q_dm", "load_q", ("q_h",), position=(), dma=sc.Dma.TENSOR).model_copy(
        update={"axes": (("Head", sc.IteratorKind.PARALLEL),)}
    )
    s_mis = sc.ScheduleIr(
        family="u::mis",
        chips=1,
        counts=(),
        tensors=(hbm_t("q_h", 4096), dm_t("q_dm", 4096)),
        body=(r_q,),
    )
    assert pg.spacetime.apply_splits(s_mis, (pg.AxisSplit("Head", 2, "heads"),)) is None

    r_lq = mk_run("q", "lq", ("qh",), position=(sc.Index(var="qr"),), dma=sc.Dma.TENSOR).model_copy(
        update={"axes": (("QRow", sc.IteratorKind.PARALLEL),)}
    )
    r_fk = mk_run(
        "fk", "fk", ("q", "acc"), position=(sc.Index(var="qr"), sc.Index(var="ks")), tu=sc.Tu.MAIN
    ).model_copy(
        update={"axes": (("QRow", sc.IteratorKind.PARALLEL), ("KSpan", sc.IteratorKind.REDUCTION))}
    )
    e_k = mk_each(
        "KSpan", "ks_cnt", "ks", (r_fk,),
        carry="acc", init="Carry::zero()", bind="k_out", result="fk",
    ).model_copy(update={"tile": 2048})  # fmt: skip
    r_so = mk_run(
        "oh", "so", ("k_out", "oh_in"), position=(sc.Index(var="qr"),), dma=sc.Dma.TENSOR
    ).model_copy(update={"axes": (("QRow", sc.IteratorKind.PARALLEL),)})
    e_q = mk_each(
        "QRow", "qr_cnt", "qr", (r_lq, e_k, r_so),
        carry="oh_in", init="oh_in", bind="q_out", result="oh",
    ).model_copy(update={"tile": 2048})  # fmt: skip
    s_nt = sc.ScheduleIr(
        family="u::nested_tile",
        chips=1,
        counts=(("QRow", "qr_cnt", 4096), ("KSpan", "ks_cnt", 4096)),
        tensors=(
            hbm_t("qh", 4096), hbm_t("oh_in", 4096), hbm_t("oh", 4096),
            dm_t("q", 32 << 20), dm_t("fk", 4096),
        ),
        body=(e_q,),
    )  # fmt: skip
    v_nt = visa.VisaIr(
        "nested_tile",
        1,
        wk.Graph(
            (
                mk_hbm("lq", 16 << 20),
                wk.Dpe("fk", 8 * 10**9, mapping.Scalar.BF16, MAIN),
                mk_hbm("so", 4 << 20),
            ),
            (),
        ),
    )
    env_nt = pg.Envelope((pg.AxisRange("QRow", range(4096, 4097)),))
    out_nt = search.solve(s_nt, v_nt, env_nt, m, BUDGET)
    assert isinstance(out_nt, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out_nt, s_nt, v_nt, env_nt, m), Ok)


def test_option1_slotted_at_k_roundtrip_render_scope_and_events() -> None:
    """`At(k)` mixed with `Symbol(axis)` round-trips via `IndexEq` + post-loop `CountLe`."""
    r_loop = mk_run("y", "work", (), position=(sc.Index(var="g"),), tu=sc.Tu.MAIN)
    r_slot = mk_run("w", "prefetch", (), position=(sc.Index(var="g"),), dma=sc.Dma.TENSOR)
    loop = mk_each(
        "Group", "groups", "g", (r_loop, r_slot), carry="()", init="()", bind="o", result="y"
    )
    sched = sc.ScheduleIr(
        family="u::opt1",
        chips=1,
        counts=(("Group", "groups", 4),),
        tensors=(dm_t("y", 4096), dm_t("w", 4096)),
        body=(loop,),
    )
    orig = pg.spacetime.from_schedule(sched)
    slotted_seq = pg.spacetime.pack_sequence(
        (mapping.At(index=0), mapping.At(index=2), mapping.At(index=0))
    )
    target = (orig[0], pg.spacetime.ScheduleMapping(slotted_seq, orig[1].tensor))
    lowered = pg.spacetime.to_schedule(sched, target)
    assert len(lowered.body) == 2
    assert isinstance(lowered.body[0], sc.Each) and isinstance(lowered.body[1], sc.Branch)
    assert lowered.body[1].effective_guard == sc.CountLe(axis="Group", threshold=2, count="groups")
    in_br = lowered.body[0].body[-1]
    assert isinstance(in_br, sc.Branch) and in_br.effective_guard == sc.IndexEq(var="g", slot=2)
    assert pg.spacetime.from_schedule(lowered) == target
    assert pg.spacetime.to_schedule(lowered, pg.spacetime.from_schedule(lowered)) == lowered
    assert not check_scope(lowered).items
    src = sc.unquote(lowered)
    assert "branch_slot(" in src and "BranchReason::Slot { slot: 2 }" in src

    bad_br = sc.Branch(
        axis="Group", threshold=2, reason=sc.SlotReason(slot=2),
        guard=sc.IndexEq(var="missing", slot=2), then_body=(), else_body=(),
    )  # fmt: skip
    assert check_scope(sched.model_copy(update={"body": (bad_br,)})).items

    vir = visa.VisaIr(
        "opt1", 1, wk.Graph((wk.Dpe("work", 10**9, FP8, MAIN), mk_hbm("prefetch", 1 << 20)), ())
    )
    ev_in = cost.expand(lowered, vir, cost.Shape((("Group", 4),)))
    ev_fb = cost.expand(lowered, vir, cost.Shape((("Group", 1),)))
    assert [e.coord for e in ev_in.events if e.origin == "prefetch"] == [(("Group", 2),)]
    assert [e.coord for e in ev_fb.events if e.origin == "prefetch"] == [()]
    assert lowered.trip_counts({"Group": 4})["prefetch"] == 1
    assert lowered.trip_counts({"Group": 1})["prefetch"] == 1


def test_visa_local_dram_copy_and_static_for_trip_scaling(tmp_path: Path) -> None:
    """Same-chip `Dram->Dram` lowers to `Hbm RW`; static `For` scales work without scaling DM."""
    sharded = {"Symbol": {"symbol": "ChipAxis", "size": 4}}
    bcast = {"Broadcast": {"size": 4}}
    in_el = {"Broadcast": {"size": 4096}}
    local_shape = {"region": "Dram", "mappings": {"Chip": sharded, "InSlice": in_el}}
    bcast_shape = {"region": "Dram", "mappings": {"Chip": bcast, "InSlice": in_el}}
    sram_shape = {"region": "Sram", "mappings": {"Chip": sharded, "InSlice": in_el}}
    dma_local = {
        "metadata": {"origin": "local_copy"},
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {
                        "input_buffer_type": "Dram",
                        "output_buffer_type": "Dram",
                        "input_shape": local_shape,
                        "input_element_type": "Int8",
                        "output_shape": local_shape,
                        "output_element_type": "Int8",
                    }
                }
            }
        },
    }
    dma_cross = {
        "metadata": {"origin": "cross_chip"},
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {
                        "input_buffer_type": "Dram",
                        "output_buffer_type": "Dram",
                        "input_shape": local_shape,
                        "input_element_type": "Int8",
                        "output_shape": bcast_shape,
                        "output_element_type": "Int8",
                    }
                }
            }
        },
    }
    dma_load = {
        "metadata": {"origin": "loop_load"},
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {
                        "input_buffer_type": "Dram",
                        "output_buffer_type": "Sram",
                        "input_shape": local_shape,
                        "input_element_type": "Int8",
                        "output_shape": sram_shape,
                        "output_element_type": "Int8",
                    },
                    "output": {"Fresh": 1},
                }
            }
        },
    }
    dyn_load = {
        "metadata": {"origin": "dyn_load"},
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {
                        "input_buffer_type": "Dram",
                        "output_buffer_type": "Sram",
                        "input_shape": local_shape,
                        "input_element_type": "Int8",
                        "output_shape": sram_shape,
                        "output_element_type": "Int8",
                    },
                    "output": {"Fresh": 2},
                }
            }
        },
    }
    doc = {
        "launches": [["entry", {"chip": 4}]],
        "functions": {
            "entry": {
                "body": [
                    dma_local,
                    dma_cross,
                    {
                        "kind": {
                            "For": {
                                "begin": {"Const": {"Int": {"U64": 0}}},
                                "end": {"Const": {"Int": {"U64": 8}}},
                                "extent": None,
                                "inner": [
                                    {
                                        "kind": {
                                            "For": {
                                                "begin": {"Const": {"Int": {"U64": 0}}},
                                                "end": {"Const": {"Int": {"U64": 4}}},
                                                "extent": None,
                                                "inner": [dma_load],
                                            }
                                        }
                                    }
                                ],
                            }
                        }
                    },
                    {
                        "kind": {
                            "For": {
                                "begin": {"Const": {"Int": {"U64": 0}}},
                                "end": {"Const": {"Int": {"Usize": 128}}},
                                "extent": {"Var": 9},
                                "inner": [dyn_load],
                            }
                        }
                    },
                ]
            }
        },
    }
    path = tmp_path / "visa_v3_v4.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    by_orig = {it.origin: it for it in vir.graph.items}
    assert isinstance(by_orig["local_copy"], wk.Hbm)
    assert by_orig["local_copy"].direction is wk.HbmDirection.RW
    assert isinstance(by_orig["cross_chip"], wk.Link)
    assert by_orig["cross_chip"].chips == 4
    assert isinstance(by_orig["loop_load"], wk.Hbm)
    assert by_orig["loop_load"].bytes_count == 32 * 4096
    assert isinstance(by_orig["dyn_load"], wk.Hbm)
    assert by_orig["dyn_load"].bytes_count == 4096
    loop_allocs = [a for a in vir.graph.allocations if a.origin == "loop_load"]
    assert len(loop_allocs) == 1 and loop_allocs[0].live == 4096


def test_inner_loop_vrf_carry_blocks_pre_consumer_overflow() -> None:
    """Inner-loop VRF carry stays live from loop entry, rejecting pre-consumer VRF overflow."""
    m = Machine()
    vrf_p = ly.VrfTensor(
        name="p_buf",
        scalar=mapping.Scalar.U8,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=mapping.Broadcast(size=3072),
    )
    sched = sc.ScheduleIr(
        family="vrf_carry_ce",
        chips=1,
        counts=(("Group", "groups", 4),),
        tensors=(dm_t("b_out", 4096), dm_t("a_out", 4096), vrf_p, dm_t("c_out", 4096)),
        body=(
            mk_run("b_out", "before", tu=MAIN),
            sc.Each(
                axis="Group",
                tile=None,
                count="groups",
                var="g",
                carry="()",
                body=(
                    mk_run("a_out", "a", ("b_out",), position=(sc.Index(var="g"),), tu=MAIN),
                    mk_run(
                        "p_buf",
                        "p",
                        ("b_out",),
                        position=(sc.Index(var="g"),),
                        role=sc.OpRole.LOAD,
                        tu=SUB,
                    ),  # fmt: skip
                    mk_run(
                        "c_out", "c", ("a_out", "p_buf"), position=(sc.Index(var="g"),), tu=MAIN
                    ),
                ),
            ),
        ),
    )
    items = (
        wk.Ve("before", 1 << 20, 1, MAIN),
        wk.Ve("a", 4 << 20, 1, MAIN),
        wk.Sram("p", 512 * 3072, 256, False, slice_bytes=3072, unit=SUB),
        wk.Ve("c", 4 << 20, 1, MAIN),
    )
    allocs = (wk.Allocation("a", wk.MemorySpace.VRF, 7168, 7168),)
    vir = visa.VisaIr("vrf_carry_ce", 1, wk.Graph(items, (), allocs))
    env = pg.Envelope((pg.AxisRange("Group", range(4, 5)),))
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    assign = out.certificate.regimes[0].assignment
    prog = pg.build(sched, vir, env, m)
    p_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "p")
    assert assign.operations[p_idx].shift == 0

    sh_choice = next(c for c in prog.parameters.choices[p_idx] if c.shift_max > 0)
    bad_ops = tuple(
        pg.OperationChoice(p_idx, sh_choice.id, 1) if dec.operation == p_idx else dec
        for dec in assign.operations
    )
    bad_assign = replace(assign, operations=bad_ops)
    viol = check_assignment(prog, bad_assign)
    assert viol is not None and "vrf" in viol.site


def test_prune_branches_preserves_index_eq_under_envelope() -> None:
    """`prune_branches` folds `CountLe` by envelope but never deletes `IndexEq` branches."""
    sched = sc.ScheduleIr(
        family="prune_index_eq",
        chips=1,
        counts=(("Group", "groups", 4),),
        tensors=(dm_t("p_out", 4096),),
        body=(
            sc.Each(
                axis="Group",
                tile=None,
                count="groups",
                var="g",
                carry="()",
                body=(
                    sc.Branch(
                        axis="Group",
                        threshold=2,
                        reason=sc.SlotReason(slot=2),
                        guard=sc.IndexEq(var="g", slot=2),
                        then_body=(mk_run("p_out", "p"),),
                        else_body=(),
                    ),
                ),
            ),
        ),
    )
    env = pg.Envelope((pg.AxisRange("Group", range(4, 5)),))
    pruned = pg.loops.prune_branches(sched, env)
    assert pruned.trip_counts({"Group": 4}) == {"p": 1, "p_out": 1}


def test_tiled_at_slot_fallback_uses_actual_trip_count() -> None:
    """Tiled `At(k)` fallback compares `ceil(extent / tile)` rather than raw `extent`."""
    sched = sc.ScheduleIr(
        family="tiled_slot",
        chips=1,
        counts=(("Group", "groups", 16),),
        tensors=(dm_t("x_out", 4096), dm_t("slot_out", 4096)),
        body=(
            sc.Each(
                axis="Group",
                tile=4,
                count="groups",
                var="g",
                carry="()",
                body=(mk_run("x_out", "x"), mk_run("slot_out", "slot_op")),
            ),
        ),
    )
    orig = spacetime.from_schedule(sched)
    slotted = spacetime.ScheduleMapping(
        spacetime.pack_sequence((mapping.At(index=0), mapping.At(index=2), mapping.At(index=0))),
        orig[1].tensor,
    )
    lowered = spacetime.to_schedule(sched, (orig[0], slotted))
    vir = visa.VisaIr(
        "tiled_slot",
        1,
        wk.Graph(
            (
                wk.Ve("x", 1 << 20, 1, MAIN),
                wk.Ve("slot_op", 1 << 20, 1, MAIN),
            ),
            (),
        ),
    )
    for ext in (4, 8, 9, 12):
        ev = cost.expand(lowered, vir, cost.Shape((("Group", ext),)))
        assert sum(1 for e in ev.events if e.origin == "slot_op") == 1
        assert lowered.trip_counts({"Group": ext})["slot_op"] == 1


def test_trip_counts_binds_index_eq_to_named_loop_var() -> None:
    """`trip_counts` divides by the loop matching `IndexEq.var` and never double-divides."""
    sched = sc.ScheduleIr(
        family="nested_index_eq",
        chips=1,
        counts=(("Group", "groups", 4), ("Inner", "inners", 3)),
        tensors=(dm_t("p_out", 4096),),
        body=(
            sc.Each(
                axis="Group",
                tile=None,
                count="groups",
                var="g",
                carry="()",
                body=(
                    sc.Each(
                        axis="Inner",
                        tile=None,
                        count="inners",
                        var="i",
                        carry="()",
                        body=(
                            sc.Branch(
                                axis="Group",
                                threshold=2,
                                reason=sc.SlotReason(slot=2),
                                guard=sc.IndexEq(var="g", slot=2),
                                then_body=(
                                    sc.Branch(
                                        axis="Group",
                                        threshold=2,
                                        reason=sc.SlotReason(slot=2),
                                        guard=sc.IndexEq(var="g", slot=2),
                                        then_body=(mk_run("p_out", "p"),),
                                        else_body=(),
                                    ),
                                ),
                                else_body=(),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    vir = visa.VisaIr(
        "nested_index_eq",
        1,
        wk.Graph((wk.Ve("p", 1 << 20, 1, MAIN),), ()),
    )
    shape = cost.Shape((("Group", 4), ("Inner", 3)))
    assert sched.trip_counts({"Group": 4, "Inner": 3})["p"] == 3
    assert len(cost.expand(sched, vir, shape).events) == 3


def test_from_schedule_preserves_non_empty_else_on_index_eq() -> None:
    """`from_schedule`/`to_schedule` preserves non-empty `else_body` on `IndexEq` branches."""
    sched = sc.ScheduleIr(
        family="index_eq_else",
        chips=1,
        counts=(("Group", "groups", 4),),
        tensors=(dm_t("x_out", 4096), dm_t("a_out", 4096), dm_t("b_out", 4096)),
        body=(
            sc.Each(
                axis="Group",
                tile=None,
                count="groups",
                var="g",
                carry="()",
                body=(
                    mk_run("x_out", "x"),
                    sc.Branch(
                        axis="Group",
                        threshold=2,
                        reason=sc.SlotReason(slot=2),
                        guard=sc.IndexEq(var="g", slot=2),
                        then_body=(mk_run("a_out", "a"),),
                        else_body=(mk_run("b_out", "b"),),
                    ),
                ),
            ),
        ),
    )
    lifted = spacetime.from_schedule(sched)
    assert len(lifted) == 3
    assert spacetime.to_schedule(sched, lifted) == sched


def test_visa_walk_for_zero_trip_and_no_outer_layer_double_count(tmp_path: Path) -> None:
    """Zero-trip `For(0..0)` emits 0 items; outer `For(0..5)` does not double-count `Each(5)`."""
    s_dram = {"region": "Dram", "mappings": {"InSlice": {"Broadcast": {"size": 4096}}}}
    s_sram = {"region": "Sram", "mappings": {"InSlice": {"Broadcast": {"size": 4096}}}}

    def dma_stmt(orig: str, out_id: int) -> dict[str, object]:
        return {
            "metadata": {"origin": orig},
            "kind": {
                "TensorOp": {
                    "Dma": {
                        "args": {
                            "input_buffer_type": "Dram",
                            "output_buffer_type": "Sram",
                            "input_shape": s_dram,
                            "input_element_type": "Int8",
                            "output_shape": s_sram,
                            "output_element_type": "Int8",
                        },
                        "output": {"Fresh": out_id},
                    }
                }
            },
        }

    zero_doc = {
        "launches": [["entry", {"chip": 1}]],
        "functions": {
            "entry": {
                "body": [
                    {
                        "kind": {
                            "For": {
                                "begin": {"Const": {"Int": {"U64": 0}}},
                                "end": {"Const": {"Int": {"U64": 0}}},
                                "inner": [dma_stmt("dead", 1)],
                            }
                        }
                    }
                ]
            }
        },
    }
    p_zero = tmp_path / "zero_trip.visa.json"
    p_zero.write_text(json.dumps(zero_doc), encoding="utf-8")
    v_zero = visa.load(p_zero)
    assert isinstance(v_zero, Ok) and v_zero.value.graph.items == ()

    layer_doc = {
        "launches": [["entry", {"chip": 1}]],
        "functions": {
            "entry": {
                "body": [
                    {
                        "kind": {
                            "For": {
                                "begin": {"Const": {"Int": {"U64": 0}}},
                                "end": {"Const": {"Int": {"U64": 5}}},
                                "inner": [
                                    dma_stmt("op1", 1),
                                    {
                                        "kind": {
                                            "For": {
                                                "begin": {"Const": {"Int": {"U64": 0}}},
                                                "end": {"Const": {"Int": {"U64": 4}}},
                                                "inner": [dma_stmt("op_inner", 2)],
                                            }
                                        }
                                    },
                                ],
                            }
                        }
                    }
                ]
            }
        },
    }
    p_layer = tmp_path / "layer5.visa.json"
    p_layer.write_text(json.dumps(layer_doc), encoding="utf-8")
    v_layer = visa.load(p_layer)
    assert isinstance(v_layer, Ok)
    by_o = {it.origin: it for it in v_layer.value.graph.items}
    assert isinstance(by_o["op1"], wk.Hbm) and by_o["op1"].bytes_count == 4096
    assert isinstance(by_o["op_inner"], wk.Hbm) and by_o["op_inner"].bytes_count == 4 * 4096

    single_doc = {
        "launches": [["entry", {"chip": 1}]],
        "functions": {
            "entry": {
                "body": [
                    {
                        "kind": {
                            "For": {
                                "begin": {"Const": {"Int": {"U64": 0}}},
                                "end": {"Const": {"Int": {"U64": 5}}},
                                "inner": [dma_stmt("op1", 1)],
                            }
                        }
                    }
                ]
            }
        },
    }
    p_single = tmp_path / "layer5_single.visa.json"
    p_single.write_text(json.dumps(single_doc), encoding="utf-8")
    v_single = visa.load(p_single)
    assert isinstance(v_single, Ok)
    sched = sc.ScheduleIr(
        family="layer5_single",
        chips=1,
        counts=(("Layer", "layers", 5),),
        tensors=(dm_t("op1", 4096),),
        body=(
            sc.Each(
                axis="Layer",
                tile=None,
                count="layers",
                var="l",
                carry="()",
                body=(mk_run("op1", "op1"),),
            ),
        ),
    )
    m = Machine()
    fl = cost.floor(sched, v_single.value, cost.Shape((("Layer", 5),)), m)
    exp_us = (5 * 4096 / m.chip.hbm.peak) * 1e6
    assert abs(fl.duration.microseconds - exp_us) / exp_us < 1e-6


def test_slice_factor_space_filters_invalid_base_without_clamping() -> None:
    """`slice_factor_space` rejects invalid `factor=1` bases instead of returning clamped bytes."""
    m = Machine()
    bad_slice = ly.DmTensor(
        name="bad_sl",
        scalar=mapping.Scalar.U8,
        chip=ONE,
        cluster=ONE,
        slice=mapping.Broadcast(size=257),
        element=mapping.Broadcast(size=65537),
    )
    sp = layout_space.slice_factor_space(
        layout_space.LayoutSpec(bad_slice, "Row", hbm_aligned=True, allow_multi_pass=False),
        {"Row": 1},
        m,
    )
    assert sp.items == ()


def test_scatter_plans_intersects_symbolic_layouts_across_corners() -> None:
    """`scatter_plans` intersects identical symbolic layouts across corners, never by rank."""
    m = Machine()
    row_sym = mapping.Symbol(symbol="Row", size=0)
    el = mapping.Pair(left=row_sym, right=mapping.Broadcast(size=256))
    src = ly.HbmTensor(name="src", scalar=mapping.Scalar.U8, chip=ONE, element=el)
    dst = ly.DmTensor(
        name="dst", scalar=mapping.Scalar.U8, chip=ONE, cluster=ONE, slice=ONE, element=el
    )
    run = mk_run("dst", "load_dst", ("src",), role=sc.OpRole.LOAD)
    plans = layout_space.scatter_plans(run, {"src": src, "dst": dst}, ({"Row": 4}, {"Row": 16}), m)
    assert len(plans) == 2
    for row in plans:
        assert len(row) == 2
        assert row[0][0] == row[1][0]
        assert row[0][0].slice.allocated({"Row": 4}) <= 4


def test_compact_asap_enforces_lexicographic_shifts_and_all_op_starts() -> None:
    """`compact_asap` minimizes non-prefetch cuts before pure prefetches, then all starts."""
    spec = opt.CspSpec(
        num_ops=3,
        num_shapes=1,
        choice_shift_max=((1,), (1,), (1,)),
        shape_floors=(10,),
        durations=(
            opt.CspDuration("d0", 0, 0, ((0, 2),)),
            opt.CspDuration("d1", 1, 0, ((0, 2),)),
            opt.CspDuration("d2", 2, 0, ((0, 2),)),
        ),
        deferred_ops=frozenset({1, 2}),
    )
    assert spec.cut_ops == (0,)
    model = cp_model.CpModel()
    mv = build_vars(model, spec)
    add_rules(model, spec, mv)
    model.add(mv.shifts[0] + mv.shifts[1] >= 1)
    model.add(mv.shifts[0] + mv.shifts[2] >= 1)
    model.add(mv.periods[0] == 10)
    z = model.new_int_var(0, 10_000, "Z")
    model.add(mv.periods[0] * spec.scale <= z * 10)
    model.minimize(z)
    first = cp_model.CpSolver()
    assert first.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    comp = compact_asap(model, spec, mv, z, first)
    shifts = tuple(int(comp.value(mv.shifts[i])) for i in range(3))
    starts = tuple(int(comp.value(mv.starts[(i, 0)])) for i in range(3))
    assert shifts == (0, 1, 1)
    assert starts == (0, 0, 0)


def test_timeline_estimate_threads_compiler_and_ideal_has_zero_debt() -> None:
    """`estimate()` threads `compiler` into `simulate()`; `Compiler.ideal()` has zero debt."""
    m = Machine()
    ideal = Compiler.ideal()
    assert ideal.main_transposed_bcast_scale == 1.0
    assert ideal.sub_trf_scale == 1.0
    assert ideal.branch_dispatch.nominal == Duration.ZERO

    fill_sub = wk.Sram("sub_fill", 512 * 4096, 256, False, slice_bytes=4096, unit=SUB)
    vir = visa.VisaIr("sub_fill_fn", 1, wk.Graph((fill_sub,), ()))
    est1 = cost.estimate(vir, cost.Shape(()), m, compiler=Compiler(sub_trf_scale=1.0))
    est3 = cost.estimate(vir, cost.Shape(()), m, compiler=Compiler(sub_trf_scale=3.0))
    d1 = cost.duration(fill_sub, MemoryContention.UNCONTENDED, m, Compiler(sub_trf_scale=1.0))
    d3 = cost.duration(fill_sub, MemoryContention.UNCONTENDED, m, Compiler(sub_trf_scale=3.0))
    assert est1.total == d1
    assert est3.total == d3
    assert est3.total.midpoint.microseconds > est1.total.midpoint.microseconds * 2.0
    assert est3.compiler_gap.microseconds > 1.0


def test_verify_cover_rejects_tiled_regime_branch_guard() -> None:
    """`verify_cover` dispatches via `effective_guard` and rejects tiled regime guards."""
    m = Machine()
    br = sc.Branch(
        axis="G",
        threshold=2,
        reason=sc.CrossoverReason(low_label="lo", high_label="hi"),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("b", "b", tu=MAIN),),
    )
    sched = sc.ScheduleIr(
        family="cover_guard",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(br,),
    )
    vir = visa.VisaIr(
        "cover_guard",
        1,
        wk.Graph((wk.Ve("a", 1 << 16, 1, MAIN), wk.Ve("b", 1 << 16, 1, MAIN)), ()),
    )
    env = pg.Envelope((pg.AxisRange("G", range(1, 5)),))
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    em_br = out.schedule.body[0]
    assert isinstance(em_br, sc.Branch)
    bad_br = em_br.model_copy(update={"guard": sc.CountLe(axis="G", threshold=2, tile=4)})
    bad_out = replace(out, schedule=out.schedule.model_copy(update={"body": (bad_br,)}))
    res = search.certify(bad_out, sched, vir, env, m)
    assert isinstance(res, Err)


def test_verify_rejects_mutated_index_eq_slot_and_accepts_canonical_at_fallback() -> None:
    """`verify` rejects mutated `IndexEq` slots and accepts canonical `At(k)` with fallback."""
    m = Machine()
    slot_br = sc.Branch(
        axis="G",
        threshold=2,
        reason=sc.SlotReason(slot=2),
        guard=sc.IndexEq(var="g", slot=2),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("b", "b", tu=MAIN),),
    )
    sched = sc.ScheduleIr(
        family="slot_mut",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(mk_each("G", "gs", "g", (slot_br,)),),
    )
    vir = visa.VisaIr(
        "slot_mut",
        1,
        wk.Graph((wk.Ve("a", 1 << 16, 1, MAIN), wk.Ve("b", 1 << 16, 1, MAIN)), ()),
    )
    env = pg.Envelope((pg.AxisRange("G", range(4, 5)),))
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    em_each = out.schedule.body[0]
    assert isinstance(em_each, sc.Each) and isinstance(em_each.body[0], sc.Branch)
    mut_br = em_each.body[0].model_copy(
        update={
            "threshold": 7,
            "reason": sc.SlotReason(slot=7),
            "guard": sc.IndexEq(var="g", slot=7),
        }
    )
    mut_sched = out.schedule.model_copy(
        update={"body": (em_each.model_copy(update={"body": (mut_br,)}),)}
    )
    mut_res = search.certify(replace(out, schedule=mut_sched), sched, vir, env, m)
    assert isinstance(mut_res, Err) and mut_res.error.site.startswith("realization.")

    base = sc.ScheduleIr(
        family="at_fallback",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(dm_t("x", 4096), dm_t("a", 4096)),
        body=(mk_each("G", "gs", "g", (mk_run("x", "x", tu=MAIN), mk_run("a", "a", tu=MAIN))),),
    )
    vir2 = visa.VisaIr(
        "at_fallback",
        1,
        wk.Graph((wk.Ve("x", 1 << 16, 1, MAIN), wk.Ve("a", 1 << 16, 1, MAIN)), ()),
    )
    out2 = search.solve(base, vir2, env, m, BUDGET)
    assert isinstance(out2, search.Optimal | search.Bounded)
    orig_maps = spacetime.from_schedule(out2.schedule)
    at2 = spacetime.pack_sequence((mapping.At(index=0), mapping.At(index=2), mapping.At(index=0)))
    slotted = spacetime.to_schedule(
        out2.schedule, (orig_maps[0], replace(orig_maps[1], sequence=at2))
    )
    prog2 = pg.build(base, vir2, env, m)
    assert check_realization(prog2, out2.certificate.regimes[0].assignment, slotted).items == ()
    assert (
        check_realization(
            prog2, out2.certificate.regimes[0].assignment, slotted, source=slotted
        ).items
        == ()
    )


def test_csp_wrapped_begins_matches_non_wrapped_infeasibility() -> None:
    """`WrapKey` threads `begins` into `add_exact_wrap` so wrapped spans catch overlap."""

    def run_case(wrap: bool) -> opt.CspOutcome:
        spec = opt.CspSpec(
            num_ops=3,
            num_shapes=1,
            choice_shift_max=((0,), (1,), (0,)),
            shape_floors=(7,),
            durations=(
                opt.CspDuration("d0", 0, 0, ((0, 1),)),
                opt.CspDuration("d1", 1, 0, ((0, 1),)),
                opt.CspDuration("d2", 2, 0, ((0, 1),)),
            ),
            precedences=(
                opt.CspPrecedence("p01", 0, 1, 0, shift_scope=opt.ShiftScope.NONE),
                opt.CspPrecedence("p12", 1, 2, 0, shift_scope=opt.ShiftScope.NONE),
            ),
            capacities=(
                opt.CspCapacity(
                    "cap_vrf",
                    0,
                    8192,
                    (
                        opt.CspDemand(0, (0,), 7168),
                        opt.CspDemand(1, (2,), 3072, wrap=wrap, operation=1, begins=(0, 1)),
                    ),
                ),
            ),
        )
        return opt.solve_csp(spec)

    assert isinstance(run_case(False), opt.CspProvenInfeasible)
    assert isinstance(run_case(True), opt.CspProvenInfeasible)


def test_sibling_identical_loops_keep_distinct_inner_shift_lifetimes() -> None:
    """Sibling structurally identical `Each` loops get distinct `enclosing_ids` and lifetimes."""
    loop = mk_each(
        "Group",
        "groups",
        "g",
        (
            mk_run("p", "p", ("b",), position=(sc.Index(var="g"),), role=sc.OpRole.LOAD, tu=SUB),
            mk_run("c", "c", ("p",), position=(sc.Index(var="g"),), tu=MAIN),
        ),
    )
    vrf_p = ly.VrfTensor(
        name="p",
        scalar=mapping.Scalar.U8,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=mapping.Broadcast(size=3072),
    )
    sched = sc.ScheduleIr(
        family="sib_loops",
        chips=1,
        counts=(("Group", "groups", 4),),
        tensors=(dm_t("b", 4096), vrf_p, dm_t("c", 4096)),
        body=(mk_run("b", "before", tu=MAIN), loop, loop.model_copy(deep=True)),
    )
    sites, _, _ = pg.loops.collect_sites(
        sched.body, sched.counts, {t.name: t for t in sched.tensors}
    )
    assert len(sites) == 5
    assert sites[1].enclosing_ids == sites[2].enclosing_ids
    assert sites[3].enclosing_ids == sites[4].enclosing_ids
    assert sites[1].enclosing_ids != sites[3].enclosing_ids
    sites.sort(key=lambda st: (st.run.named, st.run.bind))

    vir = visa.VisaIr(
        "sib_loops",
        1,
        wk.Graph(
            (
                wk.Ve("before", 1 << 16, 1, MAIN),
                wk.Sram("p", 512 * 3072, 256, False, slice_bytes=3072, unit=SUB),
                wk.Ve("c", 1 << 16, 1, MAIN),
            ),
            (),
        ),
    )
    m = Machine()
    base_prog = pg.build(sched, vir, pg.Envelope((pg.AxisRange("Group", range(4, 5)),)), m)
    ops_in = tuple(
        replace(op, inner_shift=(sites[i].run.named == "p"))
        for i, op in enumerate(base_prog.parameters.operations)
    )
    chs_in = tuple(
        tuple(replace(ch, shift_max=1) for ch in row) if ops_in[i].inner_shift else row
        for i, row in enumerate(base_prog.parameters.choices)
    )
    params_in = replace(base_prog.parameters, operations=ops_in, choices=chs_in)
    vrf_cap = next(
        law
        for law in pg.emit.capacity_laws(params_in, sites, Compiler(), vir)
        if law.resource == pg.ResourceId.VRF
    )
    carried = sorted({d.begins for d in vrf_cap.demands if d.begins})
    assert carried == [(1, 3), (2, 4)]


def test_csp_inactive_begins_optional_interval_and_choice_requires_owner() -> None:
    """Inactive choice-conditioned spans do not force `end >= start`; `choice` needs `owner`."""
    with pytest.raises(ValueError, match="owner"):
        pg.law.Demand(begin=None, ends=(2,), amount=1, choice=0, operation=None, begins=(1,))
    with pytest.raises(ValueError, match="owner"):
        opt.CspDemand(begin=None, ends=(2,), amount=1, choice=0, operation=None, begins=(1,))

    for limit in (1, 10):
        spec = opt.CspSpec(
            num_ops=3,
            num_shapes=1,
            choice_shift_max=((0,), (0, 0), (0,)),
            shape_floors=(5,),
            durations=(
                opt.CspDuration("d0", 0, 0, ((0, 1),)),
                opt.CspDuration("d1", 1, 0, ((0, 1), (1, 1))),
                opt.CspDuration("d2", 2, 0, ((0, 1),)),
            ),
            precedences=(
                opt.CspPrecedence("p20", 2, 0, 0, shift_scope=opt.ShiftScope.NONE),
                opt.CspPrecedence("p01", 0, 1, 0, shift_scope=opt.ShiftScope.NONE),
            ),
            allowed=(opt.CspAllowed("force_c1", (1,), ((1,),)),),
            capacities=(
                opt.CspCapacity(
                    "opt_cap",
                    0,
                    limit,
                    (
                        opt.CspDemand(0, (0,), 1),
                        opt.CspDemand(None, (2,), 1, choice=0, operation=1, begins=(1,)),
                    ),
                ),
            ),
        )
        res = opt.solve_csp(spec)
        assert isinstance(res, opt.CspOptimal)
        assert res.shapes[0].ends[2] < res.shapes[0].starts[1]


def test_spacetime_preserves_standalone_index_eq_without_fallback() -> None:
    """Standalone `IndexEq` without matching post-loop fallback stays an ordinary `Branch`."""
    slot_br = sc.Branch(
        axis="G",
        threshold=2,
        reason=sc.SlotReason(slot=2),
        guard=sc.IndexEq(var="g", slot=2),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(),
    )
    sched_with_x = sc.ScheduleIr(
        family="standalone_ieq",
        chips=1,
        counts=(("G", "gs", 16),),
        tensors=(dm_t("x", 4096), dm_t("a", 4096)),
        body=(
            sc.Each(
                axis="G",
                tile=4,
                count="gs",
                var="g",
                carry="()",
                trip_offset=-1,
                body=(mk_run("x", "x", tu=MAIN), slot_br),
            ),
        ),
    )
    vir = visa.VisaIr(
        "standalone_ieq",
        1,
        wk.Graph((wk.Ve("x", 1 << 16, 1, MAIN), wk.Ve("a", 1 << 16, 1, MAIN)), ()),
    )
    rt = spacetime.to_schedule(sched_with_x, spacetime.from_schedule(sched_with_x))
    assert len(cost.expand(sched_with_x, vir, cost.Shape((("G", 4),))).events) == 0
    assert len(cost.expand(rt, vir, cost.Shape((("G", 4),))).events) == 0

    sched_no_x = sched_with_x.model_copy(
        update={
            "body": (
                sc.Each(
                    axis="G",
                    tile=4,
                    count="gs",
                    var="g",
                    carry="()",
                    trip_offset=-1,
                    body=(slot_br,),
                ),
            )
        }
    )
    rt_no_x = spacetime.to_schedule(sched_no_x, spacetime.from_schedule(sched_no_x))
    assert rt_no_x.body == sched_no_x.body


def test_trip_counts_active_domain_size_and_count_name_resolution() -> None:
    """`trip_counts` divides by active domain size and resolves both axis and count names."""
    br = sc.Branch(
        axis="G",
        threshold=2,
        reason=sc.SlotReason(slot=2),
        guard=sc.IndexEq(var="g", slot=2),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("b", "b", tu=MAIN),),
    )
    sched = sc.ScheduleIr(
        family="tc_domain",
        chips=1,
        counts=(("G", "gs", 16),),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(
            sc.Each(axis="G", tile=4, count="gs", var="g", carry="()", trip_offset=-1, body=(br,)),
        ),
    )
    tc = sched.trip_counts({"G": 16})
    assert tc["a"] == 1 and tc["b"] == 1

    br_dep = br.model_copy(
        update={
            "then_body": (mk_run("a", "a", axes=(("G", sc.IteratorKind.PARALLEL),), tu=MAIN),),
            "else_body": (mk_run("b", "b", axes=(("G", sc.IteratorKind.PARALLEL),), tu=MAIN),),
        }
    )
    sched_dep = sched.model_copy(
        update={
            "body": (
                sc.Each(
                    axis="G",
                    tile=4,
                    count="gs",
                    var="g",
                    carry="()",
                    trip_offset=-1,
                    body=(br_dep,),
                ),
            )
        }
    )
    assert sched_dep.trip_counts({"G": 16}) == {"a": 1, "b": 2}

    slot_sched = sc.ScheduleIr(
        family="tc_count_name",
        chips=1,
        counts=(("G", "gs", None),),
        tensors=(dm_t("s", 4096),),
        body=(
            sc.Each(
                axis="G",
                tile=4,
                count="gs",
                var="g",
                carry="()",
                body=(
                    sc.Branch(
                        axis="G",
                        threshold=2,
                        reason=sc.SlotReason(slot=2),
                        guard=sc.IndexEq(var="g", slot=2),
                        then_body=(mk_run("s", "slot_op", tu=MAIN),),
                        else_body=(),
                    ),
                ),
            ),
            sc.Branch(
                axis="G",
                threshold=2,
                reason=sc.SlotReason(slot=2),
                guard=sc.CountLe(axis="G", threshold=2, tile=4),
                then_body=(mk_run("s", "slot_op", tu=MAIN),),
                else_body=(),
            ),
        ),
    )
    assert slot_sched.trip_counts({"G": 16})["slot_op"] == 1
    assert slot_sched.trip_counts({"gs": 16})["slot_op"] == 1


def test_trips_for_respects_trip_offset_without_clamping_zero() -> None:
    """`trips_for` and `pg.build` compute `max(0, ceil(extent / tile) + trip_offset)`."""
    each = sc.Each(
        axis="G",
        tile=4,
        count="gs",
        var="g",
        carry="()",
        trip_offset=-1,
        body=(mk_run("a", "a", axes=(("G", sc.IteratorKind.PARALLEL),), tu=MAIN),),
    )
    assert pg.loops.trips_for(each, {"G": 16}, 4, 1) == 3
    assert pg.loops.trips_for(each, {"G": 4}, 4, 1) == 0
    sched = sc.ScheduleIr(
        family="off_trips",
        chips=1,
        counts=(("G", "gs", 16),),
        tensors=(dm_t("a", 4096),),
        body=(each,),
    )
    vir = visa.VisaIr("off_trips", 1, wk.Graph((wk.Ve("a", 1 << 18, 1, MAIN),), ()))
    prog = pg.build(sched, vir, pg.Envelope((pg.AxisRange("G", range(4, 5)),)), Machine())
    assert prog.parameters.choices[0][0].costs[0].duration.upper == Duration.ZERO


def test_count_le_rejects_negative_threshold_and_render_never_inverts() -> None:
    """Negative `CountLe`/`Branch` thresholds are rejected and never invert in `render`."""
    with pytest.raises(ValidationError):
        sc.CountLe(axis="G", threshold=-1, tile=4, trip_offset=-2)
    with pytest.raises(ValidationError):
        sc.Branch(axis="G", threshold=-1, reason=sc.SlotReason(slot=0), then_body=(), else_body=())
    bad_g = sc.CountLe.model_construct(
        kind="CountLe", axis="G", threshold=-1, tile=4, trip_offset=-2
    )
    bad_b = sc.Branch.model_construct(
        kind="Branch",
        axis="G",
        threshold=0,
        reason=sc.SlotReason(slot=0),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("b", "b", tu=MAIN),),
        guard=bad_g,
    )
    sched = sc.ScheduleIr.model_construct(
        family="neg_guard",
        chips=1,
        counts=(sc.CountDecl("G", "gs", 16),),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(bad_b,),
    )
    rendered = sc.unquote(sched)
    assert "gs," not in rendered and "let b" in rendered


def test_visa_sibling_outer_for_loops_normalize_per_item_across_expand_floor_build(
    tmp_path: Path,
) -> None:
    """Two sibling `For(0..5)` loops normalize per-item (`5`), matching expand, floor, and build."""
    in_el = {"Broadcast": {"size": 4096}}
    dram_shape = {"region": "Dram", "mappings": {"InSlice": in_el}}
    sram_shape = {"region": "Sram", "mappings": {"InSlice": in_el}}
    dma_stmt = {
        "metadata": {"origin": "dma"},
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {
                        "input_buffer_type": "Dram",
                        "output_buffer_type": "Sram",
                        "input_shape": dram_shape,
                        "input_element_type": "Int8",
                        "output_shape": sram_shape,
                        "output_element_type": "Int8",
                    },
                    "output": {"Fresh": 1},
                }
            }
        },
    }
    loop_for = {
        "kind": {
            "For": {
                "begin": {"Const": {"Int": {"U64": 0}}},
                "end": {"Const": {"Int": {"U64": 5}}},
                "extent": None,
                "inner": [dma_stmt],
            }
        }
    }
    path = tmp_path / "sib_for.visa.json"
    path.write_text(
        json.dumps({"functions": {"entry": {"body": [loop_for, loop_for]}}}), encoding="utf-8"
    )
    vir = visa.load(path)
    assert isinstance(vir, Ok)
    v = vir.value
    assert v.item_outer_trips == (5, 5)
    sched = sc.ScheduleIr(
        family="sib_for",
        chips=1,
        counts=(("Layer", "layers", 5),),
        tensors=(dm_t("dma", 4096),),
        body=(mk_each("Layer", "layers", "l", (mk_run("dma", "dma", role=sc.OpRole.LOAD),)),),
    )
    m = Machine()
    ev = cost.expand(sched, v, cost.Shape((("Layer", 5),)))
    assert sum(e.item.bytes_count for e in ev.events if isinstance(e.item, wk.Hbm)) == 40960
    fl_all = cost.floor(sched, v, cost.Shape((("Layer", 5),)), m, single_period=False)
    assert abs(fl_all.duration.microseconds - (40960 / m.chip.hbm.peak) * 1e6) < 1e-6
    prog = pg.build(sched, v, pg.Envelope((pg.AxisRange("Layer", range(5, 6)),)), m)
    expected_1l = (
        cost.duration(
            wk.Hbm("dma", 4096, 256, READ, wk.Engine.TDMA), MemoryContention.UNCONTENDED, m
        )
        * 2
    )
    assert prog.parameters.choices[0][0].costs[0].duration == expected_1l


def test_branch_levels_tracks_active_index_eq_domain() -> None:
    """`branch_levels` counts only active iterations entering nested `IndexEq` arms."""
    inner = sc.Branch(
        axis="G",
        threshold=2,
        reason=sc.SlotReason(slot=2),
        guard=sc.IndexEq(var="g", slot=2),
        then_body=(),
        else_body=(),
    )
    outer = sc.Branch(
        axis="G",
        threshold=2,
        reason=sc.SlotReason(slot=2),
        guard=sc.IndexEq(var="g", slot=2),
        then_body=(inner,),
        else_body=(),
    )
    sched = sc.ScheduleIr(
        family="br_levels",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(),
        body=(mk_each("G", "gs", "g", (outer,)),),
    )
    assert branch_levels(sched, cost.Shape((("G", 4),))) == 5


def test_visa_branch_merges_dm_lives_per_origin_and_rngd_compiler_forbids_ppn_carry(
    tmp_path: Path,
) -> None:
    """`walk_branch` preserves `dm_lives` across all arms and `Compiler.rngd()` enforces PPNs."""
    m, c = Machine(), Compiler.rngd()
    assert c.enforce_ppn and not Compiler.ideal().enforce_ppn

    def sram_shape(slice_bytes: int) -> dict[str, object]:
        return {
            "region": "Sram",
            "mappings": {
                "Cluster": {"Broadcast": {"size": 2}},
                "Slice": {"Broadcast": {"size": 256}},
                "InSlice": {"Broadcast": {"size": slice_bytes}},
            },
        }

    def sram_decl(orig: str, var: int, slice_bytes: int) -> dict[str, object]:
        return {
            "metadata": {"origin": orig},
            "kind": {
                "Decl": {
                    "var": var,
                    "shape": sram_shape(slice_bytes),
                    "element_type": "Int8",
                }
            },
        }

    def sram_dma(orig: str, var: int, slice_bytes: int) -> dict[str, object]:
        sh = sram_shape(slice_bytes)
        dram_sh = {"region": "Dram", "mappings": sh["mappings"]}
        return {
            "metadata": {"origin": orig},
            "kind": {
                "TensorOp": {
                    "Dma": {
                        "args": {
                            "input_buffer_type": "Dram",
                            "output_buffer_type": "Sram",
                            "input_shape": dram_sh,
                            "input_element_type": "Int8",
                            "output_shape": sh,
                            "output_element_type": "Int8",
                        },
                        "output": {"Fresh": var},
                    }
                }
            },
        }

    def arm_stmts(heavy: str, wt: str, base_v: int) -> list[dict[str, object]]:
        out = [sram_dma(wt, base_v, 32768)]
        for k in range(15):
            out.append(sram_decl(heavy, base_v + 1 + k, 32768))
        out.append(sram_decl(heavy, base_v + 16, 16384))
        out.append(
            {
                "metadata": {"origin": heavy},
                "kind": {
                    "TensorOp": {
                        "Elementwise": {
                            "inputs": [base_v + 1 + k for k in range(16)],
                            "output": {"Fresh": base_v + 17},
                        }
                    }
                },
            }
        )
        return out

    doc = {
        "functions": {
            "entry": {
                "body": [
                    {
                        "kind": {
                            "Branch": {
                                "then_branch": arm_stmts("heavy_a", "wt_a", 10),
                                "else_branch": arm_stmts("heavy_b", "wt_b", 100),
                            }
                        }
                    }
                ]
            }
        }
    }
    path = tmp_path / "branch_dm.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    assert {"heavy_a", "wt_a", "heavy_b", "wt_b"} <= {lv.origin for lv in vir.dm_lives}
    assert vir.origin_peak_dm["heavy_a"] == (15 * 16 + 8) << 20
    assert vir.origin_peak_dm["heavy_b"] == (15 * 16 + 8) << 20
    tgt = pg.Target(m, c)
    env = pg.Envelope((pg.AxisRange("Layer", range(2, 3)),))
    for heavy, wt in (("heavy_a", "wt_a"), ("heavy_b", "wt_b")):
        sched = sc.ScheduleIr(
            family=f"ppn_{heavy}",
            chips=1,
            counts=(("Layer", "layers", 2),),
            tensors=(dm_t(wt, 16 << 20), hbm_t(heavy, 4096)),
            body=(
                mk_each(
                    "Layer",
                    "layers",
                    "l",
                    (
                        mk_run(wt, wt, position=(sc.Index(var="l"),), role=sc.OpRole.LOAD),
                        mk_run(heavy, heavy, (wt,), position=(sc.Index(var="l"),), tu=MAIN),
                    ),
                ),
            ),
        )
        res = search.solve(sched, vir, env, tgt, BUDGET)
        assert isinstance(res, search.ProvenInfeasible)


def test_partition_fallback_uses_consistent_floor_schedule_for_verify() -> None:
    """`partition_region` fallback with `corner_targets=()` matches `verify` `floor_schedule`."""
    m = Machine()
    br = sc.Branch(
        axis="Row",
        threshold=16,
        reason=sc.CrossoverReason(low_label="Row<=16", high_label="Row>16"),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("b", "b", tu=MAIN),),
    )
    sched = sc.ScheduleIr(
        family="part_floor_sync",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(br,),
    )
    vir = visa.VisaIr(
        "part_floor_sync",
        1,
        wk.Graph((wk.Ve("a", 1 << 16, 1, MAIN), wk.Ve("b", 8 << 20, 1, MAIN)), ()),
    )
    env = pg.Envelope((pg.AxisRange("Row", range(1, 65)),))
    q = part.RegionQuery(env, pg.Target(m), BUDGET, floor_schedule=sched)
    regs = part.partition_region(sched, vir, q, depth=0)
    assert isinstance(regs, tuple) and len(regs) == 2
    assert all(r.corner_targets == () for r in regs)
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)


def test_realize_rejects_duplicate_nested_each_and_count_change() -> None:
    """`verify()` rejects duplicate nested `Each` (`4 -> 16` trips) and changed `count`."""
    m = Machine()
    r_a = mk_run("a", "a", position=(sc.Index(var="g"),), tu=MAIN)
    sched = sc.ScheduleIr(
        family="dup_each",
        chips=1,
        counts=(("G", "gs", 4), ("G", "gs2", 4)),
        tensors=(dm_t("a", 4096),),
        body=(mk_each("G", "gs", "g", (r_a,)),),
    )
    vir = visa.VisaIr("dup_each", 1, wk.Graph((wk.Ve("a", 1 << 16, 1, MAIN),), ()))
    env = pg.Envelope((pg.AxisRange("G", range(4, 5)),))
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    em_e = out.schedule.body[0]
    assert isinstance(em_e, sc.Each)
    dup_e = em_e.model_copy(update={"var": "h", "body": (em_e,)})
    dup_sched = out.schedule.model_copy(update={"body": (dup_e,)})
    assert sched.trip_counts({"G": 4})["a"] == 4 and dup_sched.trip_counts({"G": 4})["a"] == 16
    dup_res = search.certify(replace(out, schedule=dup_sched), sched, vir, env, m)
    assert isinstance(dup_res, Err) and dup_res.error.site.startswith("realization.")
    bad_cnt = out.schedule.model_copy(update={"body": (em_e.model_copy(update={"count": "gs2"}),)})
    cnt_res = search.certify(replace(out, schedule=bad_cnt), sched, vir, env, m)
    assert isinstance(cnt_res, Err) and cnt_res.error.site.startswith("realization.")


def test_canonical_at_slot_solve_and_rejects_dropped_fallback() -> None:
    """`solve(slotted)` succeeds and `check_realization` rejects a dropped `At(k)` fallback."""
    m = Machine()
    r_work = mk_run("y", "work", position=(sc.Index(var="g"),), tu=MAIN)
    r_slot = mk_run("w", "slot_op", position=(sc.Index(var="g"),), dma=sc.Dma.TENSOR)
    base = sc.ScheduleIr(
        family="slotted_fb",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(dm_t("y", 4096), dm_t("w", 4096)),
        body=(mk_each("G", "gs", "g", (r_work, r_slot)),),
    )
    orig = spacetime.from_schedule(base)
    slot_seq = spacetime.pack_sequence(
        (mapping.At(index=0), mapping.At(index=2), mapping.At(index=0))
    )
    slotted = spacetime.to_schedule(
        base, (orig[0], spacetime.ScheduleMapping(slot_seq, orig[1].tensor))
    )
    assert len(slotted.body) == 2
    vir = visa.VisaIr(
        "slotted_fb", 1, wk.Graph((wk.Ve("work", 1 << 16, 1, MAIN), mk_hbm("slot_op", 4096)), ())
    )
    env = pg.Envelope((pg.AxisRange("G", range(1, 5)),))
    out = search.solve(slotted, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, slotted, vir, env, m), Ok)
    prog2 = pg.build(slotted, vir, env, m)
    regs = part.single_regime(slotted, vir, part.RegionQuery(env, pg.Target(m), BUDGET))
    assert isinstance(regs, tuple) and len(regs) == 1
    emitted, assign, drv = regs[0].schedule, regs[0].assignment, regs[0].derivation
    assert len(emitted.body) == 2
    assert check_realization(prog2, assign, emitted, source=slotted, derivation=drv).items == ()
    bad = emitted.model_copy(update={"body": emitted.body[:1]})
    viols = check_realization(prog2, assign, bad, source=slotted, derivation=drv)
    assert any(v.site.startswith("realization.") for v in viols.items)


def test_visa_branch_keeps_high_ppn_arm_and_phi_propagates_to_both_arms(tmp_path: Path) -> None:
    """`walk_branch` preserves high-PPN arms and propagates `phi` return uses to both arms."""
    m, c = Machine(), Compiler.rngd()

    def sram_decl(orig: str, var: int, slice_bytes: int) -> dict[str, object]:
        return {
            "metadata": {"origin": orig},
            "kind": {
                "Decl": {
                    "var": var,
                    "shape": {
                        "region": "Sram",
                        "mappings": {
                            "Cluster": {"Broadcast": {"size": 2}},
                            "Slice": {"Broadcast": {"size": 256}},
                            "InSlice": {"Broadcast": {"size": slice_bytes}},
                        },
                    },
                    "element_type": "Int8",
                }
            },
        }

    else_stmts: list[dict[str, object]] = [sram_decl("z", 100 + k, 256) for k in range(33)]
    else_stmts.append(
        {
            "metadata": {"origin": "z"},
            "kind": {
                "TensorOp": {
                    "Elementwise": {
                        "inputs": [100 + k for k in range(33)],
                        "output": {"Fresh": 200},
                    }
                }
            },
        }
    )
    doc_ppn = {
        "functions": {
            "entry": {
                "body": [
                    {
                        "kind": {
                            "Branch": {
                                "then_branch": [sram_decl("z", 10, 32768)],
                                "else_branch": else_stmts,
                            }
                        }
                    }
                ]
            }
        }
    }
    p1 = tmp_path / "ppn_arm.visa.json"
    p1.write_text(json.dumps(doc_ppn), encoding="utf-8")
    res1 = visa.load(p1)
    assert isinstance(res1, Ok)
    vir1 = res1.value
    assert vir1.origin_peak_dm["z"] == 16 << 20
    ctx = pr.OpContext(
        "z", "z", (wk.Ve("z", 1 << 16, 1, MAIN),), (), frozenset(), False, False, False,
        False, True, False, False, 1, None, vir1, m, c,
    )  # fmt: skip
    hbm_c = pr.ChoiceConfig(MemoryContention.UNCONTENDED, wk.MemorySpace.HBM, False, 1)
    tm0 = pr.TileMetrics(0, 0, 1.0, 1.0, 1, 1, 1, 0, 0, 1.0, 1.0, 1.0)
    assert pr.price_shape(ctx, tm0, hbm_c, None).scratch_ppn == 33

    doc_phi = {
        "functions": {
            "entry": {
                "body": [
                    {
                        "kind": {
                            "Branch": {
                                "then_branch": [sram_decl("a", 1, 1024)],
                                "else_branch": [sram_decl("b", 2, 1024)],
                                "phi_functions": [{"lhs": 3, "rhs1": 1, "rhs2": 2}],
                            }
                        }
                    },
                    {"kind": {"Return": {"values": [3]}}},
                ]
            }
        }
    }
    p2 = tmp_path / "phi_both.visa.json"
    p2.write_text(json.dumps(doc_phi), encoding="utf-8")
    res2 = visa.load(p2)
    assert isinstance(res2, Ok)
    a_lives = [lv for lv in res2.value.dm_lives if lv.origin == "a"]
    b_lives = [lv for lv in res2.value.dm_lives if lv.origin == "b"]
    assert a_lives and b_lives
    assert all("__return__" in lv.use_origins for lv in (*a_lives, *b_lives))
    assert a_lives[0].last_use_stmt < b_lives[0].def_stmt
    assert res2.value.origin_output_dm["a"] == 512 << 10
    assert DmLive.sweep_peak(res2.value.dm_lives) == 512 << 10


def test_multi_count_same_axis_slot_fallback_binds_exact_count() -> None:
    """`CountLe.count` binds `g1` fallback even when same-axis `g2` is also declared."""
    m = Machine()
    r1 = mk_run("y1", "op1", position=(sc.Index(var="i"),), tu=MAIN)
    rs = mk_run("ws", "slot_op", position=(sc.Index(var="i"),), dma=sc.Dma.TENSOR)
    r2 = mk_run("y2", "op2", position=(sc.Index(var="j"),), tu=MAIN)
    sched = sc.ScheduleIr(
        family="multi_cnt",
        chips=1,
        counts=(("G", "g1", 4), ("G", "g2", 4)),
        tensors=(dm_t("y1", 4096), dm_t("ws", 4096), dm_t("y2", 4096)),
        body=(mk_each("G", "g1", "i", (r1, rs)), mk_each("G", "g2", "j", (r2,))),
    )
    orig = spacetime.from_schedule(sched)
    slot_seq = spacetime.pack_sequence(
        (mapping.At(index=0), mapping.At(index=2), mapping.At(index=0))
    )
    lowered = spacetime.to_schedule(
        sched, (orig[0], spacetime.ScheduleMapping(slot_seq, orig[1].tensor), orig[2])
    )
    fb = lowered.body[1]
    assert isinstance(fb, sc.Branch)
    assert fb.effective_guard == sc.CountLe(axis="G", threshold=2, count="g1")
    code = sc.unquote(lowered)
    assert "scope.branch(\n        g1," in code
    assert lowered.trip_counts({"g1": 1, "g2": 4})["slot_op"] == 1
    assert lowered.trip_counts({"g1": 4, "g2": 1})["slot_op"] == 1
    vir = visa.VisaIr(
        "multi_cnt",
        1,
        wk.Graph(
            (wk.Ve("op1", 1024, 1, MAIN), mk_hbm("slot_op", 4096), wk.Ve("op2", 1024, 1, MAIN)), ()
        ),
    )
    for g1, g2 in ((1, 4), (4, 1)):
        sh = cost.Shape((("g1", g1), ("g2", g2)))
        ev = cost.expand(lowered, vir, sh)
        assert sum(1 for e in ev.events if e.origin == "slot_op") == 1
        assert cost.floor(lowered, vir, sh, m).duration.microseconds == pytest.approx(
            (4096 / m.chip.hbm.peak) * 1e6, rel=1e-6
        )


def test_zero_trip_untiled_outer_each_with_negative_trip_offset() -> None:
    """Untiled outer `Each(G, trip_offset=-1)` at `G=1` yields zero trips and zero duration."""
    m = Machine()
    r_a = mk_run("a", "a", position=(sc.Index(var="g"),), tu=MAIN)
    sched = sc.ScheduleIr(
        family="zero_trip",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(dm_t("a", 4096),),
        body=(mk_each("G", "gs", "g", (r_a,), trip_offset=-1),),
    )
    vir = visa.VisaIr("zero_trip", 1, wk.Graph((mk_hbm("a", 16384),), ()))
    assert sched.trip_counts({"G": 1}, single_period=True) == {}
    fl1 = cost.floor(sched, vir, cost.Shape((("G", 1),)), m, single_period=True)
    assert fl1.duration.microseconds == 0.0
    prog1 = pg.build(sched, vir, pg.Envelope((pg.AxisRange("G", range(1, 2)),)), m)
    assert all(ch.costs[0].duration.upper.microseconds == 0.0 for ch in prog1.parameters.choices[0])
    assert sched.trip_counts({"G": 2}, single_period=True) == {"a": 1}
    prog2 = pg.build(sched, vir, pg.Envelope((pg.AxisRange("G", range(2, 3)),)), m)
    assert all(ch.costs[0].duration.upper.microseconds > 0.0 for ch in prog2.parameters.choices[0])


def test_apply_interchange_preserves_trip_offset_on_swapped_axis() -> None:
    """`apply_interchange` moves `trip_offset` with its axis so execution count stays exact."""
    r_a = mk_run(
        "a", "a", position=(sc.Index(var="ia"), sc.Index(var="ib")),
        axes=(("A", sc.IteratorKind.PARALLEL), ("B", sc.IteratorKind.PARALLEL)), tu=MAIN,
    )  # fmt: skip
    inner = mk_each("B", "bs", "ib", (r_a,))
    outer = mk_each("A", "as_", "ia", (inner,), trip_offset=-1)
    sched = sc.ScheduleIr(
        family="swap_off",
        chips=1,
        counts=(("A", "as_", 2), ("B", "bs", 5)),
        tensors=(dm_t("a", 4096),),
        body=(outer,),
    )
    swapped = spacetime.apply_interchange(sched, (pg.AxisSwap("A", "B"),))
    assert swapped is not None
    assert sched.trip_counts({"A": 2, "B": 5})["a"] == 5
    assert swapped.trip_counts({"A": 2, "B": 5})["a"] == 5
    e_out = swapped.body[0]
    assert isinstance(e_out, sc.Each) and e_out.axis == "B" and e_out.trip_offset == 0
    e_in = e_out.body[0]
    assert isinstance(e_in, sc.Each) and e_in.axis == "A" and e_in.trip_offset == -1


def test_floor_normalizes_outer_trips_only_for_in_outer_occurrences() -> None:
    """Same origin outside and inside `Each(G=5)` matches `expand` (`40,960 B`)."""
    m = Machine()
    r_out = mk_run("a0", "a", dma=sc.Dma.TENSOR)
    r_in = mk_run("a1", "a", position=(sc.Index(var="g"),), dma=sc.Dma.TENSOR)
    sched = sc.ScheduleIr(
        family="in_out",
        chips=1,
        counts=(("G", "gs", 5),),
        tensors=(dm_t("a0", 4096), dm_t("a1", 4096)),
        body=(r_out, mk_each("G", "gs", "g", (r_in,))),
    )
    vir = visa.VisaIr("in_out", 1, wk.Graph((mk_hbm("a", 20480),), ()), item_outer_trips=(5,))
    sh = cost.Shape((("G", 5),))
    ev = cost.expand(sched, vir, sh)
    exp_bytes = sum(e.item.bytes_count for e in ev.events if isinstance(e.item, wk.Hbm))
    assert exp_bytes == 40960
    fl = cost.floor(sched, vir, sh, m)
    assert fl.duration.microseconds == pytest.approx((40960 / m.chip.hbm.peak) * 1e6, rel=1e-6)


def test_sweep_context_and_sub_targets_preserve_original_floor_schedule() -> None:
    """`SweepContext.build_at` and `sub_targets` carry original `floor_schedule`, not `pruned`."""
    m = Machine()
    br = sc.Branch(
        axis="G",
        threshold=1,
        reason=sc.CrossoverReason(low_label="G<=1", high_label="G>1"),
        then_body=(mk_run("a", "a", dma=sc.Dma.TENSOR),),
        else_body=(mk_run("b", "b", dma=sc.Dma.TENSOR),),
    )
    orig = sc.ScheduleIr(
        family="sweep_fl",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(dm_t("a", 4096), dm_t("b", 8192)),
        body=(br,),
    )
    vir = visa.VisaIr("sweep_fl", 1, wk.Graph((mk_hbm("a", 4096), mk_hbm("b", 8192)), ()))
    env = pg.Envelope((pg.AxisRange("G", range(2, 5)),))
    pruned = pg.loops.prune_branches(orig, env)
    ctx = part_sweep.SweepContext(pruned, vir, env, pg.Target(m), 0, floor_schedule=orig)
    assert ctx.build_at(pruned, 1).objective.shape_floors[0][1] == cost.floor(
        orig, vir, cost.Shape((("G", 1),)), m, single_period=True
    )
    full_env = pg.Envelope((pg.AxisRange("G", range(1, 5)),))
    ctx_full = part_sweep.SweepContext(pruned, vir, full_env, pg.Target(m), 0, floor_schedule=orig)
    got_ct = part.sub_targets(ctx_full, (1, 4), (), BUDGET, known_side=part.Side.UPPER)
    assert got_ct and got_ct[0][0] == cost.Shape((("G", 1),))
    out = search.solve(orig, vir, full_env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, orig, vir, full_env, m), Ok)


def test_warmstart_runs_zero_shift_probe_even_when_choices_unchanged() -> None:
    """`add_warmstart_hint` probes `shift=0` whenever the initial probe had nonzero shift."""
    spec = opt.CspSpec(
        num_ops=1,
        num_shapes=1,
        choice_shift_max=((1,),),
        shape_floors=(10,),
        durations=(opt.CspDuration("d0", 0, 0, ((0, 10),)),),
        inner_shift_ops=frozenset({0}),
        hint_choices=(0,),
        budget_seconds=1.0,
    )
    model = cp_model.CpModel()
    mv = build_vars(model, spec)
    add_rules(model, spec, mv)
    model.add(mv.shifts[0] == 0)
    z = model.new_int_var(0, 1000, "z")
    add_warmstart_hint(model, spec, mv, z, [10])
    hints = dict(zip(model.proto.solution_hint.vars, model.proto.solution_hint.values, strict=True))
    assert hints[mv.shifts[0].index] == 0


def test_realize_rejects_duplicate_sibling_each_and_bogus_shifted_trip_offset() -> None:
    """`verify()` rejects duplicate sibling `Each` `(e, e)` and forged `trip_offset=-99`."""
    m = Machine()
    r_a = mk_run("a", "a", position=(sc.Index(var="g"),), tu=MAIN)
    sched = sc.ScheduleIr(
        family="sib_dup",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(dm_t("a", 4096),),
        body=(mk_each("G", "gs", "g", (r_a,)),),
    )
    vir = visa.VisaIr("sib_dup", 1, wk.Graph((wk.Ve("a", 1 << 16, 1, MAIN),), ()))
    env = pg.Envelope((pg.AxisRange("G", range(4, 5)),))
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    em_e = out.schedule.body[0]
    assert isinstance(em_e, sc.Each)
    bad_sib = out.schedule.model_copy(update={"body": (em_e, em_e)})
    assert bad_sib.trip_counts({"G": 4})["a"] == 8
    sib_res = search.certify(replace(out, schedule=bad_sib), sched, vir, env, m)
    assert isinstance(sib_res, Err) and sib_res.error.site.startswith("realization.")

    r_ld = mk_run("x_dm", "ld_x", ("x_h",), position=(sc.Index(var="b"),), dma=sc.Dma.TENSOR)
    r_mm = mk_run("qk_dm", "qkv", ("x_dm",), position=(sc.Index(var="b"),), tu=MAIN)
    r_ve = mk_run("y_dm", "norm", ("qk_dm",), position=(sc.Index(var="b"),), tu=SUB)
    sh_sched = sc.ScheduleIr(
        family="bad_off",
        chips=1,
        counts=(("Batch", "batches", 8),),
        tensors=(hbm_t("x_h", 4096), dm_t("x_dm", 4096), dm_t("qk_dm", 4096), dm_t("y_dm", 4096)),
        body=(
            mk_each(
                "Batch", "batches", "b", (r_ld, r_mm, r_ve),
                carry="()", init="()", bind="o", result="y_dm",
            ),
        ),
    )  # fmt: skip
    sh_vir = visa.VisaIr(
        "bad_off",
        1,
        wk.Graph(
            (
                mk_hbm("ld_x", 4 << 20),
                wk.Dpe("qkv", 4 * 10**9, mapping.Scalar.BF16, MAIN),
                wk.Ve("norm", 8 * 10**6, 1, SUB),
            ),
            (),
        ),
    )
    sh_out = search.solve(sh_sched, sh_vir, pg.Envelope(()), m, BUDGET)
    assert isinstance(sh_out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(sh_out, sh_sched, sh_vir, pg.Envelope(()), m), Ok)
    tampered_body = tuple(
        s.model_copy(update={"trip_offset": -99}) if isinstance(s, sc.Each) else s
        for s in sh_out.schedule.body
    )
    bad_off = sh_out.schedule.model_copy(update={"body": tampered_body})
    assert bad_off.trip_counts({"Batch": 8}).get("ld_x", 0) == 1
    off_res = search.certify(
        replace(sh_out, schedule=bad_off), sh_sched, sh_vir, pg.Envelope(()), m
    )
    assert isinstance(off_res, Err) and off_res.error.site.startswith("realization.")
    neg1_body = tuple(
        s.model_copy(update={"trip_offset": -1}) if isinstance(s, sc.Each) else s
        for s in sh_out.schedule.body
    )
    neg1_off = sh_out.schedule.model_copy(update={"body": neg1_body})
    neg1_res = search.certify(
        replace(sh_out, schedule=neg1_off), sh_sched, sh_vir, pg.Envelope(()), m
    )
    assert isinstance(neg1_res, Err) and neg1_res.error.site.startswith("realization.")


def test_multi_count_slot_none_guard_nested_roundtrip_and_scale_fold() -> None:
    """Multi-count `G` rejects `count=None` fallback, round-trips nested `Each`, scales `g1`."""
    m = Machine()
    r1 = mk_run("y1", "op1", position=(sc.Index(var="i"),), tu=MAIN)
    rs = mk_run("ws", "slot_op", position=(sc.Index(var="i"),), dma=sc.Dma.TENSOR)
    r2 = mk_run("y2", "op2", position=(sc.Index(var="j"),), tu=MAIN)
    sched = sc.ScheduleIr(
        family="mc_slot_none",
        chips=1,
        counts=(("G", "g1", 4), ("G", "g2", 4)),
        tensors=(dm_t("y1", 4096), dm_t("ws", 4096), dm_t("y2", 4096)),
        body=(mk_each("G", "g1", "i", (r1, rs)), mk_each("G", "g2", "j", (r2,))),
    )
    orig = spacetime.from_schedule(sched)
    slot_seq = spacetime.pack_sequence(
        (mapping.At(index=0), mapping.At(index=2), mapping.At(index=0))
    )
    lowered = spacetime.to_schedule(
        sched, (orig[0], spacetime.ScheduleMapping(slot_seq, orig[1].tensor), orig[2])
    )
    fb = lowered.body[1]
    assert isinstance(fb, sc.Branch)
    bad_fb = fb.model_copy(update={"guard": sc.CountLe(axis="G", threshold=2, count=None)})
    bad_sched = lowered.model_copy(update={"body": (lowered.body[0], bad_fb, lowered.body[2])})
    assert bad_sched.trip_counts({"g1": 1, "g2": 4}).get("slot_op", 0) == 0
    vir = visa.VisaIr(
        "mc_slot_none",
        1,
        wk.Graph(
            (wk.Ve("op1", 1024, 1, MAIN), mk_hbm("slot_op", 4096), wk.Ve("op2", 1024, 1, MAIN)), ()
        ),
    )
    env = pg.Envelope((pg.AxisRange("G", range(1, 5)),))
    prog = pg.build(lowered, vir, env, m)
    regs = part.single_regime(lowered, vir, part.RegionQuery(env, pg.Target(m), BUDGET))
    assert isinstance(regs, tuple) and len(regs) == 1
    emitted, assign, drv = regs[0].schedule, regs[0].assignment, regs[0].derivation
    em_fb = emitted.body[1]
    assert isinstance(em_fb, sc.Branch)
    bad_em = emitted.model_copy(
        update={
            "body": (
                emitted.body[0],
                em_fb.model_copy(update={"guard": sc.CountLe(axis="G", threshold=2, count=None)}),
                emitted.body[2],
            )
        }
    )
    assert check_realization(prog, assign, emitted, source=lowered, derivation=drv).items == ()
    viols = check_realization(prog, assign, bad_em, source=lowered, derivation=drv)
    assert any(v.site.startswith("realization.") for v in viols.items)

    r_nest = mk_run("y2", "op2", position=(sc.Index(var="i"), sc.Index(var="j")), tu=MAIN)
    nested_s = sc.ScheduleIr(
        family="nest_same_axis",
        chips=1,
        counts=(("G", "g1", 4), ("G", "g2", 4)),
        tensors=(dm_t("y2", 4096),),
        body=(mk_each("G", "g1", "i", (mk_each("G", "g2", "j", (r_nest,)),)),),
    )
    rt = spacetime.to_schedule(nested_s, spacetime.from_schedule(nested_s))
    outer_e = rt.body[0]
    assert isinstance(outer_e, sc.Each) and outer_e.count == "g1"
    inner_e = outer_e.body[0]
    assert isinstance(inner_e, sc.Each) and inner_e.count == "g2"
    assert rt.trip_counts({"g1": 1, "g2": 4})["op2"] == 4

    ax_g = (("G", sc.IteratorKind.PARALLEL),)
    r_f1 = mk_run("y1", "op1", position=(sc.Index(var="i"),), axes=ax_g, tu=MAIN)
    r_f2 = mk_run("y2", "op2", position=(sc.Index(var="j"),), axes=ax_g, tu=MAIN)
    sf_sched = sc.ScheduleIr(
        family="sf_multi",
        chips=1,
        counts=(("G", "g1", 64), ("G", "g2", 64)),
        tensors=(dm_t("y1", 4096), dm_t("y2", 4096)),
        body=(
            mk_each("G", "g1", "i", (r_f1,)).model_copy(update={"tile": 64}),
            mk_each("G", "g2", "j", (r_f2,)).model_copy(update={"tile": 64}),
        ),
    )
    fold = ScaleFold.build(sf_sched, {"g1": 1, "g2": 64}, 8)
    assert fold.factor("op1") == pytest.approx(1 / 8)
    assert fold.factor("op2") == pytest.approx(1.0)


def test_cover_and_partition_reject_mismatched_branch_guard_count() -> None:
    """`verify_cover` and `partition_region` reject `CountLe(axis='G', count='hs')`."""
    m = Machine()
    br = sc.Branch(
        axis="G",
        threshold=2,
        reason=sc.CrossoverReason(low_label="lo", high_label="hi"),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("b", "b", tu=MAIN),),
    )
    sched = sc.ScheduleIr(
        family="cover_cnt_mis",
        chips=1,
        counts=(("G", "gs", 4), ("H", "hs", 4)),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(br,),
    )
    vir = visa.VisaIr(
        "cover_cnt_mis",
        1,
        wk.Graph((wk.Ve("a", 1 << 16, 1, MAIN), wk.Ve("b", 1 << 16, 1, MAIN)), ()),
    )
    env = pg.Envelope((pg.AxisRange("G", range(1, 5)), pg.AxisRange("H", range(1, 5))))
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    em_br = out.schedule.body[0]
    assert isinstance(em_br, sc.Branch)
    bad_gd = sc.CountLe(axis="G", threshold=2, count="hs")
    bad_br = em_br.model_copy(update={"guard": bad_gd})
    bad_out = replace(out, schedule=out.schedule.model_copy(update={"body": (bad_br,)}))
    res = search.certify(bad_out, sched, vir, env, m)
    assert isinstance(res, Err) and res.error.site == "branch.G"

    bad_in = sched.model_copy(update={"body": (br.model_copy(update={"guard": bad_gd}),)})
    q = part.RegionQuery(env, pg.Target(m), BUDGET, floor_schedule=bad_in)
    assert isinstance(part.partition_region(bad_in, vir, q, depth=2), ModelInvalid)


def test_visa_post_join_phi_coexists_with_post_join_same_origin_dm(tmp_path: Path) -> None:
    """Post-join `phi` coexists with post-join DM (`32 MiB`/`4` PPN) without solo double-count."""
    m, c = Machine(), Compiler.rngd()

    def sram_decl(orig: str, var: int, slice_bytes: int) -> dict[str, object]:
        return {
            "metadata": {"origin": orig},
            "kind": {
                "Decl": {
                    "var": var,
                    "shape": {
                        "region": "Sram",
                        "mappings": {
                            "Cluster": {"Broadcast": {"size": 2}},
                            "Slice": {"Broadcast": {"size": 256}},
                            "InSlice": {"Broadcast": {"size": slice_bytes}},
                        },
                    },
                    "element_type": "Int8",
                }
            },
        }

    br_node = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("a", 1, 32768)],
                "else_branch": [sram_decl("b", 2, 1024)],
                "phi_functions": [{"lhs": 3, "rhs1": 1, "rhs2": 2}],
            }
        }
    }
    doc_solo = {"functions": {"entry": {"body": [br_node, {"kind": {"Return": {"values": [3]}}}]}}}
    p_solo = tmp_path / "phi_solo.visa.json"
    p_solo.write_text(json.dumps(doc_solo), encoding="utf-8")
    r_solo = visa.load(p_solo)
    assert isinstance(r_solo, Ok)
    assert r_solo.value.origin_output_dm["a"] == 16 << 20
    assert DmLive.sweep_peak(r_solo.value.dm_lives) == 16 << 20

    doc_co = {
        "functions": {
            "entry": {
                "body": [
                    br_node,
                    sram_decl("a", 4, 32768),
                    {"kind": {"Return": {"values": [3, 4]}}},
                ]
            }
        }
    }
    p_co = tmp_path / "phi_coexist.visa.json"
    p_co.write_text(json.dumps(doc_co), encoding="utf-8")
    r_co = visa.load(p_co)
    assert isinstance(r_co, Ok)
    vir_co = r_co.value
    assert vir_co.origin_output_dm["a"] == 32 << 20
    assert vir_co.origin_peak_dm["a"] == 32 << 20
    assert DmLive.sweep_peak(vir_co.dm_lives) == 32 << 20
    ctx = pr.OpContext(
        "a", "a", (wk.Ve("a", 1 << 16, 1, MAIN),), (), frozenset(), False, False, False,
        False, True, False, False, 1, None, vir_co, m, c,
    )  # fmt: skip
    dm_c = pr.ChoiceConfig(MemoryContention.UNCONTENDED, wk.MemorySpace.DM, False, 1)
    tm0 = pr.TileMetrics(0, 0, 1.0, 1.0, 1, 1, 1, 0, 0, 1.0, 1.0, 1.0)
    ctx_solo = pr.OpContext(
        "a", "a", (wk.Ve("a", 1 << 16, 1, MAIN),), (), frozenset(), False, False, False,
        False, True, False, False, 1, None, r_solo.value, m, c,
    )  # fmt: skip
    assert pr.price_shape(ctx_solo, tm0, dm_c, None).out_ppn == 2
    assert pr.price_shape(ctx, tm0, dm_c, None).out_ppn == 4


def test_realize_rejects_dropped_epilogue_store_panel() -> None:
    """`verify()` rejects dropping the final `StorePanel` epilogue (`sy: 4 -> 3`)."""
    el = mapping.Pair(
        left=mapping.Symbol(symbol="RowCap", size=64), right=mapping.Broadcast(size=64)
    )
    hbm_in = ly.HbmTensor(name="inp", scalar=mapping.Scalar.BF16, chip=ONE, element=el)
    pos = (sc.Index(var="t"),)
    ax = (("Row", sc.IteratorKind.PARALLEL),)
    r_ld = sc.Run(
        bind="x", op="LoadPanel", named="lx", position=pos,
        operands=(sc.Operand(name="inp"),), output="x", axes=ax, dma=sc.Dma.TENSOR,
    )  # fmt: skip
    r_nm = sc.Run(
        bind="xn", op="NormPanel", named="nm", position=pos,
        operands=(sc.Operand(name="x"),), output="xn", axes=ax, tu=MAIN,
    )  # fmt: skip
    r_mm = sc.Run(
        bind="y", op="MatmulPanel", named="mm", position=pos,
        operands=(sc.Operand(name="xn"),), output="y", axes=ax, tu=MAIN,
    )  # fmt: skip
    r_st = sc.Run(
        bind="out", op="StorePanel", named="sy", position=pos,
        operands=(sc.Operand(name="y"), sc.Operand(name="inp")), output="out", axes=ax,
        dma=sc.Dma.TENSOR,
    )  # fmt: skip
    loop = sc.Each(
        axis="Row", tile=16, count="rows", var="t",
        carry="inp", bind="row_out", init="inp", result="out", body=(r_ld, r_nm, r_mm, r_st),
    )  # fmt: skip
    sched = sc.ScheduleIr(
        family="unit::panel_epi_drop",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(
            hbm_in,
            dm_t("x", 4096),
            dm_t("xn", 4096),
            dm_t("y", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(loop,),
    )
    vir = visa.VisaIr(
        "panel_epi_drop",
        1,
        wk.Graph(
            (
                wk.Hbm("lx", 40 << 20, 256, READ, wk.Engine.TDMA),
                wk.Ve("nm", 2 * 10**6, 1, MAIN),
                wk.Dpe("mm", 12 * 10**9, FP8, MAIN),
                wk.Hbm("sy", 40 << 20, 256, WRITE, wk.Engine.TDMA),
            ),
            (),
        ),
    )
    env, m = pg.Envelope((pg.AxisRange("Row", range(64, 65)),)), Machine()
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    assert out.schedule.trip_counts({"Row": 64})["sy"] == 4
    dropped = out.schedule.model_copy(update={"body": out.schedule.body[:-1]})
    assert dropped.trip_counts({"Row": 64})["sy"] == 3
    res = search.certify(replace(out, schedule=dropped), sched, vir, env, m)
    assert isinstance(res, Err) and res.error.site.startswith("realization.")


def test_realize_rejects_mutated_op_position_shift_and_extra_run() -> None:
    """`verify()` rejects mutated `op`, `At(0)` in-loop position, forged `shift=7`, extra run."""
    m = Machine()
    r_a = mk_run("a", "a", position=(sc.Index(var="g"),), tu=MAIN)
    sched = sc.ScheduleIr(
        family="mut_op_pos",
        chips=1,
        counts=(("G", "gs", 4),),
        tensors=(dm_t("a", 4096),),
        body=(mk_each("G", "gs", "g", (r_a,)),),
    )
    vir = visa.VisaIr("mut_op_pos", 1, wk.Graph((wk.Ve("a", 1 << 16, 1, MAIN),), ()))
    env = pg.Envelope((pg.AxisRange("G", range(4, 5)),))
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    em_e = out.schedule.body[0]
    assert isinstance(em_e, sc.Each)
    em_r = em_e.body[0]
    assert isinstance(em_r, sc.Run)

    bad_op_e = em_e.model_copy(update={"body": (em_r.model_copy(update={"op": "DifferentOp"}),)})
    bad_op = out.schedule.model_copy(update={"body": (bad_op_e,)})
    op_res = search.certify(replace(out, schedule=bad_op), sched, vir, env, m)
    assert isinstance(op_res, Err) and op_res.error.site.startswith("realization.")

    bad_pos_e = em_e.model_copy(
        update={"body": (em_r.model_copy(update={"position": (sc.At(step=0),)}),)}
    )
    bad_pos = out.schedule.model_copy(update={"body": (bad_pos_e,)})
    pos_res = search.certify(replace(out, schedule=bad_pos), sched, vir, env, m)
    assert isinstance(pos_res, Err) and pos_res.error.site.startswith("realization.")

    r_ld = mk_run("x_dm", "ld_x", ("x_h",), position=(sc.Index(var="b"),), dma=sc.Dma.TENSOR)
    r_mm = mk_run("qk_dm", "qkv", ("x_dm",), position=(sc.Index(var="b"),), tu=MAIN)
    r_ve = mk_run("y_dm", "norm", ("qk_dm",), position=(sc.Index(var="b"),), tu=SUB)
    sh_sched = sc.ScheduleIr(
        family="mut_shift_extra",
        chips=1,
        counts=(("Batch", "batches", 8),),
        tensors=(hbm_t("x_h", 4096), dm_t("x_dm", 4096), dm_t("qk_dm", 4096), dm_t("y_dm", 4096)),
        body=(
            mk_each(
                "Batch", "batches", "b", (r_ld, r_mm, r_ve),
                carry="()", init="()", bind="o", result="y_dm",
            ),
        ),
    )  # fmt: skip
    sh_vir = visa.VisaIr(
        "mut_shift_extra",
        1,
        wk.Graph(
            (
                mk_hbm("ld_x", 4 << 20),
                wk.Dpe("qkv", 4 * 10**9, mapping.Scalar.BF16, MAIN),
                wk.Ve("norm", 8 * 10**6, 1, SUB),
            ),
            (),
        ),
    )
    sh_out = search.solve(sh_sched, sh_vir, pg.Envelope(()), m, BUDGET)
    assert isinstance(sh_out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(sh_out, sh_sched, sh_vir, pg.Envelope(()), m), Ok)
    pro, sh_loop = sh_out.schedule.body[0], sh_out.schedule.body[1]
    assert isinstance(pro, sc.Run) and isinstance(sh_loop, sc.Each)

    def patch_shift7(step: sc.Step) -> sc.Step:
        if isinstance(step, sc.Run) and step.named == "ld_x":
            return step.model_copy(update={"position": (sc.Index(var="b", shift=7),)})
        return step

    sh7_loop = sh_loop.model_copy(update={"body": tuple(patch_shift7(s) for s in sh_loop.body)})
    sh7_sched = sh_out.schedule.model_copy(
        update={"body": (pro, sh7_loop, *sh_out.schedule.body[2:])}
    )
    sh7_res = search.certify(
        replace(sh_out, schedule=sh7_sched), sh_sched, sh_vir, pg.Envelope(()), m
    )
    assert isinstance(sh7_res, Err) and sh7_res.error.site.startswith("realization.")

    extra = pro.model_copy(update={"named": "other", "bind": "x_dm_last", "output": "x_dm_last"})
    ext_sched = sh_out.schedule.model_copy(update={"body": (*sh_out.schedule.body, extra)})
    ext_res = search.certify(
        replace(sh_out, schedule=ext_sched), sh_sched, sh_vir, pg.Envelope(()), m
    )
    assert isinstance(ext_res, Err) and ext_res.error.site.startswith("realization.")


def test_multi_count_same_axis_branch_preserves_guard_count_and_verifies() -> None:
    """Multi-count axis `G` preserves `CountLe(count='g1')` and rejects `None`/`g2` tampering."""
    m = Machine()
    br = sc.Branch(
        axis="G",
        threshold=2,
        reason=sc.CrossoverReason(low_label="lo", high_label="hi"),
        guard=sc.CountLe(axis="G", threshold=2, count="g1"),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("b", "b", tu=MAIN),),
    )
    sched = sc.ScheduleIr(
        family="mc_same_axis_br",
        chips=1,
        counts=(sc.CountDecl("G", "g1", 4), sc.CountDecl("G", "g2", 4)),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(br,),
    )
    vir = visa.VisaIr(
        "mc_same_axis_br",
        1,
        wk.Graph((wk.Ve("a", 1 << 16, 1, MAIN), wk.Ve("b", 1 << 16, 1, MAIN)), ()),
    )
    env = pg.Envelope((pg.AxisRange("G", range(1, 5)),))
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    assert out.schedule.trip_counts({"g1": 1, "g2": 4}) == {"a": 1}
    assert out.schedule.trip_counts({"g1": 1, "g2": 4}) == sched.trip_counts({"g1": 1, "g2": 4})
    assert out.schedule.trip_counts({"g1": 4, "g2": 1}) == {"b": 1}
    assert out.schedule.trip_counts({"g1": 4, "g2": 1}) == sched.trip_counts({"g1": 4, "g2": 1})

    em_br = out.schedule.body[0]
    assert isinstance(em_br, sc.Branch)
    drop_gd = em_br.model_copy(update={"guard": None})
    drop_res = search.certify(
        replace(out, schedule=out.schedule.model_copy(update={"body": (drop_gd,)})),
        sched, vir, env, m,
    )  # fmt: skip
    assert isinstance(drop_res, Err) and drop_res.error.site == "branch.G"

    swap_gd = em_br.model_copy(update={"guard": sc.CountLe(axis="G", threshold=2, count="g2")})
    swap_res = search.certify(
        replace(out, schedule=out.schedule.model_copy(update={"body": (swap_gd,)})),
        sched, vir, env, m,
    )  # fmt: skip
    assert isinstance(swap_res, Err) and swap_res.error.site == "branch.G"

    ambig_in = sched.model_copy(update={"body": (br.model_copy(update={"guard": None}),)})
    q = part.RegionQuery(env, pg.Target(m), BUDGET, floor_schedule=ambig_in)
    assert isinstance(part.partition_region(ambig_in, vir, q, depth=2), ModelInvalid)


def test_visa_phi_alt_arm_origin_and_duplicate_backing_dedup(tmp_path: Path) -> None:
    """Post-join `phi` tracks alternate arm origin (`32 MiB`/`4` PPN) and dedups identical phis."""
    m, c = Machine(), Compiler.rngd()

    def sram_decl(orig: str, var: int, slice_bytes: int) -> dict[str, object]:
        return {
            "metadata": {"origin": orig},
            "kind": {
                "Decl": {
                    "var": var,
                    "shape": {
                        "region": "Sram",
                        "mappings": {
                            "Cluster": {"Broadcast": {"size": 2}},
                            "Slice": {"Broadcast": {"size": 256}},
                            "InSlice": {"Broadcast": {"size": slice_bytes}},
                        },
                    },
                    "element_type": "Int8",
                }
            },
        }

    br_node = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("a", 1, 32768)],
                "else_branch": [sram_decl("b", 2, 32768)],
                "phi_functions": [{"lhs": 3, "rhs1": 1, "rhs2": 2}],
            }
        }
    }
    doc_alt = {
        "functions": {
            "entry": {
                "body": [
                    br_node,
                    sram_decl("b", 4, 32768),
                    {"kind": {"Return": {"values": [3, 4]}}},
                ]
            }
        }
    }
    p_alt = tmp_path / "phi_alt_origin.visa.json"
    p_alt.write_text(json.dumps(doc_alt), encoding="utf-8")
    r_alt = visa.load(p_alt)
    assert isinstance(r_alt, Ok)
    vir_alt = r_alt.value
    assert vir_alt.origin_output_dm["b"] == 32 << 20
    assert vir_alt.origin_peak_dm["b"] == 32 << 20
    assert vir_alt.origin_output_dm["a"] == 16 << 20
    ctx_b = pr.OpContext(
        "b", "b", (wk.Ve("b", 1 << 16, 1, MAIN),), (), frozenset(), False, False, False,
        False, True, False, False, 1, None, vir_alt, m, c,
    )  # fmt: skip
    dm_c = pr.ChoiceConfig(MemoryContention.UNCONTENDED, wk.MemorySpace.DM, False, 1)
    tm0 = pr.TileMetrics(0, 0, 1.0, 1.0, 1, 1, 1, 0, 0, 1.0, 1.0, 1.0)
    assert pr.price_shape(ctx_b, tm0, dm_c, None).out_ppn == 4

    br_dup = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("a", 1, 32768)],
                "else_branch": [sram_decl("b", 2, 32768)],
                "phi_functions": [
                    {"lhs": 3, "rhs1": 1, "rhs2": 2},
                    {"lhs": 5, "rhs1": 1, "rhs2": 2},
                ],
            }
        }
    }
    doc_dup = {"functions": {"entry": {"body": [br_dup, {"kind": {"Return": {"values": [3, 5]}}}]}}}
    p_dup = tmp_path / "phi_dup_backing.visa.json"
    p_dup.write_text(json.dumps(doc_dup), encoding="utf-8")
    r_dup = visa.load(p_dup)
    assert isinstance(r_dup, Ok)
    vir_dup = r_dup.value
    assert DmLive.sweep_peak(vir_dup.dm_lives) == 16 << 20
    assert vir_dup.origin_output_dm["a"] == 16 << 20
    assert vir_dup.origin_output_dm["b"] == 16 << 20


def test_nested_multi_count_same_axis_branch_rejected_and_not_pruned() -> None:
    """`g1 <= 2` -> `then: g2 <= 2 ? a : c` on shared axis `G` is never pruned to `a`."""
    m = Machine()
    rsn = sc.CrossoverReason(low_label="lo", high_label="hi")
    inner_br = sc.Branch(
        axis="G",
        threshold=2,
        reason=rsn,
        guard=sc.CountLe(axis="G", threshold=2, count="g2"),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("c", "c", tu=MAIN),),
    )
    outer_br = sc.Branch(
        axis="G",
        threshold=2,
        reason=rsn,
        guard=sc.CountLe(axis="G", threshold=2, count="g1"),
        then_body=(inner_br,),
        else_body=(mk_run("b", "b", tu=MAIN),),
    )
    counts = (sc.CountDecl("G", "g1", 4), sc.CountDecl("G", "g2", 4))
    tensors = (dm_t("a", 4096), dm_t("b", 4096), dm_t("c", 4096))
    sched = sc.ScheduleIr(
        family="nested_mc_br", chips=1, counts=counts, tensors=tensors, body=(outer_br,)
    )
    vir = visa.VisaIr(
        "nested_mc_br",
        1,
        wk.Graph(
            (
                wk.Ve("a", 1 << 16, 1, MAIN),
                wk.Ve("b", 1 << 16, 1, MAIN),
                wk.Ve("c", 1 << 16, 1, MAIN),
            ),
            (),
        ),
    )
    env = pg.Envelope((pg.AxisRange("G", range(1, 5)),))
    assert sched.trip_counts({"g1": 1, "g2": 4}) == {"c": 1}

    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, ModelInvalid)

    lo_env = pg.Envelope((pg.AxisRange("G", range(1, 3)),))
    pruned = pg.loops.prune_branches(sched, lo_env)
    assert pruned.trip_counts({"g1": 1, "g2": 4}) == {"c": 1}

    inner_only = sc.ScheduleIr(
        family="nested_mc_inner", chips=1, counts=counts, tensors=tensors, body=(inner_br,)
    )
    pruned_cross = pg.loops.prune_branches(inner_only, lo_env, narrowed={"G": "g1"})
    assert pruned_cross.trip_counts({"g1": 1, "g2": 4}) == {"c": 1}

    single_br = sc.ScheduleIr(
        family="nested_mc_forged",
        chips=1,
        counts=counts,
        tensors=tensors,
        body=(outer_br.model_copy(update={"then_body": (mk_run("a", "a", tu=MAIN),)}),),
    )
    forged = search.solve(single_br, vir, env, m, BUDGET)
    assert isinstance(forged, search.Optimal | search.Bounded)
    assert forged.schedule.trip_counts({"g1": 1, "g2": 4}) == {"a": 1}
    ver = search.certify(forged, sched, vir, env, m)
    assert isinstance(ver, Err) and ver.error.site == "branch.G"

    cnt_env = pg.Envelope((pg.AxisRange("g1", range(1, 5)), pg.AxisRange("g2", range(1, 5))))
    assert isinstance(search.solve(sched, vir, cnt_env, m, BUDGET), ModelInvalid)
    assert isinstance(search.solve(single_br, vir, cnt_env, m, BUDGET), ModelInvalid)
    single_cnt_env = pg.Envelope((pg.AxisRange("g1", range(1, 5)),))
    assert isinstance(search.solve(single_br, vir, single_cnt_env, m, BUDGET), ModelInvalid)

    tiled_br = sc.Branch(
        axis="G",
        threshold=2,
        reason=rsn,
        guard=sc.CountLe(axis="G", threshold=2, tile=2, count="g1"),
        then_body=(mk_run("a", "a", tu=MAIN),),
        else_body=(mk_run("b", "b", tu=MAIN),),
    )
    tiled_sched = sc.ScheduleIr(
        family="top_tiled_br",
        chips=1,
        counts=(sc.CountDecl("G", "g1", 8),),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(tiled_br,),
    )
    assert isinstance(search.solve(tiled_sched, vir, pg.Envelope(()), m, BUDGET), ModelInvalid)
    env_g8 = pg.Envelope((pg.AxisRange("G", range(1, 9)),))
    assert isinstance(search.solve(tiled_sched, vir, env_g8, m, BUDGET), ModelInvalid)


def test_realize_rejects_zeroed_drain_extra_pos_call_method_and_reversed_operands() -> None:
    """`verify()` rejects zeroed `trip_offset`, prepended `At(0)`, reversed operands, bad call."""
    el = mapping.Pair(
        left=mapping.Symbol(symbol="RowCap", size=64), right=mapping.Broadcast(size=64)
    )
    hbm_in = ly.HbmTensor(name="inp", scalar=mapping.Scalar.BF16, chip=ONE, element=el)
    pos = (sc.Index(var="t"),)
    ax = (("Row", sc.IteratorKind.PARALLEL),)
    r_ld = sc.Run(
        bind="x", op="LoadPanel", named="lx", position=pos,
        operands=(sc.Operand(name="inp"),), output="x", axes=ax, dma=sc.Dma.TENSOR,
    )  # fmt: skip
    r_nm = sc.Run(
        bind="xn", op="NormPanel", named="nm", position=pos,
        operands=(sc.Operand(name="x"),), output="xn", axes=ax, tu=MAIN,
    )  # fmt: skip
    r_mm = sc.Run(
        bind="y", op="MatmulPanel", named="mm", position=pos,
        operands=(sc.Operand(name="xn"),), output="y", axes=ax, tu=MAIN,
    )  # fmt: skip
    r_st = sc.Run(
        bind="out", op="StorePanel", named="sy", position=pos,
        operands=(sc.Operand(name="y"), sc.Operand(name="inp")), output="out", axes=ax,
        dma=sc.Dma.TENSOR,
    )  # fmt: skip
    loop = sc.Each(
        axis="Row", tile=16, count="rows", var="t",
        carry="inp", bind="row_out", init="inp", result="out", body=(r_ld, r_nm, r_mm, r_st),
    )  # fmt: skip
    sched = sc.ScheduleIr(
        family="unit::panel_tamper",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(
            hbm_in,
            dm_t("x", 4096),
            dm_t("xn", 4096),
            dm_t("y", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(loop,),
    )
    vir = visa.VisaIr(
        "panel_tamper",
        1,
        wk.Graph(
            (
                wk.Hbm("lx", 40 << 20, 256, READ, wk.Engine.TDMA),
                wk.Ve("nm", 2 * 10**6, 1, MAIN),
                wk.Dpe("mm", 12 * 10**9, FP8, MAIN),
                wk.Hbm("sy", 40 << 20, 256, WRITE, wk.Engine.TDMA),
            ),
            (),
        ),
    )
    env, m = pg.Envelope((pg.AxisRange("Row", range(64, 65)),)), Machine()
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    p_step, n_step, l_step, mm_step, sy_step = out.schedule.body
    assert isinstance(l_step, sc.Each) and isinstance(sy_step, sc.Run)

    zero_body = (p_step, n_step, l_step.model_copy(update={"trip_offset": 0}))
    zero_sched = out.schedule.model_copy(update={"body": zero_body})
    assert zero_sched.trip_counts({"Row": 64})["lx"] == 5
    zero_res = search.certify(replace(out, schedule=zero_sched), sched, vir, env, m)
    assert isinstance(zero_res, Err)

    extra_pos_sy = sy_step.model_copy(update={"position": (sc.At(step=0), *sy_step.position)})
    pos_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, l_step, mm_step, extra_pos_sy)}
    )
    pos_res = search.certify(replace(out, schedule=pos_sched), sched, vir, env, m)
    assert isinstance(pos_res, Err) and pos_res.error.site.startswith("realization.")

    rev_sy = sy_step.model_copy(update={"operands": sy_step.operands[::-1]})
    rev_sched = out.schedule.model_copy(update={"body": (p_step, n_step, l_step, mm_step, rev_sy)})
    rev_res = search.certify(replace(out, schedule=rev_sched), sched, vir, env, m)
    assert isinstance(rev_res, Err) and rev_res.error.site.startswith("realization.")

    call_sy = sy_step.model_copy(update={"call": "load"})
    call_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, l_step, mm_step, call_sy)}
    )
    call_res = search.certify(replace(out, schedule=call_sched), sched, vir, env, m)
    assert isinstance(call_res, Err) and call_res.error.site.startswith("realization.")

    method_sy = sy_step.model_copy(update={"dma": None, "tu": MAIN})
    meth_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, l_step, mm_step, method_sy)}
    )
    meth_res = search.certify(replace(out, schedule=meth_sched), sched, vir, env, m)
    assert isinstance(meth_res, Err) and meth_res.error.site.startswith("realization.")

    assert isinstance(mm_step, sc.Run) and isinstance(n_step, sc.Run)
    bad_epi_mm = mm_step.model_copy(update={"operands": (sc.Operand(name="xn_init"),)})
    epi_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, l_step, bad_epi_mm, sy_step)}
    )
    epi_res = search.certify(replace(out, schedule=epi_sched), sched, vir, env, m)
    assert isinstance(epi_res, Err) and epi_res.error.site.startswith("realization.")

    stale_loop = l_step.model_copy(update={"result": "(out, xn)"})
    stale_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, stale_loop, mm_step, sy_step)}
    )
    stale_res = search.certify(replace(out, schedule=stale_sched), sched, vir, env, m)
    assert isinstance(stale_res, Err) and stale_res.error.site.startswith("realization.")

    stale_orig_loop = l_step.model_copy(update={"result": "(inp, xn_next)"})
    stale_orig_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, stale_orig_loop, mm_step, sy_step)}
    )
    stale_orig_res = search.certify(replace(out, schedule=stale_orig_sched), sched, vir, env, m)
    assert isinstance(stale_orig_res, Err) and stale_orig_res.error.site.startswith("realization.")

    dropped_pro_loop = l_step.model_copy(update={"init": "(inp, x_init)"})
    dropped_pro_sched = out.schedule.model_copy(
        update={"body": (p_step, dropped_pro_loop, mm_step, sy_step)}
    )
    dropped_pro_res = search.certify(replace(out, schedule=dropped_pro_sched), sched, vir, env, m)
    assert isinstance(dropped_pro_res, Err)
    prog_panel = pg.build(sched, vir, env, m)
    reg_panel = out.certificate.regimes[0]
    pro_realize = check_realization(
        prog_panel, reg_panel.assignment, dropped_pro_sched, sched, reg_panel.derivation
    )
    assert any(v.site.startswith("realization.") for v in pro_realize.items)

    bogus_outs_sy = sy_step.model_copy(update={"outputs": ("z", "w")})
    outs_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, l_step, mm_step, bogus_outs_sy)}
    )
    outs_res = search.certify(replace(out, schedule=outs_sched), sched, vir, env, m)
    assert isinstance(outs_res, Err) and outs_res.error.site.startswith("realization.")

    no_counts_sched = out.schedule.model_copy(update={"counts": ()})
    no_counts_res = search.certify(replace(out, schedule=no_counts_sched), sched, vir, env, m)
    assert isinstance(no_counts_res, Err) and no_counts_res.error.site == "scope.count.Row"

    bad_bound_sched = out.schedule.model_copy(
        update={"counts": (sc.CountDecl("Row", "rows", 999),)}
    )
    bad_bound_res = search.certify(replace(out, schedule=bad_bound_sched), sched, vir, env, m)
    assert isinstance(bad_bound_res, Err) and bad_bound_res.error.site == "scope.count.Row"

    bad_pro_n = n_step.model_copy(update={"operands": (sc.Operand(name="x_last"),)})
    pro_op_sched = out.schedule.model_copy(
        update={"body": (p_step, bad_pro_n, l_step, mm_step, sy_step)}
    )
    pro_op_res = search.certify(replace(out, schedule=pro_op_sched), sched, vir, env, m)
    assert isinstance(pro_op_res, Err)
    pro_op_real = check_realization(
        prog_panel, reg_panel.assignment, pro_op_sched, sched, reg_panel.derivation
    )
    assert any(v.site.startswith("realization.") for v in pro_op_real.items)

    bad_steady_body = tuple(
        s.model_copy(update={"operands": (sc.Operand(name="xn_init"),)})
        if isinstance(s, sc.Run) and s.named == "mm"
        else s
        for s in l_step.body
    )
    bad_steady_loop = l_step.model_copy(update={"body": bad_steady_body})
    steady_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, bad_steady_loop, mm_step, sy_step)}
    )
    steady_res = search.certify(replace(out, schedule=steady_sched), sched, vir, env, m)
    assert isinstance(steady_res, Err) and steady_res.error.site.startswith("realization.")

    p99_sy = sy_step.model_copy(
        update={"operands": (sy_step.operands[0], sc.Operand(name="inp_p99"))}
    )
    p99_sched = out.schedule.model_copy(update={"body": (p_step, n_step, l_step, mm_step, p99_sy)})
    p99_res = search.certify(replace(out, schedule=p99_sched), sched, vir, env, m)
    assert isinstance(p99_res, Err)
    assert check_scope(p99_sched, sched).items
    p99_real = check_realization(
        prog_panel, reg_panel.assignment, p99_sched, sched, reg_panel.derivation
    )
    assert any(v.site.startswith("realization.") for v in p99_real.items)

    pre_inp_sy = sy_step.model_copy(
        update={"operands": (sy_step.operands[0], sc.Operand(name="inp"))}
    )
    pre_inp_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, l_step, mm_step, pre_inp_sy)}
    )
    pre_inp_res = search.certify(replace(out, schedule=pre_inp_sched), sched, vir, env, m)
    assert isinstance(pre_inp_res, Err) and pre_inp_res.error.site.startswith("realization.")

    swapped_loop = l_step.model_copy(update={"bind": "(xn_last, row_out)"})
    swapped_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, swapped_loop, mm_step, sy_step)}
    )
    swapped_res = search.certify(replace(out, schedule=swapped_sched), sched, vir, env, m)
    assert isinstance(swapped_res, Err) and swapped_res.error.site.startswith("realization.")
    swapped_real = check_realization(
        prog_panel, reg_panel.assignment, swapped_sched, sched, reg_panel.derivation
    )
    assert any(v.site.startswith("realization.") for v in swapped_real.items)

    none_res_loop = l_step.model_copy(update={"result": None})
    none_res_sched = out.schedule.model_copy(
        update={"body": (p_step, n_step, none_res_loop, mm_step, sy_step)}
    )
    none_res = search.certify(replace(out, schedule=none_res_sched), sched, vir, env, m)
    assert isinstance(none_res, Err) and none_res.error.site.startswith("realization.")
    none_real = check_realization(
        prog_panel, reg_panel.assignment, none_res_sched, sched, reg_panel.derivation
    )
    assert any(v.site.startswith("realization.") for v in none_real.items)

    forged_n = n_step.model_copy(update={"bind": "x_init"})
    forged_n_sched = out.schedule.model_copy(
        update={"body": (p_step, forged_n, l_step, mm_step, sy_step)}
    )
    forged_n_res = search.certify(replace(out, schedule=forged_n_sched), sched, vir, env, m)
    assert isinstance(forged_n_res, Err) and forged_n_res.error.site == "scope.init.Row"
    forged_n_real = check_realization(
        prog_panel, reg_panel.assignment, forged_n_sched, sched, reg_panel.derivation
    )
    assert any(v.site.startswith("realization.") for v in forged_n_real.items)

    dup_counts_sched = out.schedule.model_copy(update={"counts": out.schedule.counts * 2})
    dup_counts_res = search.certify(replace(out, schedule=dup_counts_sched), sched, vir, env, m)
    assert isinstance(dup_counts_res, Err) and dup_counts_res.error.site == "scope.count.Row"


def test_visa_phi_same_origin_alt_axes_scaling_arm_order_invariant(tmp_path: Path) -> None:
    """`phi` with `(Symbol(Row), Broadcast)` arms gives `48 MiB`/`6` PPN in both arm orders."""
    m, c = Machine(), Compiler.rngd()

    def sram_decl(var: int, in_slice: dict[str, object]) -> dict[str, object]:
        return {
            "metadata": {"origin": "b"},
            "kind": {
                "Decl": {
                    "var": var,
                    "shape": {
                        "region": "Sram",
                        "mappings": {
                            "Cluster": {"Broadcast": {"size": 2}},
                            "Slice": {"Broadcast": {"size": 256}},
                            "InSlice": in_slice,
                        },
                    },
                    "element_type": "Int8",
                }
            },
        }

    sym_in: dict[str, object] = {"Symbol": {"symbol": "Row", "size": 65536}}
    bc_in: dict[str, object] = {"Broadcast": {"size": 65536}}
    post_in: dict[str, object] = {"Broadcast": {"size": 32768}}
    ax_keys = frozenset({"row"})
    dm_c = pr.ChoiceConfig(MemoryContention.UNCONTENDED, wk.MemorySpace.DM, False, 1)
    tm_half = pr.TileMetrics(0, 0, 1.0, 1.0, 1, 1, 1, 0, 0, 0.5, 0.5, 1.0)

    for tag, (then_in, else_in) in (
        ("sym_first", (sym_in, bc_in)),
        ("bc_first", (bc_in, sym_in)),
    ):
        doc = {
            "functions": {
                "entry": {
                    "body": [
                        {
                            "kind": {
                                "Branch": {
                                    "then_branch": [sram_decl(1, then_in)],
                                    "else_branch": [sram_decl(2, else_in)],
                                    "phi_functions": [{"lhs": 3, "rhs1": 1, "rhs2": 2}],
                                }
                            }
                        },
                        sram_decl(4, post_in),
                        {"kind": {"Return": {"values": [3, 4]}}},
                    ]
                }
            }
        }
        fp = tmp_path / f"phi_order_{tag}.visa.json"
        fp.write_text(json.dumps(doc), encoding="utf-8")
        loaded = visa.load(fp)
        assert isinstance(loaded, Ok)
        vir = loaded.value
        out_dm, scr_dm = DmScale(ax_keys, 0.5, False, 0).footprint(vir, "b", (), wk.MemorySpace.DM)
        assert out_dm == 48 << 20 and scr_dm == 0
        ctx_b = pr.OpContext(
            "b", "b", (wk.Ve("b", 1 << 16, 1, MAIN),), (), ax_keys, False, False, False,
            False, True, False, False, 1, None, vir, m, c,
        )  # fmt: skip
        sc_b = pr.price_shape(ctx_b, tm_half, dm_c, None)
        assert sc_b.out_dm == 48 << 20
        assert sc_b.out_ppn == 6


def test_visa_phi_overlapping_arm_backings_dedup_per_arm(tmp_path: Path) -> None:
    """`phi(3,1,2) + phi(5,1,7) + phi(8,6,2)` deduplicates per-arm backings (`32 MiB`, `+16=48`)."""

    def sram_decl(orig: str, var: int, slice_bytes: int) -> dict[str, object]:
        return {
            "metadata": {"origin": orig},
            "kind": {
                "Decl": {
                    "var": var,
                    "shape": {
                        "region": "Sram",
                        "mappings": {
                            "Cluster": {"Broadcast": {"size": 2}},
                            "Slice": {"Broadcast": {"size": 256}},
                            "InSlice": {"Broadcast": {"size": slice_bytes}},
                        },
                    },
                    "element_type": "Int8",
                }
            },
        }

    br_overlap = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("a", 1, 32768), sram_decl("a", 6, 32768)],
                "else_branch": [sram_decl("b", 2, 32768), sram_decl("b", 7, 32768)],
                "phi_functions": [
                    {"lhs": 3, "rhs1": 1, "rhs2": 2},
                    {"lhs": 5, "rhs1": 1, "rhs2": 7},
                    {"lhs": 8, "rhs1": 6, "rhs2": 2},
                ],
            }
        }
    }
    doc_32 = {
        "functions": {"entry": {"body": [br_overlap, {"kind": {"Return": {"values": [3, 5, 8]}}}]}}
    }
    p_32 = tmp_path / "phi_overlap_32.visa.json"
    p_32.write_text(json.dumps(doc_32), encoding="utf-8")
    r_32 = visa.load(p_32)
    assert isinstance(r_32, Ok)
    assert DmLive.sweep_peak(r_32.value.dm_lives) == 32 << 20
    assert r_32.value.origin_output_dm["a"] == 32 << 20
    assert r_32.value.origin_output_dm["b"] == 32 << 20

    doc_48 = {
        "functions": {
            "entry": {
                "body": [
                    br_overlap,
                    sram_decl("c", 9, 32768),
                    {"kind": {"Return": {"values": [3, 5, 8, 9]}}},
                ]
            }
        }
    }
    p_48 = tmp_path / "phi_overlap_48.visa.json"
    p_48.write_text(json.dumps(doc_48), encoding="utf-8")
    r_48 = visa.load(p_48)
    assert isinstance(r_48, Ok)
    assert DmLive.sweep_peak(r_48.value.dm_lives) == 48 << 20

    inner_br = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("a", 11, 32768)],
                "else_branch": [sram_decl("a", 12, 32768)],
                "phi_functions": [{"lhs": 13, "rhs1": 11, "rhs2": 12}],
            }
        }
    }
    outer_br = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("a", 10, 32768)],
                "else_branch": [inner_br],
                "phi_functions": [{"lhs": 14, "rhs1": 10, "rhs2": 13}],
            }
        }
    }
    doc_nest = {
        "functions": {"entry": {"body": [outer_br, {"kind": {"Return": {"values": [14]}}}]}}
    }
    p_nest = tmp_path / "phi_nested_16.visa.json"
    p_nest.write_text(json.dumps(doc_nest), encoding="utf-8")
    r_nest = visa.load(p_nest)
    assert isinstance(r_nest, Ok)
    assert DmLive.sweep_peak(r_nest.value.dm_lives) == 16 << 20
    assert r_nest.value.origin_output_dm["a"] == 16 << 20

    nested_overlap = {
        "kind": {
            "Branch": {
                "then_branch": [br_overlap],
                "else_branch": [sram_decl("c", 9, 32768)],
                "phi_functions": [
                    {"lhs": 10, "rhs1": 3, "rhs2": 9},
                    {"lhs": 11, "rhs1": 5, "rhs2": 9},
                    {"lhs": 12, "rhs1": 8, "rhs2": 9},
                ],
            }
        }
    }
    doc_nested_32 = {
        "functions": {
            "entry": {"body": [nested_overlap, {"kind": {"Return": {"values": [10, 11, 12]}}}]}
        }
    }
    p_nested_32 = tmp_path / "phi_nested_overlap_32.visa.json"
    p_nested_32.write_text(json.dumps(doc_nested_32), encoding="utf-8")
    r_nested_32 = visa.load(p_nested_32)
    assert isinstance(r_nested_32, Ok)
    assert DmLive.sweep_peak(r_nested_32.value.dm_lives) == 32 << 20
    assert r_nested_32.value.origin_output_dm["a"] == 32 << 20
    assert r_nested_32.value.origin_output_dm["b"] == 32 << 20
    assert r_nested_32.value.origin_output_dm["c"] == 16 << 20

    inner_ab = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("a", 21, 65536)],
                "else_branch": [sram_decl("b", 22, 131072)],
                "phi_functions": [{"lhs": 23, "rhs1": 21, "rhs2": 22}],
            }
        }
    }
    outer_pre = {
        "kind": {
            "Branch": {
                "then_branch": [inner_ab],
                "else_branch": [],
                "phi_functions": [{"lhs": 24, "rhs1": 23, "rhs2": 20}],
            }
        }
    }
    doc_under = {
        "functions": {
            "entry": {
                "body": [
                    sram_decl("a", 20, 32768),
                    outer_pre,
                    sram_decl("a", 25, 131072),
                    {"kind": {"Return": {"values": [24, 25]}}},
                ]
            }
        }
    }
    p_under = tmp_path / "phi_pre_root_96.visa.json"
    p_under.write_text(json.dumps(doc_under), encoding="utf-8")
    r_under = visa.load(p_under)
    assert isinstance(r_under, Ok)
    assert r_under.value.origin_peak_dm["a"] == 96 << 20
    assert r_under.value.origin_output_dm["a"] == 96 << 20
    assert DmLive.sweep_peak(r_under.value.dm_lives) == 128 << 20

    br_p = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("a", 31, 32768)],
                "else_branch": [sram_decl("b", 32, 32768)],
                "phi_functions": [{"lhs": 33, "rhs1": 31, "rhs2": 32}],
            }
        }
    }
    br_q = {
        "kind": {
            "Branch": {
                "then_branch": [sram_decl("c", 34, 32768)],
                "else_branch": [],
                "phi_functions": [{"lhs": 35, "rhs1": 34, "rhs2": 33}],
            }
        }
    }
    doc_chain = {
        "functions": {
            "entry": {
                "body": [
                    br_p,
                    br_q,
                    sram_decl("d", 36, 32768),
                    {"kind": {"Return": {"values": [35, 36]}}},
                ]
            }
        }
    }
    p_chain = tmp_path / "phi_chain_32.visa.json"
    p_chain.write_text(json.dumps(doc_chain), encoding="utf-8")
    r_chain = visa.load(p_chain)
    assert isinstance(r_chain, Ok)
    assert DmLive.sweep_peak(r_chain.value.dm_lives) == 32 << 20

    doc_both = {
        "functions": {
            "entry": {
                "body": [
                    br_p,
                    br_q,
                    sram_decl("d", 36, 32768),
                    {"kind": {"Return": {"values": [33, 35, 36]}}},
                ]
            }
        }
    }
    p_both = tmp_path / "phi_both_48.visa.json"
    p_both.write_text(json.dumps(doc_both), encoding="utf-8")
    r_both = visa.load(p_both)
    assert isinstance(r_both, Ok)
    assert DmLive.sweep_peak(r_both.value.dm_lives) == 48 << 20


def test_verify_rejects_unjustified_output_suffix_in_loop_free_schedule() -> None:
    """Loop-free `pair -> use` rejects forged `b_last` in `Run.outputs` (scope & realization)."""
    r_pair = sc.Run(
        bind="a", op="PairOp", named="pair", position=(sc.At(step=0),),
        operands=(), output="a", outputs=("a", "b"), tu=MAIN,
    )  # fmt: skip
    r_use = sc.Run(
        bind="y", op="UseOp", named="use", position=(sc.At(step=0),),
        operands=(sc.Operand(name="b"),), output="y", tu=MAIN,
    )  # fmt: skip
    sched = sc.ScheduleIr(
        family="unit::loop_free_outs",
        chips=1,
        counts=(),
        tensors=(dm_t("a", 4096), dm_t("b", 4096), dm_t("y", 4096)),
        body=(r_pair, r_use),
    )
    vir = visa.VisaIr(
        "loop_free_outs",
        1,
        wk.Graph((wk.Ve("pair", 1 << 16, 1, MAIN), wk.Ve("use", 1 << 16, 1, MAIN)), ()),
    )
    env, m = pg.Envelope(()), Machine()
    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    got_pair, got_use = out.schedule.body
    assert isinstance(got_pair, sc.Run) and isinstance(got_use, sc.Run)

    bad_pair = got_pair.model_copy(update={"outputs": ("a", "b_last")})
    bad_sched = out.schedule.model_copy(update={"body": (bad_pair, got_use)})
    res1 = search.certify(replace(out, schedule=bad_sched), sched, vir, env, m)
    assert isinstance(res1, Err) and res1.error.site == "scope.ssa.y"

    synced_use = got_use.model_copy(update={"operands": (sc.Operand(name="b_last"),)})
    bad_sched2 = out.schedule.model_copy(update={"body": (bad_pair, synced_use)})
    res2 = search.certify(replace(out, schedule=bad_sched2), sched, vir, env, m)
    assert isinstance(res2, Err) and res2.error.site.startswith("realization.")


def test_dag_preserves_write_at_hazards_across_sibling_each_and_dma() -> None:
    """`order_steps` preserves RAW/WAR hazards on `write_at(&mut buffer)` with sibling DMA."""
    r_write = sc.Run(
        bind="w_res", op="WriteBuf", named="wr", position=(sc.Index(var="k"),),
        operands=(sc.Operand(name="buffer"),), output="w_res", call="write_at", tu=MAIN,
    )  # fmt: skip
    r_comp = sc.Run(
        bind="c_res", op="CompBuf", named="cp", position=(sc.Index(var="k"),),
        operands=(), output="c_res", tu=MAIN,
    )  # fmt: skip
    loop = mk_each("K", "ks", "k", (r_write, r_comp), carry="()", init="()", bind=None, result=None)
    r_dma = sc.Run(
        bind="rd", op="ReadBuf", named="rd", position=(sc.At(step=0),),
        operands=(sc.Operand(name="buffer"),), output="rd", dma=sc.Dma.TENSOR,
    )  # fmt: skip
    meta = {
        ("wr", "w_res"): lw.StepMeta(0, 1),
        ("cp", "c_res"): lw.StepMeta(1, 10),
        ("rd", "rd"): lw.StepMeta(2, 3),
    }
    raw_order = lw.order_steps(((loop,), (r_dma,)), meta)
    assert raw_order == (loop, r_dma)

    war_order = lw.order_steps(((r_dma,), (loop,)), meta)
    assert war_order == (r_dma, loop)


def test_inner_tile_multi_op_prefix_chain_pipelining() -> None:
    """Pure-producer prefix chains (depth <= 3) in a tiled inner loop pipeline with `verify=Ok`."""
    m = Machine()
    pos = (sc.Index(var="t"),)
    r_ld = mk_run("x_dm", "ld_x", ("inp",), position=pos, dma=sc.Dma.TENSOR)
    r_prep = mk_run("p_dm", "prep_x", ("x_dm",), position=pos, tu=SUB)
    r_sc = mk_run("s_vrf", "scale_x", ("p_dm",), position=pos, tu=SUB)
    r_mm = mk_run("y_dm", "mm_x", ("s_vrf", "acc"), position=pos, tu=MAIN)
    loop = mk_each(
        "Row",
        "rows",
        "t",
        (r_ld, r_prep, r_sc, r_mm),
        tile=64,
        carry="acc",
        init="inp",
        bind="t_out",
        result="y_dm",
    )
    t_vrf = sc.layout.VrfTensor(
        name="s_vrf",
        scalar=mapping.Scalar.F32,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=mapping.Broadcast(size=256),
    )
    sched = sc.ScheduleIr(
        family="u::inner_prefix",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(
            hbm_t("inp", 4096),
            dm_t("x_dm", 4096),
            dm_t("p_dm", 4096),
            t_vrf,
            dm_t("y_dm", 4096),
        ),
        body=(loop,),
    )
    vir = visa.VisaIr(
        "inner_prefix",
        1,
        wk.Graph(
            (
                mk_hbm("ld_x", 4 << 20),
                wk.Ve("prep_x", 2 * 10**7, 1, SUB),
                wk.Ve("scale_x", 2 * 10**7, 1, SUB),
                wk.Dpe("mm_x", 2 * 10**9, mapping.Scalar.BF16, MAIN),
            ),
            (),
        ),
    )
    env = pg.Envelope((pg.AxisRange("Row", range(256, 257)),))
    prog = pg.build(sched, vir, env, m)
    by_n = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    assert prog.parameters.operations[by_n["ld_x"]].inner_shift
    assert prog.parameters.operations[by_n["prep_x"]].inner_shift
    assert prog.parameters.operations[by_n["scale_x"]].inner_shift
    assert not prog.parameters.operations[by_n["mm_x"]].inner_shift
    assert any(ch.shift_max == 1 for ch in prog.parameters.choices[by_n["prep_x"]])
    assert any(ch.shift_max == 1 for ch in prog.parameters.choices[by_n["scale_x"]])

    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    reg = out.certificate.regimes[0]
    shifts = {
        op.named: reg.assignment.operations[i].shift
        for i, op in enumerate(prog.parameters.operations)
    }
    assert shifts["ld_x"] == 1 and shifts["prep_x"] == 1 and shifts["scale_x"] == 1
    assert shifts["mm_x"] == 0
    src = sc.unquote(out.schedule)
    assert "x_dm_init" in src and "p_dm_init" in src and "s_vrf_init" in src
    assert "s_vrf_next" in src and "y_dm_last" in src

    r_bad = mk_run("p_dm", "prep_x", ("x_dm", "acc"), position=pos, tu=SUB)
    sched_cyc = sched.model_copy(
        update={"body": (loop.model_copy(update={"body": (r_ld, r_bad, r_sc, r_mm)}),)}
    )
    prog_cyc = pg.build(sched_cyc, vir, env, m)
    by_c = {op.named: i for i, op in enumerate(prog_cyc.parameters.operations)}
    assert prog_cyc.parameters.operations[by_c["ld_x"]].inner_shift
    assert not prog_cyc.parameters.operations[by_c["prep_x"]].inner_shift
    assert not prog_cyc.parameters.operations[by_c["scale_x"]].inner_shift


def test_three_level_untiled_untiled_tiled_middle_loop_shift() -> None:
    """`(untiled, untiled, tiled)` nest unlocks middle-loop `shift=1` (elided and hoisted)."""
    m = Machine()
    p_bg = (sc.Index(var="b"), sc.Index(var="g"))
    p_bgr = (*p_bg, sc.Index(var="r"))
    r_w = mk_run("w", "load_w", (), position=p_bg, dma=sc.Dma.TENSOR)
    r_a = mk_run("a", "load_a", ("x",), position=p_bgr, dma=sc.Dma.TENSOR).model_copy(
        update={"axes": (("Row", sc.IteratorKind.PARALLEL),)}
    )
    r_c = mk_run("o", "comp", ("a", "w"), position=p_bgr, tu=MAIN).model_copy(
        update={"axes": (("Row", sc.IteratorKind.PARALLEL),)}
    )
    r_s = mk_run("r_res", "store_o", ("o", "x"), position=p_bgr, dma=sc.Dma.TENSOR).model_copy(
        update={"axes": (("Row", sc.IteratorKind.PARALLEL),)}
    )
    e_row = mk_each(
        "Row", "rows", "r", (r_w, r_a, r_c, r_s), carry="x", init="x", bind="r_out", result="r_res"
    ).model_copy(update={"tile": 8})
    e_sub = mk_each("Sub", "subs", "g", (e_row,), carry="x", init="x", bind="s_out", result="r_out")
    e_blk = mk_each(
        "Block", "blocks", "b", (e_sub,), carry="x", init="x", bind="b_out", result="s_out"
    )
    sched = sc.ScheduleIr(
        family="u::nest3_mid_shift",
        chips=1,
        counts=(("Block", "blocks", 2), ("Sub", "subs", 3), ("Row", "rows", 32)),
        tensors=(hbm_t("x", 4096), dm_t("w", 16 << 20), dm_t("a", 4096), dm_t("o", 4096)),
        body=(e_blk,),
    )
    vir = visa.VisaIr(
        "nest3_mid_shift",
        1,
        wk.Graph(
            (
                mk_hbm("load_w", 16 << 20),
                mk_hbm("load_a", 65536),
                wk.Dpe("comp", 4 * 10**9, mapping.Scalar.BF16, MAIN),
                mk_hbm("store_o", 65536, WRITE),
            ),
            (),
        ),
    )
    for row_v in (8, 32):
        env = pg.Envelope((pg.AxisRange("Row", range(row_v, row_v + 1)),))
        prog = pg.build(sched, vir, env, m)
        w_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "load_w")
        assert max(ch.shift_max for ch in prog.parameters.choices[w_idx]) == 1
        out = search.solve(sched, vir, env, m, BUDGET)
        assert isinstance(out, search.Optimal | search.Bounded)
        assert isinstance(search.certify(out, sched, vir, env, m), Ok)
        assert out.certificate.regimes[0].assignment.operations[w_idx].shift == 1
        assert "g + Shift::<1>" in sc.unquote(out.schedule)


def test_inner_shift_never_wraps_across_outer_period_to_teleport_consumer() -> None:
    """An `inner_shift` edge never wraps by outer `st.period` to start consumer before producer."""
    m = Machine()
    p_l, p_le = (sc.Index(var="l"),), (sc.Index(var="l"), sc.Index(var="e"))
    r_pre = mk_run("m", "pre", ("x",), position=p_l, tu=MAIN)
    r_ex = mk_run("act", "exch", ("m",), position=p_le, dma=sc.Dma.TENSOR)
    r_mm = mk_run("out_dm", "proj", ("act",), position=p_le, tu=MAIN)
    r_st = mk_run("e_res", "store", ("out_dm", "o"), position=p_le, dma=sc.Dma.TENSOR)
    r_post = mk_run("x_out", "post", ("e_out",), position=p_l, tu=MAIN)
    e_in = mk_each(
        "Sub", "subs", "e", (r_ex, r_mm, r_st), carry="o", init="o", bind="e_out", result="e_res"
    )
    e_out = mk_each(
        "Layer", "layers", "l", (r_pre, e_in, r_post), carry="x", init="x",
        bind="l_out", result="x_out",
    )  # fmt: skip
    sched = sc.ScheduleIr(
        family="u::inner_shift_sound",
        chips=1,
        counts=(("Layer", "layers", 1), ("Sub", "subs", 4)),
        tensors=(
            hbm_t("x", 4096),
            hbm_t("m", 4096),
            hbm_t("o", 4096),
            hbm_t("e_res", 4096),
            hbm_t("x_out", 4096),
            dm_t("act", 65536),
            dm_t("out_dm", 65536),
        ),
        body=(e_out,),
    )
    vir = visa.VisaIr(
        "inner_shift_sound",
        1,
        wk.Graph(
            (
                wk.Dpe("pre", 4 * 10**10, mapping.Scalar.BF16, MAIN),
                mk_hbm("exch", 4 << 20),
                wk.Dpe("proj", 4 * 10**9, mapping.Scalar.BF16, MAIN),
                mk_hbm("store", 65536, WRITE),
                wk.Ve("post", 10**6, 1, MAIN),
            ),
            (),
        ),
    )
    env = pg.Envelope((pg.AxisRange("Sub", range(4, 5)),))
    prog = pg.build(sched, vir, env, m)
    by_n = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    assert prog.parameters.operations[by_n["exch"]].inner_shift
    assert not prog.parameters.operations[by_n["proj"]].inner_shift

    out = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, vir, env, m), Ok)
    asgn = out.certificate.regimes[0].assignment
    sh = asgn.shapes[0]
    assert sh.starts[by_n["proj"]].to_ticks() >= sh.starts[by_n["exch"]].to_ticks()
    assert sh.starts[by_n["proj"]].to_ticks() >= sh.ends[by_n["pre"]].to_ticks()

    ex_i, pr_i = by_n["exch"], by_n["proj"]
    cur_ex = prog.parameters.choices[ex_i][int(asgn.operations[ex_i].choice)]
    ex_ch = next(
        c.id for c in prog.parameters.choices[ex_i]
        if c.shift_max == 1 and c.bus == cur_ex.bus and c.memory == cur_ex.memory
    )  # fmt: skip
    forged_ops = tuple(
        pg.OperationChoice(dec.operation, ex_ch, 1) if dec.operation == ex_i else dec
        for dec in asgn.operations
    )
    st_t = [v.to_ticks() for v in sh.starts]
    en_t = [v.to_ticks() for v in sh.ends]
    dur_pr = en_t[pr_i] - st_t[pr_i]
    st_t[pr_i], en_t[pr_i] = 0, dur_pr
    assert st_t[pr_i] < st_t[ex_i]
    forged_sh = pg.ShapeTiming(
        0,
        sh.period,
        tuple(Duration.from_ticks(v) for v in st_t),
        tuple(Duration.from_ticks(v) for v in en_t),
        sh.prologue,
        sh.epilogue,
    )
    forged = pg.Assignment(asgn.tiles, asgn.loop_order, forged_ops, asgn.tensors, (forged_sh,))
    viol = check_assignment(prog, forged)
    assert viol is not None and "before producer" in viol.reason


def test_expand_binds_each_output_edges_and_scales_tile_mismatch() -> None:
    """`cost.expand` binds `Each.bind` edges and scales work by `Each.tile / dump_tile`."""
    m = Machine()
    r_w = mk_run("w", "load_w", (), position=(sc.Index(var="t"),), dma=sc.Dma.TENSOR)
    r_c = mk_run("y", "comp", ("w", "x"), position=(sc.Index(var="t"),), tu=MAIN).model_copy(
        update={"axes": (("Row", sc.IteratorKind.PARALLEL),)}
    )
    e_row = mk_each(
        "Row", "rows", "t", (r_w, r_c), carry="x", init="x", bind="loop_out", result="y"
    ).model_copy(update={"tile": 64})
    r_post = mk_run("z", "post", ("loop_out",), tu=MAIN)
    sched = sc.ScheduleIr(
        family="u::expand_bind_scale",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(hbm_t("x", 4096), dm_t("w", 4096), dm_t("y", 4096), hbm_t("z", 4096)),
        body=(e_row, r_post),
    )
    vir = visa.VisaIr(
        "expand_bind_scale",
        1,
        wk.Graph(
            (
                mk_hbm("load_w", 65536),
                wk.Dpe("comp", 10**9, mapping.Scalar.BF16, MAIN),
                wk.Ve("post", 10**6, 1, MAIN),
            ),
            (),
        ),
        origin_axes={"comp": {"Row": 8}},
    )
    ev = cost.expand(sched, vir, cost.Shape((("Row", 64),)))
    by_o = {e.origin: idx for idx, e in enumerate(ev.events)}
    assert (by_o["comp"], by_o["post"]) in ev.edges
    comp_ev = ev.events[by_o["comp"]].item
    w_ev = ev.events[by_o["load_w"]].item
    assert isinstance(comp_ev, wk.Dpe) and comp_ev.macs == 8 * 10**9
    assert isinstance(w_ev, wk.Hbm) and w_ev.bytes_count == 65536
    tl = cost.estimate(sched, cost.Shape((("Row", 64),)), m, visa=vir)
    sp = {s.origin: s for s in tl.spans}
    assert sp["post"].start.lower >= sp["comp"].end.lower


def test_visa_lowering_allgather_egress_trf_mac_rows_nested_for_and_intertranspose_slice0(
    tmp_path: Path,
) -> None:
    """VISA lowering enforces AllGather egress, unpadded `Dpe.rows`, nested `For`, `slice0`."""
    m = Machine(chips=4)
    ag_in = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "ChipAxis", "size": 4}},
            "InSlice": {"Broadcast": {"size": 1_000_000}},
        },
    }
    ag_out = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 4}},
            "InSlice": {"Broadcast": {"size": 4_000_000}},
        },
    }
    a2a_out = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "Peers4", "size": 4}},
            "InSlice": {"Broadcast": {"size": 1_000_000}},
        },
    }
    tu_shape = {
        "region": "Trf",
        "mappings": {
            "TrfMacRows": {
                "Modulo": {"inner": {"Symbol": {"symbol": "Row", "size": 64}}, "modulo": 8}
            },
            "InSlice": {"Broadcast": {"size": 1024}},
        },
    }
    sram_4m = {
        "region": "Sram",
        "mappings": {
            "Cluster": {"Broadcast": {"size": 2}},
            "Slice": {"Broadcast": {"size": 256}},
            "InSlice": {"Broadcast": {"size": 8192}},
        },
    }

    def dram_sram_stmt(orig: str) -> dict[str, object]:
        return {
            "metadata": {"origin": orig},
            "kind": {
                "TensorOp": {
                    "Dma": {
                        "args": {
                            "input_buffer_type": "Dram",
                            "output_buffer_type": "Sram",
                            "input_shape": ag_in,
                            "input_element_type": "Int8",
                            "output_shape": sram_4m,
                            "output_element_type": "Int8",
                        }
                    }
                }
            },
        }

    doc = {
        "launches": [["entry", {"chip": 4}]],
        "functions": {
            "entry": {
                "body": [
                    {
                        "metadata": {"origin": "ag"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Dram",
                                        "input_shape": ag_in,
                                        "input_element_type": "Int8",
                                        "output_shape": ag_out,
                                        "output_element_type": "Int8",
                                    }
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "a2a"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Dram",
                                        "input_shape": ag_in,
                                        "input_element_type": "Int8",
                                        "output_shape": a2a_out,
                                        "output_element_type": "Int8",
                                    }
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "tu_op"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "contraction_args": {
                                            "computation_shape": tu_shape,
                                            "input_element_type": "Bf16",
                                        }
                                    }
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "it_sw"},
                        "kind": {
                            "TensorOp": {
                                "StoTrf": {
                                    "args": {
                                        "sram_input_shape": sram_4m,
                                        "sram_input_element_type": "Int8",
                                        "broadcast_kind": {
                                            "InterTranspose": {
                                                "dim0_volume": 1,
                                                "dim1_volume": 8,
                                            }
                                        },
                                    }
                                }
                            }
                        },
                    },
                    {
                        "kind": {
                            "For": {
                                "begin": {"Const": {"Int": {"U64": 0}}},
                                "end": {"Const": {"Int": {"U64": 5}}},
                                "inner": [
                                    {
                                        "kind": {
                                            "For": {
                                                "begin": {"Const": {"Int": {"U64": 0}}},
                                                "end": {"Const": {"Int": {"U64": 4}}},
                                                "inner": [
                                                    dram_sram_stmt("nest_a"),
                                                    dram_sram_stmt("nest_b"),
                                                ],
                                            }
                                        }
                                    }
                                ],
                            }
                        }
                    },
                ]
            }
        },
    }
    path = tmp_path / "physics.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    ag_it = vir.by_origin("ag")[0]
    a2a_it = vir.by_origin("a2a")[0]
    assert isinstance(ag_it, wk.Link) and ag_it.bytes_count == 3_000_000
    assert isinstance(a2a_it, wk.Link) and a2a_it.bytes_count == 1_000_000
    dpe_it = vir.by_origin("tu_op")[0]
    assert isinstance(dpe_it, wk.Dpe) and dpe_it.rows is None
    sw_it = next(it for it in vir.by_origin("it_sw") if isinstance(it, wk.Switch))
    assert sw_it.slice0 == 1
    assert cost.duration(sw_it, MemoryContention.UNCONTENDED, m).midpoint.microseconds < 10.0
    nest_a = vir.by_origin("nest_a")[0]
    assert isinstance(nest_a, wk.Hbm) and nest_a.bytes_count == 1_000_000


def test_legal_units_restricts_dual_unit_to_unscaled_switch_dm_trf_transfer() -> None:
    """Only unscaled `SwitchMethod` `DmTensor`/`TrfTensor` `Transfer` receives `(Main, Sub)`."""
    sw = ly.Broadcast1(slice0=8, slice1=8)
    pos = (sc.At(step=0),)
    el = mapping.Broadcast(size=1024)
    tensors = (
        dm_t("x_dm", 4096),
        dm_t("q_dm", 4096),
        dm_t("q_dm_scales", 256),
        dm_t("mm_out", 4096),
        dm_t("add_out", 4096),
        dm_t("sw_dm", 4096),
        ly.TrfTensor(
            name="sw_trf", scalar=mapping.Scalar.BF16, chip=ONE, cluster=ONE,
            slice=ONE, lane=ONE, element=el,
        ),
        ly.VrfTensor(
            name="sc_vrf", scalar=mapping.Scalar.F32, chip=ONE, cluster=ONE,
            slice=ONE, element=el,
        ),
    )  # fmt: skip
    runs = (
        sc.Run(
            bind="q_dm", op="Transfer", named="quant_dm", position=pos,
            operands=(sc.Operand(name="x_dm"),), output="q_dm", outputs=("q_dm", "q_dm_scales"),
            exec_method=sm.DirectMethod(tu=sc.Tu.MAIN),
        ),
        sc.Run(
            bind="sc_vrf", op="Transfer", named="scale_vrf", position=pos,
            operands=(sc.Operand(name="q_dm"),), output="sc_vrf",
            exec_method=sm.SwitchMethod(tu=sc.Tu.SUB, switch=sw),
        ),
        sc.Run(
            bind="mm_out", op="Contract", named="mm_direct", position=pos,
            operands=(sc.Operand(name="q_dm"),), output="mm_out",
            exec_method=sm.DirectMethod(tu=sc.Tu.MAIN),
        ),
        sc.Run(
            bind="mm_sw", op="Contract", named="mm_switch", position=pos,
            operands=(sc.Operand(name="q_dm"),), output="mm_out",
            exec_method=sm.SwitchMethod(tu=sc.Tu.MAIN, switch=sw),
        ),
        sc.Run(
            bind="add_out", op="Add", named="add_op", position=pos,
            operands=(sc.Operand(name="x_dm"),), output="add_out",
            exec_method=sm.DirectMethod(tu=sc.Tu.MAIN),
        ),
        sc.Run(
            bind="sw_dm", op="Transfer", named="sw_dm_op", position=pos,
            operands=(sc.Operand(name="x_dm"),), output="sw_dm",
            exec_method=sm.SwitchMethod(tu=sc.Tu.MAIN, switch=sw),
        ),
        sc.Run(
            bind="sw_trf", op="Transfer", named="sw_trf_op", position=pos,
            operands=(sc.Operand(name="x_dm"),), output="sw_trf",
            exec_method=sm.SwitchMethod(tu=sc.Tu.SUB, switch=sw),
        ),
    )  # fmt: skip
    sched = sc.ScheduleIr(family="u::legal_u", chips=1, counts=(), tensors=tensors, body=runs)
    items = (
        wk.Ve("quant_dm", 10**6, 1, MAIN),
        wk.Switch("scale_vrf", 4096, 8, "Broadcast1", 8, 256, SUB),
        wk.Dpe("mm_direct", 10**8, FP8, MAIN),
        wk.Dpe("mm_switch", 10**8, FP8, MAIN),
        wk.Ve("add_op", 10**6, 1, MAIN),
        wk.Switch("sw_dm_op", 4096, 8, "Broadcast1", 8, 256, MAIN),
        wk.Switch("sw_trf_op", 4096, 8, "Broadcast1", 8, 256, SUB),
    )
    prog = pg.build(sched, visa.VisaIr("u", 1, wk.Graph(items, ())), pg.Envelope(()), Machine())
    units = {op.named: op.legal_units for op in prog.parameters.operations}
    assert units["quant_dm"] == (MAIN,)
    assert units["scale_vrf"] == (SUB,)
    assert units["mm_direct"] == (MAIN,)
    assert units["mm_switch"] == (MAIN,)
    assert units["add_op"] == (MAIN,)
    assert units["sw_dm_op"] == (MAIN, SUB)
    assert units["sw_trf_op"] == (MAIN, SUB)


def test_visa_join_rebinds_explicit_origin_map_and_loads_scoped_profile(
    tmp_path: Path,
) -> None:
    """`VisaIr.join` only rebinds via explicit `origin_map` and `Profile.load` reads `op:{id}`."""
    sp_a = (CallerSpan("unit.rs", 2, 4),)
    sp_b = (CallerSpan("unit.rs", 3, 4),)
    items = (
        mk_hbm("raw_w", 65536),
        wk.Dpe("raw_y", 10**8, FP8, MAIN),
    )
    edges = (wk.Edge("raw_w", "raw_y", "data"),)
    allocs = (
        wk.Allocation("raw_w", wk.MemorySpace.DM, 65536, 65536),
        wk.Allocation("raw_y", wk.MemorySpace.DM, 4096, 4096),
    )
    raw = visa.VisaIr("piped", 1, wk.Graph(items, edges, allocs), caller_spans=(sp_a, sp_b))
    runs = (
        mk_run("noop_0", "noop_0"),
        mk_run("load_w", "load_w", dma=sc.Dma.TENSOR),
        mk_run("comp_y", "comp_y", ("load_w",), tu=sc.Tu.MAIN),
    )
    assert raw.join(runs) == raw
    omap: dict[tuple[str, int] | str, str] = {"raw_w": "load_w", "raw_y": "comp_y"}
    joined = raw.join(runs, origin_map=omap)
    assert len(joined.by_origin("load_w")) == 1
    assert len(joined.by_origin("comp_y")) == 1
    assert len(joined.by_origin("noop_0")) == 0
    assert wk.Edge("load_w", "comp_y", "data") in joined.graph.edges
    assert len([a for a in joined.graph.allocations if a.origin == "load_w"]) == 1
    assert joined.join(runs) == joined

    dram = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Element": {"Symbol": {"symbol": "Row", "size": 16}},
        },
    }
    doc = {
        "functions": {
            "f": {
                "body": [
                    {
                        "metadata": {"operator": {"scopes": ["op:0"]}},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Dram",
                                        "input_shape": dram,
                                        "input_element_type": "Bfloat16",
                                        "output_shape": dram,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 1,
                                    "output": 2,
                                }
                            }
                        },
                    }
                ]
            }
        }
    }
    p = tmp_path / "scoped.visa.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    prof = visa.Profile.load(p)
    assert isinstance(prof, Ok)
    assert set(prof.value.steps) == {sc.StepId(0)}


def test_vrf_slice_allocated_and_scaled_scratch_prunes_upward_tiles(tmp_path: Path) -> None:
    """`sram_alloc` populates VRF/TRF `slice_allocated`, and scaled VRF scratch prunes OOM tiles."""
    vrf_sh = {
        "region": "Vrf",
        "mappings": {"InSlice": {"Symbol": {"symbol": "Tile512", "size": 2048}}},
    }
    trf_sh = {
        "region": "Trf",
        "mappings": {"InSlice": {"Symbol": {"symbol": "Tile512", "size": 4096}}},
    }
    doc = {
        "launches": [["entry", {"chip": 1}]],
        "functions": {
            "entry": {
                "body": [
                    {
                        "metadata": {"origin": "norm_op"},
                        "kind": {"Decl": {"var": 1, "shape": vrf_sh, "element_type": "Bfloat16"}},
                    },
                    {
                        "metadata": {"origin": "norm_op"},
                        "kind": {"Decl": {"var": 2, "shape": trf_sh, "element_type": "Bfloat16"}},
                    },
                ]
            }
        },
    }
    path = tmp_path / "vrf_slice.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vrf_a = next(a for a in loaded.value.graph.allocations if a.memory is wk.MemorySpace.VRF)
    trf_a = next(a for a in loaded.value.graph.allocations if a.memory is wk.MemorySpace.TRF)
    assert vrf_a.slice_allocated == 4096 and trf_a.slice_allocated == 8192

    row = mapping.Symbol(symbol="Tile512", size=512)
    out_dm = ly.DmTensor(
        name="y", scalar=mapping.Scalar.BF16, chip=ONE, cluster=mapping.Broadcast(size=2),
        slice=mapping.Broadcast(size=256), element=row,
    )  # fmt: skip
    run = sc.Run(
        bind="y", op="Norm<Tile512>", named="norm_op", position=(sc.Index(var="t"),),
        operands=(), output="y", axes=(("Row", sc.IteratorKind.PARALLEL),), tu=sc.Tu.MAIN,
    )  # fmt: skip
    loop = mk_each("Row", "rows", "t", (run,), tile=512, carry="y", init="y", bind="o", result="y")
    sched = sc.ScheduleIr(
        family="u::vrf_tile", chips=1, counts=(("Row", "rows", 2048),),
        tensors=(out_dm,), body=(loop,),
    )  # fmt: skip
    vir = visa.VisaIr(
        "vrf_tile",
        1,
        wk.Graph(
            (wk.Ve("norm_op", 10**6, 1, MAIN),),
            (),
            (wk.Allocation("norm_op", wk.MemorySpace.VRF, 4096, 4096, ("Tile512",), 4096),),
        ),
        origin_axes={"norm_op": {"Tile512": 512}},
    )
    env = pg.Envelope((pg.AxisRange("Row", range(1, 2049)),))
    m = Machine()
    raw_cands = pg.loops.tile_candidates(loop, env, 1, 8, {"y": out_dm})
    assert 1024 in raw_cands
    pruned = pg.loops.prune_vrf_tiles(loop, raw_cands, vir, m.chip.cluster.pe.sram.vrf_usable)
    assert 512 in pruned and 1024 not in pruned and 2048 not in pruned
    prog = pg.build(sched, vir, env, m)
    assert all(t <= 512 for _, dom in prog.variables.tile_domains for t in dom)
    vrf_at_256 = [c.costs[0].vrf for c in prog.parameters.choices[0] if c.tile == 256]
    vrf_at_512 = [c.costs[0].vrf for c in prog.parameters.choices[0] if c.tile == 512]
    assert vrf_at_256 and vrf_at_512 and min(vrf_at_256) == 2048 and min(vrf_at_512) == 4096


def test_partition_sweep_skips_spurious_dm_capacity_split_in_fixed_tile_regime() -> None:
    """`evaluate_axis` never sets `is_cap=True` when `lower_mems` stays DM/SRAM-feasible."""
    row = mapping.Symbol(symbol="Tile8", size=8)
    out_dm = ly.DmTensor(
        name="y", scalar=mapping.Scalar.BF16, chip=ONE, cluster=ONE, slice=ONE, element=row
    )
    run = sc.Run(
        bind="y", op="Work<Tile8>", named="w_op", position=(sc.Index(var="t"),),
        operands=(), output="y", axes=(("Row", sc.IteratorKind.PARALLEL),), tu=sc.Tu.MAIN,
    )  # fmt: skip
    loop = mk_each("Row", "rows", "t", (run,), tile=8, carry="y", init="y", bind="o", result="y")
    sched = sc.ScheduleIr(
        family="u::fixed_tile", chips=1, counts=(("Row", "rows", 8),),
        tensors=(out_dm,), body=(loop,),
    )  # fmt: skip
    vir = visa.VisaIr("u", 1, wk.Graph((wk.Ve("w_op", 10**6, 1, MAIN),), ()))
    env = pg.Envelope((pg.AxisRange("Row", range(1, 9)),))
    m = Machine()
    ctx = part_sweep.SweepContext(sched, vir, env, pg.resolve_target(m), 0)
    p_lo, p_hi = ctx.build_at(sched, 1, False), ctx.build_at(sched, 8, False)
    dm_ch = next(c for c in p_lo.parameters.choices[0] if c.memory is wk.MemorySpace.DM)
    hbm_ch = next(c for c in p_hi.parameters.choices[0] if c.memory is wk.MemorySpace.HBM)

    def mk_asgn(cid: pg.ChoiceId) -> pg.Assignment:
        st = pg.ShapeTiming(0, Duration(10.0), (Duration.ZERO,), (Duration(10.0),))
        return pg.Assignment((("Row", 8),), ("Row",), (pg.OperationChoice(0, cid, 0),), (), (st,))

    ev = part_sweep.evaluate_axis(
        ctx, (sched, p_lo, mk_asgn(dm_ch.id)), (sched, p_hi, mk_asgn(hbm_ch.id)), False, 0.03
    )
    assert not ev.is_cap


def test_cost_subtile_guard_auto_join_cm3_cm1_cm5_and_cm7(tmp_path: Path) -> None:
    """Locks sub-tile scaling guard, `cost.estimate` auto-join, CM-3, CM-1, CM-5, and CM-7."""
    m = Machine()
    t64 = mapping.Symbol(symbol="Tile64", size=64)
    dm64 = ly.DmTensor(
        name="y", scalar=mapping.Scalar.BF16, chip=ONE, cluster=mapping.Broadcast(size=2),
        slice=mapping.Broadcast(size=256), element=t64,
    )  # fmt: skip
    r_sub = sc.Run(
        bind="y", op="Contract", named="mm_sub", position=(sc.Index(var="t"), sc.Index(var="o")),
        operands=(), output="y",
        axes=(("Row", sc.IteratorKind.PARALLEL), ("OutTile", sc.IteratorKind.PARALLEL)),
        tu=sc.Tu.MAIN,
    )  # fmt: skip
    e_ot = mk_each("OutTile", "ots", "o", (r_sub,), carry="y", init="y", bind="ot_o", result="y")
    e_row = mk_each(
        "Row", "rows", "t", (e_ot,), tile=256, carry="y", init="y", bind="r_o", result="ot_o"
    )
    s_sub = sc.ScheduleIr(
        family="u::subtile", chips=1, counts=(("Row", "rows", 256), ("OutTile", "ots", 4)),
        tensors=(dm64,), body=(e_row,),
    )  # fmt: skip
    v_raw = visa.VisaIr(
        "sub",
        1,
        wk.Graph((wk.Dpe("mm_sub", 10**9, FP8, MAIN),), ()),
        origin_axes={"mm_sub": {"Tile64": 64}},
    )
    sh256 = cost.Shape((("Row", 256), ("OutTile", 4)))
    tl = cost.estimate(s_sub, sh256, m, visa=v_raw)
    assert len(tl.spans) == 4
    assert tile_ratios(s_sub, v_raw, {"Row": 256, "OutTile": 4}) == {}
    one_dpe = cost.duration(wk.Dpe("x", 10**9, FP8, MAIN), MemoryContention.UNCONTENDED, m)
    assert tl.total.midpoint.microseconds == pytest.approx(
        4 * one_dpe.midpoint.microseconds, rel=0.05
    )

    r_q64 = sc.Run(
        bind="y", op="Contract<Tile64>", named="mm64", position=(sc.Index(var="t"),),
        operands=(), output="y", axes=(("Row", sc.IteratorKind.PARALLEL),), tu=sc.Tu.MAIN,
    )  # fmt: skip
    e_q64 = mk_each(
        "Row", "rows", "t", (r_q64,), tile=64, carry="y", init="y", bind="o", result="y"
    )
    s_q64 = sc.ScheduleIr(
        family="u::cm3", chips=1, counts=(("Row", "rows", 512),), tensors=(dm64,), body=(e_q64,)
    )
    v_d512 = visa.VisaIr(
        "d512",
        1,
        wk.Graph((wk.Dpe("mm64", 8 * 10**9, FP8, MAIN),), ()),
        origin_axes={"mm64": {"Tile64": 512}},
    )
    prog_cm3 = pg.build(s_q64, v_d512, pg.Envelope((pg.AxisRange("Row", range(512, 513)),)), m)
    d_512 = min(
        c.costs[0].duration.midpoint.microseconds
        for c in prog_cm3.parameters.choices[0]
        if c.tile == 512
    )
    ref_512 = cost.duration(wk.Dpe("x", 8 * 10**9, FP8, MAIN), MemoryContention.UNCONTENDED, m)
    assert d_512 == pytest.approx(ref_512.midpoint.microseconds, rel=0.05)

    cm5_sram = wk.Sram("cp", 4 * 1024 * 1024, 2, False, active_slices=64, cross_pe=True)
    cm5_full = wk.Sram("cp", 4 * 1024 * 1024, 8, False, active_slices=512, cross_pe=True)
    assert cost.duration(cm5_sram, MemoryContention.UNCONTENDED, m) == cost.duration(
        cm5_full, MemoryContention.UNCONTENDED, m
    )

    sram_in = {
        "region": "Sram",
        "mappings": {
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 256}},
            "InSlice": {
                "Pair": {
                    "left": {
                        "Stride": {
                            "inner": {"Symbol": {"symbol": "Tile512", "size": 512}},
                            "stride": 16,
                        }
                    },
                    "right": {
                        "Modulo": {
                            "inner": {"Symbol": {"symbol": "Hidden", "size": 5632}},
                            "modulo": 352,
                        }
                    },
                }
            },
        },
    }
    dram_out = {
        "region": "Dram",
        "mappings": {
            "InSlice": {
                "Pair": {
                    "left": {"Symbol": {"symbol": "Tile512", "size": 512}},
                    "right": {"Symbol": {"symbol": "Hidden", "size": 5632}},
                }
            }
        },
    }
    doc = {
        "launches": [["entry", {"chip": 1}]],
        "functions": {
            "entry": {
                "body": [
                    {
                        "kind": {
                            "For": {
                                "begin": {"Const": {"Int": {"U64": 0}}},
                                "end": {"Const": {"Int": {"U64": 16}}},
                                "extent": {
                                    "BinaryOp": ["Sub", {"Var": 1}, {"Const": {"Int": {"I32": 1}}}]
                                },
                                "inner": [
                                    {
                                        "metadata": {"origin": "u64_loop"},
                                        "kind": {
                                            "TensorOp": {
                                                "Dma": {
                                                    "args": {
                                                        "input_buffer_type": "Sram",
                                                        "output_buffer_type": "Dram",
                                                        "input_shape": sram_in,
                                                        "input_element_type": "Bfloat16",
                                                        "output_shape": dram_out,
                                                        "output_element_type": "Bfloat16",
                                                    }
                                                }
                                            }
                                        },
                                    }
                                ],
                            }
                        }
                    }
                ]
            }
        },
    }
    p = tmp_path / "cm1_cm7.visa.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(p)
    assert isinstance(loaded, Ok)
    it = loaded.value.by_origin("u64_loop")[0]
    assert isinstance(it, wk.Hbm)
    assert it.burst == 704
    assert it.bytes_count == 16 * 2 * 256 * 32 * 352 * 2


def test_post_loop_each_bind_and_tuple_unpack_enforce_precedence_edges() -> None:
    """Post-loop consumers reading `Each.bind` (scalar or tuple-unpacked) get `dep` edges."""
    r_store = sc.Run(
        bind="store_o", op="Store", named="store_o", position=(sc.Index(var="t"),),
        operands=(), output="o_hbm", dma=sc.Dma.TENSOR,
    )  # fmt: skip
    loop1 = mk_each(
        "Row", "rows", "t", (r_store,), tile=64, carry="o_hbm", init="o_hbm",
        bind="e_out", result="store_o",
    )  # fmt: skip
    r_post1 = sc.Run(
        bind="add_norm", op="Add", named="add_norm", position=(sc.At(step=1),),
        operands=(sc.Operand(name="e_out"),), output="y_out", tu=sc.Tu.MAIN,
    )  # fmt: skip
    s1 = sc.ScheduleIr(
        family="u::alias1",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(hbm_t("o_hbm", 4096), dm_t("y_out", 4096)),
        body=(loop1, r_post1),
    )
    v1 = visa.VisaIr(
        "a1",
        1,
        wk.Graph((mk_hbm("store_o", 4 << 20), wk.Ve("add_norm", 10**6, 1, MAIN)), ()),
    )
    p1 = pg.build(s1, v1, pg.Envelope((pg.AxisRange("Row", range(64, 65)),)), Machine())
    by_n1 = {op.named: i for i, op in enumerate(p1.parameters.operations)}
    deps1 = {
        (e.producer, e.consumer)
        for e in p1.laws
        if isinstance(e, pg.law.Precedence) and e.distance == 0
    }
    assert (by_n1["store_o"], by_n1["add_norm"]) in deps1

    r_ld = sc.Run(
        bind="ld_next", op="Load", named="ld_next", position=(sc.Index(var="t"),),
        operands=(), output="ld_next", dma=sc.Dma.TENSOR,
    )  # fmt: skip
    loop2 = mk_each(
        "Row", "rows", "t", (r_store, r_ld), tile=64, carry="(o_hbm, ld)",
        init="(o_hbm, ld_init)", bind="(t_out, _)", result="(store_o, ld_next)",
    )  # fmt: skip
    r_post2 = sc.Run(
        bind="post", op="Add", named="post", position=(sc.At(step=1),),
        operands=(sc.Operand(name="t_out"),), output="y_out", tu=sc.Tu.MAIN,
    )  # fmt: skip
    s2 = sc.ScheduleIr(
        family="u::alias2",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(hbm_t("o_hbm", 4096), dm_t("ld_next", 4096), dm_t("y_out", 4096)),
        body=(loop2, r_post2),
    )
    v2 = visa.VisaIr(
        "a2",
        1,
        wk.Graph(
            (mk_hbm("store_o", 4 << 20), mk_hbm("ld_next", 4096), wk.Ve("post", 10**6, 1, MAIN)),
            (),
        ),
    )
    p2 = pg.build(s2, v2, pg.Envelope((pg.AxisRange("Row", range(64, 65)),)), Machine())
    by_n2 = {op.named: i for i, op in enumerate(p2.parameters.operations)}
    deps2 = {
        (e.producer, e.consumer)
        for e in p2.laws
        if isinstance(e, pg.law.Precedence) and e.distance == 0
    }
    assert (by_n2["store_o"], by_n2["post"]) in deps2


def test_elided_1trip_indexed_calls_keep_first_and_verify() -> None:
    """Eliding a 1-trip tiled loop preserves `At(step=0)` on `*_at` calls and verifies `Ok`."""
    t8 = mapping.Symbol(symbol="Tile8", size=8)
    x_hbm = ly.HbmTensor(name="x", scalar=mapping.Scalar.BF16, chip=ONE, element=t8)
    y_dm = ly.DmTensor(
        name="y", scalar=mapping.Scalar.BF16, chip=ONE, cluster=ONE, slice=ONE, element=t8
    )
    r_ld = sc.Run(
        bind="y", op="Load", named="ld_x", position=(sc.Index(var="b"), sc.Index(var="t")),
        operands=(sc.Operand(name="x"),), output="y", axes=(("Row", sc.IteratorKind.PARALLEL),),
        call="run_at", exec_method=sm.TdmaMethod(),
    )  # fmt: skip
    r_st = sc.Run(
        bind="x_o", op="Store", named="st_x", position=(sc.Index(var="b"), sc.Index(var="t")),
        operands=(sc.Operand(name="x"), sc.Operand(name="y")), output="x_o",
        axes=(("Row", sc.IteratorKind.PARALLEL),), call="write_at", exec_method=sm.TdmaMethod(),
    )  # fmt: skip
    inner = mk_each(
        "Row", "rows", "t", (r_ld, r_st), tile=8, carry="x", init="x", bind="t_out", result="x_o"
    )
    outer = mk_each(
        "Batch",
        "batches",
        "b",
        (inner,),
        tile=None,
        carry="x",
        init="x",
        bind="out",
        result="t_out",
    )
    sched = sc.ScheduleIr(
        family="u::elide_at", chips=1, counts=(("Batch", "batches", 2), ("Row", "rows", 8)),
        tensors=(x_hbm, y_dm), body=(outer,),
    )  # fmt: skip
    vir = visa.VisaIr(
        "u",
        1,
        wk.Graph((mk_hbm("ld_x", 4096), mk_hbm("st_x", 4096)), (wk.Edge("ld_x", "st_x", "d"),)),
    )
    env = pg.Envelope((pg.AxisRange("Row", range(1, 9)),))
    m = Machine()
    res = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(res, search.Optimal | search.Bounded)
    assert isinstance(search.certify(res, sched, vir, env, m), Ok)
    rs = sc.unquote(res.schedule)
    assert ".run_at((b, First)," in rs
    assert ".write_at((b, First)," in rs


def test_tu_inter_slice_f32_scratchpad_scales_with_cand_tile(tmp_path: Path) -> None:
    """Inter-slice `Tu` contraction emits `f32` scratchpad scaled by `Tile<N>` ratio."""
    t8 = {"Symbol": {"symbol": "Tile8", "size": 8}}
    ca_part = {
        "Pair": {
            "left": {"Broadcast": {"size": 4}},
            "right": {
                "Padding": {"inner": {"Broadcast": {"size": 40}}, "padding": 64, "kind": "Top"}
            },
        }
    }
    out_part = {
        "Pair": {
            "left": {"Broadcast": {"size": 4}},
            "right": {
                "Padding": {"inner": {"Broadcast": {"size": 1}}, "padding": 64, "kind": "Top"}
            },
        }
    }
    in_sl = {"Pair": {"left": t8, "right": {"Broadcast": {"size": 1280}}}}
    doc = {
        "functions": {
            "f": {
                "body": [
                    {
                        "metadata": {"origin": "mm_op"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "contraction_args": {
                                            "computation_shape": {
                                                "region": "Sram",
                                                "mappings": {
                                                    "Cluster": {"Broadcast": {"size": 2}},
                                                    "Partitioning": ca_part,
                                                    "InSlice": in_sl,
                                                },
                                            },
                                            "output_shape": {
                                                "region": "Sram",
                                                "mappings": {
                                                    "Cluster": {"Broadcast": {"size": 2}},
                                                    "Partitioning": ca_part,
                                                    "InSlice": in_sl,
                                                },
                                            },
                                            "input_element_type": "Float8E4M3",
                                        },
                                        "output_shape": {
                                            "region": "Sram",
                                            "mappings": {
                                                "Cluster": {"Broadcast": {"size": 2}},
                                                "Partitioning": out_part,
                                                "InSlice": in_sl,
                                            },
                                        },
                                        "output_element_type": "BFloat16",
                                    },
                                    "output": {"Fresh": 1},
                                }
                            }
                        },
                    },
                    {"metadata": {"origin": "ret"}, "kind": {"Return": {"values": [1]}}},
                ]
            }
        }
    }
    p = tmp_path / "isr.visa.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    vir = visa.load(p)
    assert isinstance(vir, Ok)
    v = vir.value
    assert v.origin_peak_dm["mm_op"] >= 20 * 1024 * 1024
    dm_s64 = DmScale(frozenset({"row", "tile8"}), 8.0, False, 0, cand_tile=64)
    _, scr_chip = dm_s64.footprint(v, "mm_op", v.group_allocs().get("mm_op", ()), wk.MemorySpace.DM)
    _, scr_sl = dm_s64.footprint(
        v, "mm_op", v.group_allocs().get("mm_op", ()), wk.MemorySpace.DM, per_slice=True
    )
    assert scr_chip >= 160 * 1024 * 1024
    assert scr_sl == 320 * 1024


def test_dm_tensor_per_chip_size_counts_active_unpadded_slices() -> None:
    """Padded slice/cluster dims contribute active unpadded slices to `DmTensor.per_chip_size()`."""
    hidden = mapping.Symbol(symbol="Hidden", size=5120)
    inter = mapping.Symbol(symbol="Inter", size=4352)
    w = ly.DmTensor(
        name="w",
        scalar=FP8,
        chip=mapping.Symbol(symbol="ChipAxis", size=2),
        cluster=mapping.Padding(
            inner=mapping.Broadcast(size=1), padding=2, padding_kind=mapping.PaddingKind.TOP
        ),
        slice=mapping.Pair(
            left=mapping.Stride(inner=hidden, stride=1280),
            right=mapping.Padding(
                inner=mapping.Stride(inner=inter, stride=128),
                padding=64,
                padding_kind=mapping.PaddingKind.TOP,
            ),
        ),
        element=mapping.Pair(
            left=mapping.Modulo(inner=hidden, modulo=1280),
            right=mapping.Modulo(inner=inter, modulo=128),
        ),
    )
    assert w.slice_size() == 1280 * 128
    assert w.per_chip_size() == 1 * (4 * 34) * (1280 * 128)


def test_contraction_realizations_infers_reduction_axes_from_tensors() -> None:
    """When `Run.axes` omits `REDUCTION`, `contraction_realizations` infers `(act & wt) - out`."""
    row = mapping.Symbol(symbol="Row", size=64)
    k_ax = mapping.Symbol(symbol="KDim", size=1024)
    n_ax = mapping.Symbol(symbol="NDim", size=512)
    act = ly.DmTensor(
        name="a", scalar=FP8, chip=ONE, cluster=mapping.Broadcast(size=2),
        slice=mapping.Broadcast(size=64), element=mapping.Pair(left=row, right=k_ax),
    )  # fmt: skip
    wt = ly.DmTensor(
        name="w", scalar=FP8, chip=ONE, cluster=mapping.Broadcast(size=2),
        slice=mapping.Broadcast(size=64), element=mapping.Pair(left=n_ax, right=k_ax),
    )  # fmt: skip
    out = ly.DmTensor(
        name="y", scalar=mapping.Scalar.BF16, chip=ONE, cluster=mapping.Broadcast(size=2),
        slice=mapping.Broadcast(size=64), element=mapping.Pair(left=row, right=n_ax),
    )  # fmt: skip
    run = sc.Run(
        bind="y", op="Contract", named="mm", position=(sc.At(step=0),),
        operands=(sc.Operand(name="a"), sc.Operand(name="w")), output="y",
        axes=(("Row", sc.IteratorKind.PARALLEL),), tu=sc.Tu.MAIN,
    )  # fmt: skip
    reals = spacetime.contraction_realizations(
        run,
        {"a": act, "w": wt, "y": out},
        [{"Row": 64, "KDim": 1024, "NDim": 512}],
        Machine(),
        True,
    )
    assert len(reals) >= 4


def test_csp_wrap_fastpath_hints_and_cycle_sanitization() -> None:
    """Verifies `break_cycles`, `acyclic_edges`, and `shift_diff in {0,1}` wrap feasibility."""
    acyc = break_cycles([("a", "b"), ("b", "c"), ("c", "a"), ("b", "b")])
    assert acyc == (("a", "b"), ("b", "c"))
    ed = visa.acyclic_edges(
        (wk.Edge("a", "b", "d"), wk.Edge("b", "a", "d"), wk.Edge("a", "a", "d"))
    )
    assert ed == (wk.Edge("a", "b", "d"),)
    spec = opt.CspSpec(
        num_ops=2,
        num_shapes=1,
        choice_shift_max=((0, 1), (0, 1)),
        shape_floors=(10,),
        durations=(
            opt.CspDuration("d0", 0, 0, ((0, 10), (1, 10))),
            opt.CspDuration("d1", 1, 0, ((0, 10), (1, 10))),
        ),
        precedences=(
            opt.CspPrecedence("p01", 0, 1, 0, 0, opt.ShiftScope.BOTH),
            opt.CspPrecedence("iexit", 0, 1, 0, 0, opt.ShiftScope.CONSUMER),
        ),
        capacities=(
            opt.CspCapacity(
                "cap_dm",
                0,
                120,
                (opt.CspDemand(0, (0, 1), 60, choice=1, wrap=True, operation=0),),
                True,
            ),
        ),
        allowed=(opt.CspAllowed("pin0", (0,), ((1,),)),),
        budget_seconds=2.0,
        hint_choices=(1, 0),
        deferred_ops=frozenset({0}),
        inner_shift_ops=frozenset({0}),
    )
    res = opt.solve_csp(spec)
    assert isinstance(res, opt.CspOptimal | opt.CspFeasible)
    assert res.shifts == (1, 0)
    assert res.shapes[0].ends[0] <= res.shapes[0].starts[1]


def test_redistribute_cross_chip_live_link_and_vau_pricing(tmp_path: Path) -> None:
    """`TensorDmaSramRedistribute` distinguishes cross-chip `Link`, intra-cluster, and VAU SFU."""
    pad_sl = {"Padding": {"inner": {"Broadcast": {"size": 32}}, "padding": 256, "kind": "Top"}}
    in_sl = {"Broadcast": {"size": 4096}}
    doc = {
        "functions": {
            "f": {
                "body": [
                    {
                        "metadata": {"origin": "xchip"},
                        "kind": {
                            "TensorOp": {
                                "TensorDmaSramRedistribute": {
                                    "args": {
                                        "output_shape": {
                                            "region": "Sram",
                                            "mappings": {
                                                "Cluster": {"Broadcast": {"size": 2}},
                                                "Partitioning": pad_sl,
                                                "InSlice": in_sl,
                                            },
                                        },
                                        "output_element_type": "BFloat16",
                                        "sources": [
                                            {"placement": {"chip": 1, "cluster": 0}},
                                            {"placement": {"chip": 1, "cluster": 1}},
                                            {"placement": {"chip": 0, "cluster": 0}},
                                            {"placement": {"chip": 0, "cluster": 1}},
                                        ],
                                    }
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "intracl"},
                        "kind": {
                            "TensorOp": {
                                "TensorDmaSramRedistribute": {
                                    "args": {
                                        "output_shape": {
                                            "region": "Sram",
                                            "mappings": {
                                                "Cluster": {"Broadcast": {"size": 2}},
                                                "Partitioning": pad_sl,
                                                "InSlice": in_sl,
                                            },
                                        },
                                        "output_element_type": "BFloat16",
                                        "sources": [
                                            {"placement": {"chip": 0, "cluster": 0}},
                                            {"placement": {"chip": 0, "cluster": 1}},
                                            {"placement": {"chip": 1, "cluster": 0}},
                                            {"placement": {"chip": 1, "cluster": 1}},
                                        ],
                                    }
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "vau_sfu"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "ve_args": {
                                            "vau": {
                                                "input_shape": {
                                                    "shape": [
                                                        [
                                                            "InSlice",
                                                            [{"Axis": {"axis": {"size": 4096}}}],
                                                        ],
                                                        [
                                                            "Cluster",
                                                            [{"Axis": {"axis": {"size": 2}}}],
                                                        ],
                                                    ]
                                                },
                                                "float_cluster": [{"op": "Exp"}, {"op": "MulF"}],
                                                "local_reduce": {"op": "AddF"},
                                            }
                                        },
                                        "output_element_type": "BFloat16",
                                    }
                                }
                            }
                        },
                    },
                ]
            }
        },
        "launches": [["f", {"chip": 2}]],
    }
    p = tmp_path / "redist.visa.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    vir = visa.load(p)
    assert isinstance(vir, Ok)
    by_o = {it.origin: it for it in vir.value.graph.items}
    xc = by_o["xchip"]
    assert isinstance(xc, wk.Link) and xc.kind is wk.LinkKind.CHIP_SYNC
    assert xc.bytes_count == 2 * 32 * 4096 * 2
    ic = by_o["intracl"]
    assert isinstance(ic, wk.Sram) and not ic.cross_cluster
    sfu = by_o["vau_sfu"]
    assert isinstance(sfu, wk.Ve) and sfu.sfu_ops == 1 and sfu.reduce_stages == 1
    m = Machine()
    sfu_us = cost.duration(sfu, MemoryContention.UNCONTENDED, m).midpoint.microseconds
    lin_us = cost.duration(
        wk.Ve("lin", 8192, 0, MAIN), MemoryContention.UNCONTENDED, m
    ).midpoint.microseconds
    assert sfu_us > lin_us * 3.0


def test_switch_configs_rejects_padding_slice_replication_and_time_mismatch() -> None:
    """`switch.configs()` rejects pure slice-replication multicast and time-mismatched switches."""
    m = Machine()
    sizes = {"Hidden": 4096, "Tile8": 8}
    hid = mapping.Symbol(symbol="Hidden", size=4096)
    tile = mapping.Symbol(symbol="Tile8", size=8)
    s_hid = mapping.Stride(inner=hid, stride=128)
    pad8 = mapping.Padding(inner=ONE, padding=8)
    elem = mapping.Pair(left=tile, right=mapping.Modulo(inner=hid, modulo=128))
    src_sl = mapping.Pair(left=s_hid, right=pad8)
    dst_sl = mapping.Pair(left=mapping.Broadcast(size=8), right=s_hid)
    assert switch.configs(switch.SliceDelta(src_sl, elem, dst_sl, elem), sizes, m) == ()
    src_t = ly.DmTensor(
        name="x",
        scalar=FP8,
        chip=ONE,
        cluster=mapping.Broadcast(size=2),
        slice=src_sl,
        element=elem,
    )
    dst_t = ly.DmTensor(
        name="y",
        scalar=FP8,
        chip=ONE,
        cluster=mapping.Broadcast(size=2),
        slice=dst_sl,
        element=elem,
    )
    alts = Transfer(src_t, dst_t).alternatives(sizes, m).items
    assert len(alts) == 1 and alts[0].kind is TransferKind.HBM_MULTICAST

    real_in = mapping.Modulo(inner=hid, modulo=8)
    legal_tb = switch.configs(
        switch.SliceDelta(
            mapping.Pair(left=s_hid, right=real_in),
            elem,
            dst_sl,
            mapping.Pair(left=elem, right=real_in),
        ),
        sizes,
        m,
    )
    assert any(isinstance(cfg, ly.TransposedBroadcast1) for cfg, _ in legal_tb)
    bad_tr = switch.configs(
        switch.SliceDelta(
            mapping.Pair(left=s_hid, right=real_in),
            elem,
            mapping.Pair(left=real_in, right=s_hid),
            mapping.Pair(left=elem, right=real_in),
        ),
        sizes,
        m,
    )
    assert not any(isinstance(cfg, ly.Transpose) for cfg, _ in bad_tr)


def test_cost_estimate_preserves_origin_attribution_on_reordered_schedule() -> None:
    """`cost.estimate()` keeps exact per-origin VISA attribution on reordered schedules."""
    m = Machine()
    r_a = mk_run("a", "op_a", (), tu=sc.Tu.MAIN)
    r_b = mk_run("b", "op_b", (), tu=sc.Tu.MAIN)
    orig_sched = sc.ScheduleIr(
        family="u::orig_order",
        chips=1,
        counts=(),
        tensors=(dm_t("a", 4096), dm_t("b", 4096)),
        body=(r_a, r_b),
    )
    reordered_sched = orig_sched.model_copy(update={"body": (r_b, r_a)})
    sp_a = (CallerSpan("missing_sched.rs", 10, 4),)
    sp_b = (CallerSpan("missing_sched.rs", 20, 4),)
    raw_visa = visa.VisaIr(
        "reord",
        1,
        wk.Graph(
            (
                wk.Dpe("missing_sched.rs:10", 10**6, FP8, MAIN),
                wk.Dpe("missing_sched.rs:20", 10**10, FP8, MAIN),
                wk.Ve("missing_sched.rs:20", 4 * 10**6, 1, MAIN),
            ),
            (),
        ),
        caller_spans=(sp_a, sp_b, sp_b),
    )
    joined_visa = raw_visa.join(
        (r_a, r_b),
        origin_map={"missing_sched.rs:10": "op_a", "missing_sched.rs:20": "op_b"},
    )
    sh = cost.Shape(())
    tl_orig = cost.estimate(orig_sched, sh, m, visa=joined_visa)
    tl_reord = cost.estimate(reordered_sched, sh, m, visa=joined_visa)
    by_orig = {nm: sum(1 for sp in tl_orig.spans if sp.origin == nm) for nm in ("op_a", "op_b")}
    by_reord = {nm: sum(1 for sp in tl_reord.spans if sp.origin == nm) for nm in ("op_a", "op_b")}
    assert by_orig == {"op_a": 1, "op_b": 2}
    assert by_reord == by_orig
    dur_orig = {
        nm: sum(
            sp.end.midpoint.microseconds - sp.start.midpoint.microseconds
            for sp in tl_orig.spans
            if sp.origin == nm
        )
        for nm in ("op_a", "op_b")
    }
    dur_reord = {
        nm: sum(
            sp.end.midpoint.microseconds - sp.start.midpoint.microseconds
            for sp in tl_reord.spans
            if sp.origin == nm
        )
        for nm in ("op_a", "op_b")
    }
    assert dur_reord["op_a"] == pytest.approx(dur_orig["op_a"], rel=1e-6)
    assert dur_reord["op_b"] == pytest.approx(dur_orig["op_b"], rel=1e-6)
    assert dur_reord["op_b"] > dur_reord["op_a"] * 10.0
    assert len(cost.expand(reordered_sched, raw_visa, sh).events) == 0


def test_visa_trf_vrf_ssa_peak_blocks_cross_op_trf_overlap(tmp_path: Path) -> None:
    """Two concurrent 32 KiB TRF defs inside one op block overlapping a 32 KiB TrfTensor."""
    trf_32k = {
        "region": "Trf",
        "mappings": {
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 256}},
            "InSlice": {"Broadcast": {"size": 16384}},
        },
    }
    doc: dict[str, object] = {
        "launches": [["entry", {"chip": 1}]],
        "functions": {
            "entry": {
                "body": [
                    {
                        "metadata": {"origin": "composite"},
                        "kind": {
                            "Decl": {"var": 1, "shape": trf_32k, "element_type": "Bfloat16"},
                        },
                    },
                    {
                        "metadata": {"origin": "composite"},
                        "kind": {
                            "Decl": {"var": 2, "shape": trf_32k, "element_type": "Bfloat16"},
                        },
                    },
                    {
                        "metadata": {"origin": "composite"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {"inputs": [1, 2], "output": 3, "args": {}},
                            }
                        },
                    },
                ]
            }
        },
    }
    p = tmp_path / "trf_peak.visa.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(p)
    assert isinstance(loaded, Ok)
    assert loaded.value.origin_peak_trf["composite"] == 65536

    trf_t = ly.TrfTensor(
        name="t_trf",
        scalar=mapping.Scalar.BF16,
        chip=ONE,
        cluster=mapping.Broadcast(size=2),
        slice=mapping.Broadcast(size=256),
        lane=ONE,
        element=mapping.Broadcast(size=16384),
    )
    r_trf = mk_run("t_trf", "load_trf", (), dma=sc.Dma.TENSOR)
    r_comp = mk_run("c_out", "composite", (), tu=sc.Tu.MAIN)
    r_use = mk_run("y", "use_trf", ("t_trf", "c_out"), tu=sc.Tu.MAIN)
    sched = sc.ScheduleIr(
        family="u::trf_ssa",
        chips=1,
        counts=(),
        tensors=(trf_t, dm_t("c_out", 4096), dm_t("y", 4096)),
        body=(r_trf, r_comp, r_use),
    )
    v_full = visa.VisaIr(
        "entry",
        1,
        wk.Graph(
            (
                wk.Sram("load_trf", 32768 * 512, 8, False, 512, slice_bytes=32768),
                wk.Dpe("composite", 10**9, FP8, MAIN),
                wk.Dpe("use_trf", 10**8, FP8, MAIN),
            ),
            (),
            loaded.value.graph.allocations,
        ),
        origin_peak_trf=loaded.value.origin_peak_trf,
    )
    env = pg.Envelope(())
    m = Machine()
    res = search.solve(sched, v_full, env, m, BUDGET)
    assert isinstance(res, search.Optimal | search.Bounded)
    cert = search.certify(res, sched, v_full, env, m)
    assert isinstance(cert, Ok)
    reg = res.certificate.regimes[0]
    prog = pg.build(sched, v_full, env, m)
    by_nm = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    sh0 = reg.assignment.shapes[0]
    i_trf, i_comp = by_nm["load_trf"], by_nm["composite"]
    assert sh0.starts[i_trf] >= sh0.ends[i_comp]


def test_contiguous_run_aligned_modulo_stride_vs_unaligned_704b() -> None:
    """`contiguous_run` & `write_burst` recognize matching trailing runs while keeping 704B raw."""
    t512 = mapping.Symbol(symbol="Tile512", size=512)
    hpad = mapping.Symbol(symbol="HiddenPad", size=5632)
    slab_in = mapping.Pair(
        left=mapping.Stride(inner=t512, stride=16),
        right=mapping.Modulo(inner=hpad, modulo=352),
    )
    slab_out = mapping.Pair(
        left=mapping.Modulo(inner=t512, modulo=16),
        right=slab_in,
    )
    raw_out = mapping.Pair(left=t512, right=hpad)
    assert mapping.contiguous_run(slab_in, slab_out) == 32 * 352
    assert mapping.contiguous_run(slab_in, raw_out) == 352

    t256 = mapping.Symbol(symbol="Tile256", size=256)
    hid = mapping.Symbol(symbol="Hidden", size=4096)
    q_in = mapping.Pair(
        left=mapping.Modulo(inner=mapping.Modulo(inner=t256, modulo=32), modulo=8),
        right=mapping.Pair(
            left=mapping.Stride(inner=mapping.Modulo(inner=t256, modulo=32), stride=8),
            right=mapping.Modulo(inner=hid, modulo=128),
        ),
    )
    q_out = mapping.Pair(
        left=mapping.Stride(inner=hid, stride=128),
        right=mapping.Pair(
            left=mapping.Modulo(inner=t256, modulo=8),
            right=mapping.Pair(
                left=mapping.Stride(inner=t256, stride=8),
                right=mapping.Modulo(inner=hid, modulo=128),
            ),
        ),
    )
    assert mapping.contiguous_run(q_in, q_out) == 512

    d_in_sh = RawVisaShape.model_validate(
        {
            "region": "Sram",
            "mappings": {
                "Cluster": {"Broadcast": {"size": 2}},
                "Partitioning": {
                    "Pair": {
                        "left": {"Symbol": {"symbol": "Streams", "size": 4}},
                        "right": {
                            "Stride": {
                                "inner": {"Symbol": {"symbol": "Hidden", "size": 4096}},
                                "stride": 64,
                            }
                        },
                    }
                },
                "InSlice": {
                    "Pair": {
                        "left": {"Symbol": {"symbol": "Tile64", "size": 64}},
                        "right": {
                            "Modulo": {
                                "inner": {"Symbol": {"symbol": "Hidden", "size": 4096}},
                                "modulo": 64,
                            }
                        },
                    }
                },
            },
        }
    )
    d_out_sh = RawVisaShape.model_validate(
        {
            "region": "Dram",
            "mappings": {
                "InSlice": {
                    "Pair": {
                        "left": {"Symbol": {"symbol": "Streams", "size": 4}},
                        "right": {
                            "Pair": {
                                "left": {"Symbol": {"symbol": "Tile64", "size": 64}},
                                "right": {"Symbol": {"symbol": "Hidden", "size": 4096}},
                            }
                        },
                    }
                }
            },
        }
    )
    assert write_burst(d_in_sh, d_out_sh, "Bfloat16", 8192) == 8192
    raw_in_sh = RawVisaShape.model_validate(
        {
            "region": "Sram",
            "mappings": {
                "Cluster": {"Broadcast": {"size": 2}},
                "Partitioning": {
                    "Pair": {
                        "left": {
                            "Modulo": {
                                "inner": {"Symbol": {"symbol": "Tile512", "size": 512}},
                                "modulo": 16,
                            }
                        },
                        "right": {
                            "Stride": {
                                "inner": {"Symbol": {"symbol": "HiddenPad", "size": 5632}},
                                "stride": 352,
                            }
                        },
                    }
                },
                "InSlice": slab_in.model_dump(),
            },
        }
    )
    raw_out_sh = RawVisaShape.model_validate(
        {"region": "Dram", "mappings": {"InSlice": raw_out.model_dump()}}
    )
    assert write_burst(raw_in_sh, raw_out_sh, "Bfloat16", 22528) == 704


def test_op_realizations_keeps_baseline_none_and_per_chip_transfer_sizing() -> None:
    """Realized contractions retain baseline `None` and `Transfer` sizes per chip unpadded."""
    m = Machine(chips=4)
    ch4 = mapping.Symbol(symbol="ChipAxis", size=4)
    hid = mapping.Symbol(symbol="Hidden", size=4096)
    col = mapping.Symbol(symbol="Cols", size=4096)
    row = mapping.Symbol(symbol="Row", size=64)
    pad_sl = mapping.Padding(inner=mapping.Stride(inner=hid, stride=128), padding=256)
    act = ly.DmTensor(
        name="act",
        scalar=mapping.Scalar.BF16,
        chip=ch4,
        cluster=mapping.Broadcast(size=2),
        slice=pad_sl,
        element=mapping.Pair(left=row, right=mapping.Modulo(inner=hid, modulo=128)),
    )
    trf_dst = ly.TrfTensor(
        name="act_trf",
        scalar=mapping.Scalar.BF16,
        chip=ch4,
        cluster=mapping.Broadcast(size=2),
        slice=pad_sl,
        lane=ONE,
        element=mapping.Pair(left=row, right=mapping.Modulo(inner=hid, modulo=128)),
    )
    tp = Transfer(act, trf_dst, "act_fill").primary({"Row": 64, "Hidden": 4096}, m)
    assert isinstance(tp.items[0], wk.Sram)
    assert tp.items[0].bytes_count == act.per_chip_size({"Row": 64, "Hidden": 4096})
    assert tp.items[0].bytes_count * 4 == act.total_size({"Row": 64, "Hidden": 4096})

    wt = ly.DmTensor(
        name="wt",
        scalar=mapping.Scalar.BF16,
        chip=ch4,
        cluster=mapping.Stride(inner=col, stride=2048),
        slice=mapping.Stride(inner=mapping.Modulo(inner=col, modulo=2048), stride=8),
        element=hid,
    )
    out = ly.DmTensor(
        name="y",
        scalar=mapping.Scalar.BF16,
        chip=ch4,
        cluster=mapping.Stride(inner=col, stride=2048),
        slice=mapping.Stride(inner=mapping.Modulo(inner=col, modulo=2048), stride=8),
        element=mapping.Pair(left=row, right=mapping.Modulo(inner=col, modulo=8)),
    )
    r_mm = sc.Run(
        bind="y",
        op="Contract",
        named="mm",
        position=(sc.At(step=0),),
        operands=(sc.Operand(name="act"), sc.Operand(name="wt")),
        output="y",
        axes=(("Row", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    items = (wk.Sram("mm", 1024, 8, False, 64), wk.Dpe("mm", 10**9, FP8, MAIN))
    reals = spacetime.op_realizations(
        r_mm,
        {"act": act, "wt": wt, "y": out},
        ({"Row": 64, "Hidden": 4096, "Cols": 4096},),
        m,
        items,
    )
    assert reals[0] is None


def test_prune_vrf_tiles_enforces_per_slice_reduce_row_cap() -> None:
    """`prune_vrf_tiles` rejects upward tiles exceeding `te.reduce_rows` on VRF/VE-reducing ops."""
    t64 = mapping.Symbol(symbol="Tile64", size=64)
    hid = mapping.Symbol(symbol="Hidden", size=5632)
    out = ly.DmTensor(
        name="norm_out",
        scalar=mapping.Scalar.BF16,
        chip=ONE,
        cluster=mapping.Broadcast(size=2),
        slice=mapping.Pair(
            left=mapping.Modulo(inner=t64, modulo=16),
            right=mapping.Stride(inner=hid, stride=352),
        ),
        element=mapping.Pair(
            left=mapping.Stride(inner=t64, stride=16),
            right=mapping.Modulo(inner=hid, modulo=352),
        ),
    )
    r_norm = sc.Run(
        bind="norm_out",
        op="Norm<Tile64>",
        named="norm_op",
        position=(sc.Index(var="t"),),
        operands=(),
        output="norm_out",
        axes=(("Row", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    each = mk_each(
        "Row", "rows", "t", (r_norm,), tile=64, carry="x", init="x", bind="o", result="norm_out"
    )
    v_ir = visa.VisaIr(
        "f",
        1,
        wk.Graph(
            (wk.Ve("norm_op", 1024, 0, MAIN, inter_slice=True, reduce_stages=1),),
            (),
            (
                wk.Allocation(
                    "norm_op", wk.MemorySpace.VRF, 1024, 1024, ("Hidden", "Tile512"), 1024
                ),
            ),
        ),
        origin_axes={"norm_op": {"Tile512": 512}},
        origin_peak_vrf={"norm_op": 1024},
    )
    pe = Machine().chip.cluster.pe
    lim = pg.loops.TileLimits(pe.sram.vrf_usable, 0, pe.tu.te.reduce_rows)
    kept = pg.loops.prune_vrf_tiles(each, (64, 512, 1024, 2048), v_ir, lim, {"norm_out": out})
    assert 1024 in kept and 2048 not in kept


def test_precedence_alias_dist0_span_oserror_and_unquote_certify_naming() -> None:
    """`dist=0` `Each`-alias beats `dist=1` recurrent; missing spans never raise; zero `_scope`."""
    r_upd = sc.Run(
        bind="o",
        op="Store",
        named="store_o",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="o"),),
        output="o",
        axes=(("Row", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    each = mk_each(
        "Row", "rows", "t", (r_upd,), tile=64, carry="o", init="o", bind="loop_o", result="o"
    )
    r_after = sc.Run(
        bind="z",
        op="AddNorm",
        named="add_norm",
        position=(sc.At(step=0),),
        operands=(sc.Operand(name="loop_o"),),
        output="z",
        axes=(),
        tu=sc.Tu.MAIN,
    )
    sched = sc.ScheduleIr(
        family="u::alias_dist0",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(dm_t("o", 4096), dm_t("z", 4096)),
        body=(each, r_after),
    )
    v_ir = visa.VisaIr(
        "f",
        1,
        wk.Graph(
            (wk.Ve("store_o", 1024, 0, MAIN), wk.Ve("add_norm", 1024, 0, MAIN)),
            (),
        ),
    )
    prog = pg.build(sched, v_ir, pg.Envelope((pg.AxisRange("Row", range(64, 65)),)), Machine())
    by_nm = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    edge_dists = [
        lw.distance
        for lw in prog.laws
        if isinstance(lw, pg.law.Precedence)
        and lw.producer == by_nm["store_o"]
        and lw.consumer == by_nm["add_norm"]
    ]
    assert edge_dists and all(d == 0 for d in edge_dists)

    bad_path = "x" * 500 + ".rs"
    meta_bad = RawStatementMeta(
        operator=RawOperatorMeta(caller_spans=(f"{bad_path}:12:0",), scopes=("op:0",))
    )
    assert extract_origin(meta_bad, "fallback")[0] == "op:0"

    src = sc.unquote(sched)
    assert src == sc.unquote(sched)
    assert "|row, t, o|" in src and "_scope" not in src
    res = search.solve(
        sched, v_ir, pg.Envelope((pg.AxisRange("Row", range(64, 65)),)), Machine(), BUDGET
    )
    assert isinstance(res, search.Optimal | search.Bounded)
    assert isinstance(
        search.certify(
            res, sched, v_ir, pg.Envelope((pg.AxisRange("Row", range(64, 65)),)), Machine()
        ),
        Ok,
    )


def test_tile_scaling_dpe_saturation_sub_base_and_axis_aware_dma() -> None:
    """`Tile8 -> Tile32` applies 64-row DPE saturation, invariant Sub base, and axis-aware DMA."""
    m = Machine()
    dpe_sat = m.chip.cluster.pe.tu.dpe.fp8_cols
    ax_keys = frozenset({"row", "rows", "tile8"})
    ts32 = TileScale(ratio=4.0, dump_tile=8, target_tile=32, ax_keys=ax_keys)
    ts128 = TileScale(ratio=16.0, dump_tile=8, target_tile=128, ax_keys=ax_keys)

    dpe = wk.Dpe("mm", 256 * 10**6, FP8, MAIN, axes=("Hidden", "Tile8"))
    assert item_tile_factor(dpe, ts32, dpe_sat) == pytest.approx(1.0)
    assert item_tile_factor(dpe, ts128, dpe_sat) == pytest.approx(2.0)
    dpe32 = scale_item(dpe, ts32, dpe_sat)
    dpe128 = scale_item(dpe, ts128, dpe_sat)
    assert isinstance(dpe32, wk.Dpe) and dpe32.macs == dpe.macs
    assert isinstance(dpe128, wk.Dpe) and dpe128.macs == 2 * dpe.macs

    w_sub = wk.Sram("w_sc", 983040, 8, False, slice_bytes=3072, unit=SUB, axes=("Hidden", "Out"))
    a_sub = wk.Sram("a_in", 2560, 8, False, slice_bytes=32, unit=SUB, axes=("Hidden", "Tile8"))
    scaled_w = scale_item(w_sub, ts32, dpe_sat)
    assert isinstance(scaled_w, wk.Sram) and scaled_w.slice_bytes == 3072
    scaled_a = scale_item(a_sub, ts32, dpe_sat)
    assert isinstance(scaled_a, wk.Sram) and scaled_a.slice_bytes == 128
    d_base = cost.duration(a_sub, MemoryContention.UNCONTENDED, m).midpoint.microseconds
    d_wide = cost.duration(scaled_a, MemoryContention.UNCONTENDED, m).midpoint.microseconds
    assert d_base < d_wide < 2.0 * d_base

    inv_dma = wk.Hbm("state", 32768, 256, READ, wk.Engine.TDMA, axes=("Seq", "State"))
    row_dma = wk.Hbm("act", 81920, 256, READ, wk.Engine.TDMA, axes=("Hidden", "Tile8"))
    scaled_inv = scale_item(inv_dma, ts32, dpe_sat)
    scaled_row = scale_item(row_dma, ts32, dpe_sat)
    assert isinstance(scaled_inv, wk.Hbm) and scaled_inv.bytes_count == 32768
    assert isinstance(scaled_row, wk.Hbm) and scaled_row.bytes_count == 4 * 81920


def test_partition_tile_domain_boundaries_and_degenerate_branch_elision() -> None:
    """`evaluate_axis` keeps all legal `tile_domains` cuts; `unquote` elides identical arms."""
    m = Machine()
    el = mapping.Pair(
        left=mapping.Symbol(symbol="RowCap", size=512), right=mapping.Broadcast(size=64)
    )
    hbm_in = ly.HbmTensor(name="inp", scalar=mapping.Scalar.BF16, chip=ONE, element=el)
    pos = (sc.Index(var="t"),)
    r_ld = sc.Run(
        bind="x", op="Load<Tile64>", named="lx", position=pos, operands=(sc.Operand(name="inp"),),
        output="x", axes=(("Row", sc.IteratorKind.PARALLEL),), dma=sc.Dma.TENSOR,
    )  # fmt: skip
    r_st = sc.Run(
        bind="out", op="Store<Tile64>", named="sy", position=pos,
        operands=(sc.Operand(name="x"), sc.Operand(name="inp")), output="out",
        axes=(("Row", sc.IteratorKind.PARALLEL),), dma=sc.Dma.TENSOR,
    )  # fmt: skip
    loop = mk_each(
        "Row", "rows", "t", (r_ld, r_st), tile=64, carry="inp", init="inp", bind="r", result="out"
    ).model_copy(update={"tile_axis": "Tile64"})
    sched = sc.ScheduleIr(
        family="u::part_elide",
        chips=1,
        counts=(("Row", "rows", 512),),
        tensors=(hbm_in, dm_t("x", 64 * 1024), hbm_in.model_copy(update={"name": "out"})),
        body=(loop,),
    )
    v_ir = visa.VisaIr(
        "part_elide",
        1,
        wk.Graph(
            (mk_hbm("lx", 256 * 1024), wk.Hbm("sy", 256 * 1024, 256, WRITE, wk.Engine.TDMA)),
            (),
        ),
    )
    env = pg.Envelope((pg.AxisRange("Row", range(1, 513)),))
    target = pg.Target(m, Compiler())
    ctx = part_sweep.SweepContext(sched, v_ir, env, target, 0, 0.03, sched)
    p_lo = ctx.build_at(sched, 1)
    p_hi = ctx.build_at(sched, 512)
    s_lo = part.solve_region(p_lo, Duration.parse("2s"))
    s_hi = part.solve_region(p_hi, Duration.parse("2s"))
    assert isinstance(s_lo, search.RegionSolution) and isinstance(s_hi, search.RegionSolution)
    ev = part_sweep.evaluate_axis(
        ctx, (sched, p_lo, s_lo.assignment), (sched, p_hi, s_hi.assignment), False, 0.03
    )
    for bnd in (8, 9, 16, 17, 32, 33, 64, 65):
        assert bnd in ev.cover.points

    deg = sched.model_copy(
        update={
            "body": (
                sc.Branch(
                    axis="Row",
                    threshold=257,
                    reason=sc.CrossoverReason(low_label="Row<=257", high_label="Row>257"),
                    then_body=(loop,),
                    else_body=(loop,),
                ),
            )
        }
    )
    emitted = sc.unquote(deg)
    assert ".branch(" not in emitted
    assert emitted == sc.unquote(sched)


def test_outer_shift_warmstart_seeds_pipelined_invariant_loads() -> None:
    """`seed_outer_shifts` seeds `shift=1` on legal outer invariant loads when margins allow."""
    spec = opt.CspSpec(
        num_ops=4,
        num_shapes=1,
        choice_shift_max=((1,), (1,), (0,), (0,)),
        shape_floors=(100,),
        durations=(
            opt.CspDuration("d0", 0, 0, ((0, 80),)),
            opt.CspDuration("d1", 1, 0, ((0, 40),)),
            opt.CspDuration("d2", 2, 0, ((0, 40),)),
            opt.CspDuration("d3", 3, 0, ((0, 60),)),
        ),
        precedences=(
            opt.CspPrecedence("p0", 0, 2, 0),
            opt.CspPrecedence("p1", 1, 3, 0),
        ),
        capacities=(
            opt.CspCapacity(
                "cap_dm_s0",
                0,
                120,
                (
                    opt.CspDemand(0, (2,), 60, wrap=True, operation=0),
                    opt.CspDemand(1, (3,), 60, wrap=True, operation=1),
                    opt.CspDemand(2, (2,), 20, wrap=False, operation=2),
                ),
            ),
        ),
        hint_choices=(0, 0, 0, 0),
        deferred_ops=frozenset({0, 1}),
    )
    preds = {0: set[int](), 1: set[int](), 2: {0}, 3: {1}}
    succs = {0: {2}, 1: {3}, 2: set[int](), 3: set[int]()}
    scheds = [([0, 120, 80, 160], [80, 160, 120, 220], 220)]
    piped, added = seed_outer_shifts(spec, preds, succs, scheds, [0, 0, 0, 0])
    assert added == [0]
    assert piped == [1, 0, 0, 0]

    tight = replace(spec, capacities=(replace(spec.capacities[0], limit=70),))
    piped_tight, added_tight = seed_outer_shifts(tight, preds, succs, scheds, [0, 0, 0, 0])
    assert added_tight == []
    assert piped_tight == [0, 0, 0, 0]


def test_contract_method_typestate_makes_sub_unrepresentable() -> None:
    """`ContractMethod` forbids `Sub` at type/parse time and blocks mutable non-Transfer `Sub`."""
    sw = sm.Broadcast1(slice0=4, slice1=1)
    assert sm.ContractDirect().format_rust() == "Direct<Main>"
    assert sm.ContractSwitch(switch=sw).format_rust() == "Switch<Main>"
    assert sm.to_contract_method(sm.DirectMethod(tu=MAIN)) == sm.ContractDirect()
    assert sm.to_contract_method(sm.SwitchMethod(tu=MAIN, switch=sw)) == sm.ContractSwitch(
        switch=sw
    )

    with pytest.raises(ValidationError):
        sm.ContractDirect.model_validate({"kind": "Direct", "tu": "Sub"})
    with pytest.raises(ValidationError):
        sm.ContractSwitch.model_validate({"kind": "Switch", "tu": "Sub", "switch": sw.model_dump()})
    with pytest.raises(ValueError, match="Contract only supports Main"):
        sm.to_contract_method(sm.DirectMethod(tu=SUB))
    with pytest.raises(ValueError, match="Contract only supports Main"):
        sm.to_contract_method(sm.SwitchMethod(tu=SUB, switch=sw))
    with pytest.raises(ValidationError):
        sc.Run(
            bind="y", op="Contract<Tile32>", named="mm", position=(sc.At(step=0),),
            operands=(), output="y", tu=sc.Tu.SUB,
        )  # fmt: skip
    with pytest.raises(ValidationError):
        sc.Run(
            bind="y", op="Contract", named="mm", position=(sc.At(step=0),),
            operands=(), output="y", exec_method=sm.SwitchMethod(tu=SUB, switch=sw),
        )  # fmt: skip

    assert sm.legal_op_units(
        "Contract<Tile32>",
        sm.SwitchMethod(tu=MAIN, switch=sw),
        has_dpe=True,
        allow_dual_transfer=True,
    ) == (MAIN,)
    assert sm.legal_op_units(
        "Transfer", sm.SwitchMethod(tu=MAIN, switch=sw), has_dpe=False, allow_dual_transfer=True
    ) == (MAIN, SUB)
    assert sm.legal_op_units(
        "Add", sm.SwitchMethod(tu=MAIN, switch=sw), has_dpe=False, allow_dual_transfer=True
    ) == (MAIN,)


def test_rngd_sub_switch_scale_keeps_unoverlapped_switch_on_main() -> None:
    """`Compiler.rngd()` scales `Switch<Sub>` 3.62x and keeps unoverlapped `Switch` on `Main`."""
    m = Machine()
    assert Compiler().sub_switch_scale == 1.0
    assert Compiler.ideal().sub_switch_scale == 1.0
    assert Compiler.rngd().sub_switch_scale == pytest.approx(3.62)

    sw_main = wk.Switch("sw", 4 << 20, 4, unit=MAIN, config="InterTranspose")
    sw_sub = wk.Switch("sw", 4 << 20, 4, unit=SUB, config="InterTranspose")
    d_m_def = cost.duration(sw_main, MemoryContention.UNCONTENDED, m, Compiler())
    d_s_def = cost.duration(sw_sub, MemoryContention.UNCONTENDED, m, Compiler())
    assert d_s_def == d_m_def

    rngd = Compiler.rngd()
    d_m_rngd = cost.duration(sw_main, MemoryContention.UNCONTENDED, m, rngd)
    d_s_rngd = cost.duration(sw_sub, MemoryContention.UNCONTENDED, m, rngd)
    assert d_s_rngd.midpoint.microseconds == pytest.approx(
        d_m_rngd.midpoint.microseconds * 3.62, rel=1e-6
    )

    sw_cfg = sm.InterTranspose(slice0=1, slice1=8, time0=32)
    r_sw = sc.Run(
        bind="y", op="Transfer", named="sw_op", position=(sc.At(step=0),),
        operands=(sc.Operand(name="x"),), output="y",
        exec_method=sm.SwitchMethod(tu=MAIN, switch=sw_cfg),
    )  # fmt: skip
    sched = sc.ScheduleIr(
        family="u::sw_sub", chips=1, counts=(),
        tensors=(dm_t("x", 4 << 20), dm_t("y", 4 << 20)), body=(r_sw,),
    )  # fmt: skip
    v_ir = visa.VisaIr("sw_sub", 1, wk.Graph((replace(sw_main, origin="sw_op"),), ()))
    est_m = cost.estimate(sched, cost.Shape(()), m, visa=v_ir, compiler=rngd)
    sched_sub = sched.model_copy(
        update={
            "body": (
                r_sw.model_copy(update={"exec_method": sm.SwitchMethod(tu=SUB, switch=sw_cfg)}),
            )
        }
    )
    est_s = cost.estimate(sched_sub, cost.Shape(()), m, visa=v_ir, compiler=rngd)
    assert est_s.total.midpoint.microseconds == pytest.approx(
        est_m.total.midpoint.microseconds * 3.62, rel=1e-4
    )

    out = search.solve(sched, v_ir, pg.Envelope(()), pg.Target(m, rngd), Duration.parse("5s"))
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, v_ir, pg.Envelope(()), pg.Target(m, rngd)), Ok)
    emitted = out.schedule.body[0]
    assert isinstance(emitted, sc.Run)
    assert emitted.method == sm.SwitchMethod(tu=MAIN, switch=sw_cfg)


def test_unquote_peeled_each_avoids_saturating_sub_and_resolves_last_index() -> None:
    """Peeled `Each` unquotes pure `div_ceil` subtraction and runtime `Index::<Axis, 0>::new`."""
    r_body = sc.Run(
        bind="y", op="StoreRow<Tile1024>", named="st",
        position=(sc.Index(var="l"), sc.Index(var="t")),
        operands=(sc.Operand(name="a"), sc.Operand(name="acc")), output="y",
        call="update_at", move_operands=("acc",), dma=sc.Dma.TENSOR,
    )  # fmt: skip
    r_epi_2 = sc.Run(
        bind="y_last_0", op="StoreRow<Tile1024>", named="st",
        position=(sc.Index(var="l"), sc.At(step=-2)),
        operands=(sc.Operand(name="a_last_0"), sc.Operand(name="t_out")), output="y_last_0",
        call="update_at", move_operands=("t_out",), dma=sc.Dma.TENSOR,
    )  # fmt: skip
    r_epi_1 = sc.Run(
        bind="y_last_1", op="StoreRow<Tile1024>", named="st",
        position=(sc.Index(var="l"), sc.At(step=-1)),
        operands=(sc.Operand(name="a_last_1"), sc.Operand(name="y_last_0")), output="y_last_1",
        call="update_at", move_operands=("y_last_0",), dma=sc.Dma.TENSOR,
    )  # fmt: skip
    inner = mk_each(
        "Row", "rows", "t", (r_body,), tile=1024, carry="(acc, a)", init="(x, a_init)",
        bind="(t_out, a_last_0, a_last_1)", result="(y, a_next)", trip_offset=-2,
    )  # fmt: skip
    outer = mk_each(
        "Layer", "layers", "l", (inner, r_epi_2, r_epi_1),
        carry="x", init="x", bind="l_out", result="y_last_1",
    )  # fmt: skip
    el = mapping.Pair(
        left=mapping.Symbol(symbol="RowCap", size=9472), right=mapping.Broadcast(size=64)
    )
    hbm_x = ly.HbmTensor(name="x", scalar=mapping.Scalar.BF16, chip=ONE, element=el)
    sched = sc.ScheduleIr(
        family="u::peel_safe", chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 9472)),
        tensors=(hbm_x, dm_t("a_init", 4096)), body=(outer,),
    )  # fmt: skip
    src = sc.unquote(sched)
    assert "saturating_sub" not in src
    assert "Last" not in src
    assert (
        "ValidCount::new({ let n = rows.get().div_ceil(1); "
        "if n > 2048 { n - 2048 } else { 0 } }, rows.name())" in src
    )
    assert (
        "(l, Index::<Row, 0>::new({ let n = rows.get().div_ceil(1024); "
        "if n > 2 { n - 2 } else { 0 } }))" in src
    )
    assert (
        "(l, Index::<Row, 0>::new({ let n = rows.get().div_ceil(1024); "
        "if n > 1 { n - 1 } else { 0 } }))" in src
    )


def test_tile_scales_uses_active_each_tile_over_stale_tensor_metadata() -> None:
    """`tile_scales()` scales by active `Each.tile` even when `schedule.tensors` is stale."""
    m = Machine()
    dpe_item = wk.Dpe("mm", 8 * 10**9, FP8, MAIN, rows=512, axes=("Hidden", "SubRow"))
    v_ir = visa.VisaIr(
        "widen", 1, wk.Graph((dpe_item,), ()), origin_axes={"mm": {"Tile64": 512, "Tile512": 512}}
    )
    for stale_tile in (64, 512):
        t_sym = mapping.Symbol(symbol=f"Tile{stale_tile}", size=stale_tile)
        dm_stale = ly.DmTensor(
            name="y", scalar=mapping.Scalar.BF16, chip=ONE,
            cluster=mapping.Broadcast(size=2), slice=mapping.Broadcast(size=256), element=t_sym,
        )  # fmt: skip
        r_mm = sc.Run(
            bind="y", op="Contract", named="mm", position=(sc.Index(var="t"),),
            operands=(), output="y", axes=(("JoinedRow", sc.IteratorKind.PARALLEL),), tu=sc.Tu.MAIN,
        )  # fmt: skip
        e_wide = mk_each(
            "JoinedRow", "joined_rows", "t", (r_mm,), tile=2048,
            carry="y", init="y", bind="out", result="y",
        )  # fmt: skip
        s_wide = sc.ScheduleIr(
            family="u::wide", chips=1, counts=(("JoinedRow", "joined_rows", 4096),),
            tensors=(dm_stale,), body=(e_wide,),
        )  # fmt: skip
        ratios = tile_ratios(s_wide, v_ir, {"JoinedRow": 4096})
        assert ratios["mm"] == pytest.approx(4.0)
        e_base = e_wide.model_copy(update={"tile": 512})
        s_base = s_wide.model_copy(update={"body": (e_base,)})
        sh = cost.Shape((("JoinedRow", 4096),))
        fl_base = cost.floor(s_base, v_ir, sh, m)
        fl_wide = cost.floor(s_wide, v_ir, sh, m)
        assert fl_wide.duration.microseconds == pytest.approx(
            fl_base.duration.microseconds, rel=0.05
        )


def test_rngd_pdma_forward_barrier_orders_overlapping_compute_before_pdma() -> None:
    """Under `Compiler.rngd()`, overlapping independent `Compute` orders before `Pdma`."""
    sm_m = lw.StepMeta
    r_p = mk_run("p", "p", exec_method=sm.PdmaMethod())
    r_c1 = mk_run("c1", "c1", exec_method=sm.DirectMethod(tu=MAIN))
    r_c2 = mk_run("c2", "c2", ("c1",), exec_method=sm.DirectMethod(tu=MAIN))
    r_dep = mk_run("dep", "dep", ("p",), exec_method=sm.DirectMethod(tu=MAIN))
    meta = {
        ("p", "p"): sm_m(10, 60),
        ("c1", "c1"): sm_m(10, 30),
        ("c2", "c2"): sm_m(30, 50),
        ("dep", "dep"): sm_m(60, 80),
    }
    bundles = ((r_p,), (r_c1,), (r_c2,), (r_dep,))
    ordered = [
        r.bind
        for r in lw.order_steps(bundles, meta, pdma_forward_barrier=True)
        if isinstance(r, sc.Run)
    ]
    assert ordered.index("c1") < ordered.index("p")
    assert ordered.index("c2") < ordered.index("p")
    assert ordered.index("p") < ordered.index("dep")

    stagger = {**meta, ("c1", "c1"): sm_m(15, 35)}
    ordered_s = [
        r.bind
        for r in lw.order_steps(bundles, stagger, pdma_forward_barrier=True)
        if isinstance(r, sc.Run)
    ]
    assert ordered_s.index("c1") < ordered_s.index("p")
    assert ordered_s.index("c2") < ordered_s.index("p")
    assert ordered_s.index("p") < ordered_s.index("dep")

    m4 = Machine(chips=4)
    rngd = Compiler.rngd()
    assert rngd.pdma_forward_barrier is True
    assert Compiler.ideal().pdma_forward_barrier is False
    r_s_p = sc.Run(
        bind="p", op="AllToAll", named="p", position=(sc.At(step=0),),
        operands=(sc.Operand(name="x"),), output="p", exec_method=sm.PdmaMethod(),
    )  # fmt: skip
    r_s_c = sc.Run(
        bind="c", op="Ffn", named="c", position=(sc.At(step=0),),
        operands=(sc.Operand(name="x"),), output="c", exec_method=sm.DirectMethod(tu=MAIN),
    )  # fmt: skip
    r_s_j = sc.Run(
        bind="y", op="Add", named="j", position=(sc.At(step=0),),
        operands=(sc.Operand(name="p"), sc.Operand(name="c")), output="y",
        exec_method=sm.DirectMethod(tu=MAIN),
    )  # fmt: skip
    sched = sc.ScheduleIr(
        family="u::pcie_dir", chips=4, counts=(),
        tensors=(
            dm_t("x", 4 << 20, chips=4), dm_t("p", 4 << 20, chips=4),
            dm_t("c", 4 << 20, chips=4), dm_t("y", 4 << 20, chips=4),
        ),
        body=(r_s_p, r_s_c, r_s_j),
    )  # fmt: skip
    v_ir = visa.VisaIr(
        "pcie_dir",
        4,
        wk.Graph(
            (
                wk.Link("p", 4 << 20, 4, wk.LinkKind.PCIE),
                wk.Dpe("c", 8 * 10**9, FP8, MAIN),
                wk.Ve("j", 10**6, 1, MAIN),
            ),
            (),
        ),
    )
    out = search.solve(sched, v_ir, pg.Envelope(()), pg.Target(m4, rngd), Duration.parse("5s"))
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, v_ir, pg.Envelope(()), pg.Target(m4, rngd)), Ok)
    names = [s.named for s in out.schedule.body if isinstance(s, sc.Run)]
    assert names.index("c") < names.index("p") < names.index("j")


def test_pure_prefetch_avoids_full_body_last_epilogue_and_prefers_prefetch_over_cut() -> None:
    """When pure weight prefetch matches cut latency, `solve()` emits zero `_last` epilogues."""
    l_pos = (sc.Index(var="l"),)
    r_w0 = sc.Run(
        bind="w0", op="LoadW0", named="w0", position=l_pos, operands=(), output="w0",
        dma=sc.Dma.TENSOR,
    )  # fmt: skip
    r_n0 = sc.Run(
        bind="n0", op="Norm0", named="n0", position=l_pos,
        operands=(sc.Operand(name="h"), sc.Operand(name="w0")), output="n0", tu=sc.Tu.MAIN,
    )  # fmt: skip
    r_m0 = sc.Run(
        bind="h_next", op="Block0", named="m0", position=l_pos,
        operands=(sc.Operand(name="n0"),), output="h_next", tu=sc.Tu.MAIN,
    )  # fmt: skip
    loop = mk_each(
        "Layer", "layers", "l", (r_w0, r_n0, r_m0),
        carry="h", init="h", bind="l_out", result="h_next",
    )  # fmt: skip
    sched = sc.ScheduleIr(
        family="u::no_epilog", chips=1, counts=(("Layer", "layers", 6),),
        tensors=(dm_t("h", 4096), dm_t("w0", 4096), dm_t("n0", 4096), dm_t("h_next", 4096)),
        body=(loop,),
    )  # fmt: skip
    v_ir = visa.VisaIr(
        "no_epilog",
        1,
        wk.Graph(
            (
                wk.Hbm("w0", 8 << 20, 256, READ, wk.Engine.TDMA),
                wk.Ve("n0", 2 * 10**6, 1, MAIN),
                wk.Dpe("m0", 16 * 10**9, FP8, MAIN),
            ),
            (),
        ),
    )
    m, env = Machine(), pg.Envelope(())
    out = search.solve(sched, v_ir, env, pg.Target(m, Compiler.rngd()), Duration.parse("5s"))
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.certify(out, sched, v_ir, env, pg.Target(m, Compiler.rngd())), Ok)
    src = sc.unquote(out.schedule)
    assert "_last" not in src
    assert "saturating_sub" not in src
    each_node = next(s for s in out.schedule.body if isinstance(s, sc.Each))
    assert each_node.trip_offset == 0
    assert not any(
        isinstance(lw, pg.law.Capacity) and lw.name.startswith("cap_code")
        for lw in pg.build(sched, v_ir, env, pg.Target(m, Compiler.rngd())).laws
    )


def test_sto_vrf_vrf_shape_emits_allocation_and_prunes_overflow_tiles(tmp_path: Path) -> None:
    """`StoVrf` `vrf_shape`/`vrf_element_type` emits `VRF` allocation and prunes overflow."""
    raw: dict[str, object] = {
        "functions": {
            "compress_kv": {
                "body": [
                    {
                        "kind": {
                            "TensorOp": {
                                "StoVrf": {
                                    "args": {
                                        "sram_input_shape": {
                                            "region": "Sram",
                                            "mappings": {
                                                "Partitioning": {"Broadcast": {"size": 256}},
                                                "InSlice": {
                                                    "Pair": {
                                                        "left": {
                                                            "Symbol": {
                                                                "symbol": "Tile64",
                                                                "size": 64,
                                                            }
                                                        },
                                                        "right": {"Broadcast": {"size": 24}},
                                                    }
                                                },
                                            },
                                        },
                                        "sram_input_element_type": "RawInt32",
                                        "vrf_shape": {
                                            "region": "Vrf",
                                            "mappings": {
                                                "Partitioning": {"Broadcast": {"size": 256}},
                                                "InSlice": {
                                                    "Symbol": {"symbol": "HalfFlat", "size": 1536}
                                                },
                                            },
                                        },
                                        "vrf_element_type": "RawInt32",
                                        "broadcast_kind": "Direct",
                                        "is_main_context": True,
                                    },
                                    "input": 1,
                                    "result": 2,
                                }
                            }
                        },
                        "metadata": {"source_spans": []},
                    }
                ]
            }
        }
    }
    p = tmp_path / "stovrf.visa.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    loaded = visa.load(p)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    vrf_allocs = [a for a in vir.graph.allocations if a.memory is wk.MemorySpace.VRF]
    assert len(vrf_allocs) == 1
    assert vrf_allocs[0].slice_allocated == 6144
    assert vir.origin_peak_vrf.get("compress_kv") == 6144

    run_op = sc.Run(
        bind="kv_c",
        op="Compress::<Tile64>",
        named="compress_kv",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="x"),),
        output="kv_c",
        axes=(("Row", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    each = sc.Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="x",
        init="x",
        bind="y",
        result="kv_c",
        body=(run_op,),
    )
    pruned = pg.loops.prune_vrf_tiles(each, (8, 16, 32, 64, 128, 256, 512), vir, 7 * 1024)
    assert pruned == (8, 16, 32, 64)


def test_outer_dm_producer_stays_live_across_entire_inner_each_loop() -> None:
    """Outer-scope DM weights read inside an inner `Each` stay live across all inner-loop ops."""
    m = Machine()
    comp = Compiler(sram_reserve=0.25)
    w_outer = sc.Run(
        bind="w0",
        op="LoadW",
        named="w0",
        position=(sc.At(step=0),),
        operands=(),
        output="w0",
        dma=sc.Dma.TENSOR,
    )
    c_in = sc.Run(
        bind="c0",
        op="Contract0",
        named="c0",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="x"), sc.Operand(name="w0")),
        output="c0",
        axes=(("Row", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    p_in = sc.Run(
        bind="p0",
        op="Post0",
        named="p0",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="c0"),),
        output="p0",
        axes=(("Row", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    inner = sc.Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="x",
        init="x",
        bind="out",
        result="p0",
        body=(c_in, p_in),
    )
    w_bytes, p_bytes = 80 << 20, 140 << 20
    sched = sc.ScheduleIr(
        family="u::outer_live",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(dm_t("x", 4096), dm_t("w0", w_bytes), dm_t("c0", 4096), dm_t("p0", p_bytes)),
        body=(w_outer, inner),
    )
    vir = visa.VisaIr(
        "outer_live",
        1,
        wk.Graph(
            (
                wk.Hbm("w0", w_bytes, 256, READ, wk.Engine.TDMA),
                wk.Dpe("c0", 4 * 10**9, FP8, MAIN),
                wk.Ve("p0", 4 * 10**6, 1, MAIN),
            ),
            (wk.Edge("w0", "c0", "data"), wk.Edge("c0", "p0", "data")),
            (
                wk.Allocation("w0", wk.MemorySpace.DM, w_bytes, w_bytes),
                wk.Allocation("p0", wk.MemorySpace.DM, p_bytes, p_bytes),
            ),
        ),
    )
    env = pg.Envelope((pg.AxisRange("Row", range(256, 257)),))
    prog = pg.build(sched, vir, env, pg.Target(m, comp))
    dm_cap = next(
        lw
        for lw in prog.laws
        if isinstance(lw, pg.law.Capacity) and lw.resource == pg.ResourceId.DM
    )
    w_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "w0")
    p_idx = next(i for i, op in enumerate(prog.parameters.operations) if op.named == "p0")
    w_dems = [d for d in dm_cap.demands if d.begin == w_idx and d.amount >= w_bytes]
    assert w_dems, "outer weight DM demand missing"
    assert all(p_idx in d.ends for d in w_dems), f"outer weight freed before inner op: {w_dems}"
    out = search.solve(sched, vir, env, pg.Target(m, comp), BUDGET)
    if isinstance(out, search.Optimal | search.Bounded):
        assert isinstance(search.certify(out, sched, vir, env, pg.Target(m, comp)), Ok)
        p_choice = out.certificate.regimes[0].assignment.operations[p_idx].choice
        assert prog.parameters.choices[p_idx][int(p_choice)].memory is wk.MemorySpace.HBM


def test_deterministic_cpsat_seed_and_sub128_write_burst_physics() -> None:
    """CP-SAT pins `random_seed=0`; `write_burst` coalesces `>=128 B` and avoids RMW double-add."""
    solver = configure_solver(12, 1.0)
    assert solver.parameters.random_seed == 0

    in_64 = RawVisaShape.model_validate(
        {
            "region": "Sram",
            "mappings": {
                "Partitioning": {
                    "Padding": {
                        "inner": {
                            "Stride": {
                                "inner": {"Symbol": {"symbol": "Hidden", "size": 5120}},
                                "stride": 32,
                            }
                        },
                        "padding": 256,
                        "kind": "Top",
                    }
                },
                "InSlice": {
                    "Pair": {
                        "left": {"Symbol": {"symbol": "Tile32", "size": 32}},
                        "right": {
                            "Modulo": {
                                "inner": {"Symbol": {"symbol": "Hidden", "size": 5120}},
                                "modulo": 32,
                            }
                        },
                    }
                },
            },
        }
    )
    out_64 = RawVisaShape.model_validate(
        {
            "region": "Dram",
            "mappings": {
                "InSlice": {
                    "Pair": {
                        "left": {"Symbol": {"symbol": "Tile32", "size": 32}},
                        "right": {"Symbol": {"symbol": "Hidden", "size": 5120}},
                    }
                }
            },
        }
    )
    assert write_burst(in_64, out_64, "Bfloat16", 2048) == 64

    m = Machine()
    wr64 = wk.Hbm("wr64", 262144, 64, WRITE, wk.Engine.TDMA, active_slices=512)
    iv = cost.duration(wr64, MemoryContention.UNCONTENDED, m)
    assert iv.upper.microseconds < 82.0


@dataclass(frozen=True, slots=True)
class TagLog:
    tags: tuple[str, ...] = ()

    def combine(self, other: TagLog) -> TagLog:
        return TagLog(self.tags + other.tags)


def test_monad_primitives_space_pipeline_and_rewrite_roundtrip() -> None:
    """`Result` monad laws, lossless `Space` pipeline, and `Fuse(Fission(e)) == e` round-trip."""

    def inc(x: int) -> Result[int, str]:
        return Ok(x + 1) if x >= 0 else Err("neg")

    def dbl(x: int) -> Result[int, str]:
        return Ok(x * 2)

    assert Ok(3).bind(inc) == inc(3)
    assert Ok(3).bind(Ok) == Ok(3)
    assert Ok(3).bind(inc).bind(dbl) == Ok(3).bind(lambda x: inc(x).bind(dbl))
    assert fold(1, (2, 3, 4), lambda a, b: Ok(a + b)) == Ok(10)
    assert fold(1, (2, -5, 4), lambda a, b: Ok(a + b) if b > 0 else Err("bad")) == Err("bad")
    d0: Derivation[int, str] = Derivation(2)
    d1 = d0.step("inc", inc).bind(lambda d: d.step("dbl", dbl))
    assert d1 == Ok(Derivation(6, ("inc", "dbl")))

    sp = (
        Space.pure(1, TagLog())
        .bind(lambda x: Space.of((x, 2, 2, 3, -1), TagLog(("expand",))))
        .filter(lambda x: x > 0, lambda x: TagLog((f"drop:{x}",)))
        .dedup(lambda x: x, lambda x: TagLog((f"dup:{x}",)))
        .reduce(lambda a, b: a < b, lambda w, loser: TagLog((f"dom:{w}<{loser}",)))
    )
    assert sp.items == (1,)
    assert sp.log.tags == ("expand", "drop:-1", "dup:2", "dom:1<2", "dom:1<3")

    r_a = sc.Run(
        bind="a",
        op="OpA::<Tile32>",
        named="a",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="x"),),
        output="a",
        axes=(("Row", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    r_b = sc.Run(
        bind="b",
        op="OpB::<Tile32>",
        named="b",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="y"),),
        output="b",
        axes=(("Row", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    loop = sc.Each(
        axis="Row",
        tile=32,
        count="rows",
        var="t",
        carry="()",
        init=None,
        bind=None,
        result=None,
        body=(r_a, r_b),
    )
    base = sc.ScheduleIr(
        family="u::rw",
        chips=1,
        counts=(("Row", "rows", 32),),
        tensors=(dm_t("x", 4096), dm_t("y", 4096), dm_t("a", 4096), dm_t("b", 4096)),
        body=(loop,),
    )
    round_trip = rw.replay(base, (rw.Fission("Row", 1), rw.Fuse("Row", 0)))
    assert round_trip == Ok(base)

    tiled = rw.apply(base, rw.Tile("Row", 64))
    assert isinstance(tiled, Ok)
    assert isinstance(tiled.value.body[0], sc.Each) and tiled.value.body[0].tile == 64

    r_par = sc.Run(
        bind="p",
        op="OpP",
        named="p",
        position=(sc.Index(var="g"), sc.Index(var="t")),
        operands=(sc.Operand(name="x"),),
        output="p",
        axes=(("Group", sc.IteratorKind.PARALLEL), ("Row", sc.IteratorKind.PARALLEL)),
        tu=sc.Tu.MAIN,
    )
    nested = sc.ScheduleIr(
        family="u::swap",
        chips=1,
        counts=(("Group", "groups", 4), ("Row", "rows", 32)),
        tensors=(dm_t("x", 4096), dm_t("p", 4096)),
        body=(
            sc.Each(
                axis="Group", tile=None, count="groups", var="g",
                carry="()", init=None, bind=None, result=None,
                body=(
                    sc.Each(
                        axis="Row", tile=32, count="rows", var="t",
                        carry="()", init=None, bind=None, result=None, body=(r_par,),
                    ),
                ),
            ),
        ),
    )  # fmt: skip
    swapped = rw.replay(nested, (rw.Interchange("Group", "Row"), rw.Interchange("Row", "Group")))
    assert swapped == Ok(nested)

    elided = rw.apply(base, rw.Elide("Row"))
    assert isinstance(elided, Ok)
    assert all(isinstance(s, sc.Run) for s in elided.value.body)

    moved = rw.apply(base, rw.Residency("a", wk.MemorySpace.HBM), Machine())
    assert isinstance(moved, Ok)
    assert isinstance(next(t for t in moved.value.tensors if t.name == "a"), ly.HbmTensor)
    bad_vrf = rw.apply(
        base.model_copy(update={"tensors": (dm_t("big", 16 * 1024),)}),
        rw.Residency("big", wk.MemorySpace.VRF),
        Machine(),
    )
    assert isinstance(bad_vrf, Err)


def test_step2_join_o1_fold_pair_parens_broadcast_local_pdma_barrier_det_and_ssa_ids() -> None:
    """Locks fail-closed join, O(1) 100k fold, right-assoc Pair, local proj, PDMA, det, SSA IDs."""
    m = Machine()
    raw = visa.VisaIr(
        "f",
        1,
        wk.Graph((wk.Dpe("m.rs:1", 10**6, FP8, MAIN), wk.Dpe("m.rs:2", 10**6, FP8, MAIN)), ()),
        caller_spans=((CallerSpan("m.rs", 1, 0),), (CallerSpan("m.rs", 2, 0),)),
    )
    r0, r1, r2 = mk_run("a", "op_a"), mk_run("b", "op_b"), mk_run("c", "op_c")
    unjoined = raw.join((r0, r1, r2))
    assert {it.origin for it in unjoined.graph.items} == {"m.rs:1", "m.rs:2"}
    assert {it.origin for it in raw.join((r1, r2)).graph.items} == {"m.rs:1", "m.rs:2"}
    explicit = raw.join((r1, r2), origin_map={"m.rs:1": "op_b", "m.rs:2": "op_c"})
    assert {it.origin for it in explicit.graph.items} == {"op_b", "op_c"}

    loop_100k = mk_each(
        "Outer",
        "outers",
        "o",
        (mk_each("Inner", "inners", "i", (r1,), carry="x", init="x", bind="in_o", result="b"),),
        carry="x",
        init="x",
        bind="out",
        result="in_o",
    )
    sched_100k = sc.ScheduleIr(
        family="u::fold100k",
        chips=1,
        counts=(("Outer", "outers", 100), ("Inner", "inners", 1000)),
        tensors=(dm_t("x", 4096), dm_t("b", 4096)),
        body=(loop_100k,),
    )
    v_one = visa.VisaIr("f", 1, wk.Graph((wk.Dpe("op_b", 10**8, FP8, MAIN),), ()))
    sh_100k = cost.Shape((("Outer", 100), ("Inner", 1000)))
    tl_100k = cost.estimate(sched_100k, sh_100k, m, visa=v_one)
    one_us = cost.duration(wk.Dpe("op_b", 10**8, FP8, MAIN), MemoryContention.UNCONTENDED, m)
    assert tl_100k.total.midpoint.microseconds == pytest.approx(
        100_000 * one_us.midpoint.microseconds, rel=1e-4
    )

    a, b, c = mapping.Symbol(symbol="A"), mapping.Symbol(symbol="B"), mapping.Symbol(symbol="C")
    right_n = mapping.Pair(left=a, right=mapping.Pair(left=b, right=c))
    left_n = mapping.Pair(left=mapping.Pair(left=a, right=b), right=c)
    assert mapping.render(right_n) == "m![A, B, C]"
    assert mapping.render(left_n) == "m![(A, B), C]"
    assert mapping.parse(mapping.render(right_n)) == right_n
    assert mapping.parse(mapping.render(left_n)) == left_n

    src_b2 = ly.DmTensor(
        name="s",
        scalar=FP8,
        chip=ONE,
        cluster=mapping.Broadcast(size=2),
        slice=mapping.Broadcast(size=8),
        element=mapping.Symbol(symbol="H", size=64),
    )
    dst_sh = ly.DmTensor(
        name="d",
        scalar=FP8,
        chip=ONE,
        cluster=mapping.Symbol(symbol="Cl", size=2),
        slice=mapping.Broadcast(size=8),
        element=mapping.Symbol(symbol="H", size=64),
    )
    plans_lp = Transfer(src_b2, dst_sh, "t").alternatives({"H": 64, "Cl": 2}, m).items
    assert all(p.kind is not TransferKind.CLUSTER_SWAP for p in plans_lp)
    dst_trf = ly.TrfTensor(
        name="dt",
        scalar=FP8,
        chip=ONE,
        cluster=mapping.Symbol(symbol="Cl", size=2),
        slice=mapping.Broadcast(size=8),
        lane=mapping.Broadcast(size=8),
        element=mapping.Symbol(symbol="H", size=64),
    )
    src_sh1 = src_b2.model_copy(update={"cluster": mapping.Symbol(symbol="Other", size=2)})
    plans_trf = (
        Transfer(src_sh1, dst_trf, "t").alternatives({"H": 64, "Cl": 2, "Other": 2}, m).items
    )
    assert all(p.kind is not TransferKind.CLUSTER_SWAP for p in plans_trf)

    r_sw = sc.Run(
        bind="sw",
        op="Transfer",
        named="sw",
        position=(),
        operands=(sc.Operand(name="x"),),
        output="sw",
        exec_method=sm.ClusterSwapMethod(),
    )
    r_post = sc.Run(
        bind="z",
        op="Add",
        named="post",
        position=(),
        operands=(sc.Operand(name="sw"),),
        output="z",
        exec_method=sm.DirectMethod(tu=MAIN),
    )
    r_pd = sc.Run(
        bind="p",
        op="Transfer",
        named="pd",
        position=(),
        operands=(sc.Operand(name="y"),),
        output="p",
        exec_method=sm.PdmaMethod(),
    )
    dag = lw.build_step_dag(((r_sw,), (r_post,), (r_pd,)), {}, pdma_forward_barrier=True)
    assert 2 not in dag.adj[0] and 2 not in dag.adj[1]

    solver = configure_solver(12, 1.0)
    assert solver.parameters.interleave_search is True
    assert solver.parameters.random_seed == 0
    assert sc.format.strip_pipeline_suffix("gdn_q_proj_53_next") == "gdn_q_proj_53"
