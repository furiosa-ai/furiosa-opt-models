"""Oracle soundness tests for FetchTopology, pointwise dominance (15/10, 20/11), and dedup."""

from __future__ import annotations

from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    Engine,
    FetchTopology,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.bound import compute_timeline_lb
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.space.bridge import classify_fetch_topology, price_bridge
from furiosa_opt_scheduler.search.space.cuts import (
    CutCandidate,
    Step,
    check_pointwise_dominance,
    include_reference_mapping,
    prune_dominated,
)


def _tpl(space: Space, nbytes: int = 8192) -> ShapeTemplate:
    return ShapeTemplate(
        space, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=nbytes
    )


def test_fetch_topology_invalid_is_infeasible() -> None:
    m = Machine()
    src_trf = ShapeTemplate(Space.TRF, "bf16", (("Rows", 64), ("N", 64)))
    dst_dm = _tpl(Space.DM)
    assert classify_fetch_topology(src_trf, dst_dm) == FetchTopology.INVALID
    assert price_bridge(src_trf, dst_dm, m) is None


def test_15_vs_10_flat_pointwise_dominance_rejects_reordered_engines() -> None:
    """15/10 counterexample: [DMA=5 -> Main=5] does NOT pointwise-dominate [Main=5 -> DMA=5]."""
    io = (_tpl(Space.DM),)
    cand_dm = CutCandidate(
        "dma_then_main",
        "op0",
        io,
        io,
        (Step("d", Engine.DMA, 5.0, (), (0,)), Step("m", Engine.MAIN, 5.0, (0,), ())),
        (1,),
        2,
        16.0,
        4.0,
    )
    cand_md = CutCandidate(
        "main_then_dma",
        "op0",
        io,
        io,
        (Step("m", Engine.MAIN, 5.0, (), (0,)), Step("d", Engine.DMA, 5.0, (0,), ())),
        (1,),
        2,
        16.0,
        4.0,
    )
    assert check_pointwise_dominance(cand_dm, cand_md) is None
    assert check_pointwise_dominance(cand_md, cand_dm) is None
    kept, wits = prune_dominated((cand_dm, cand_md))
    assert len(kept) == 2 and len(wits) == 0


def test_20_vs_11_ordered_output_steps_dominance_preserves_port_order() -> None:
    """20/11 counterexample: swapping output_steps (0, 1) vs (1, 0) must NEVER dominate."""
    in_c = (_tpl(Space.DM),)
    out_c = (_tpl(Space.DM), _tpl(Space.DM))
    steps = (
        Step("s0", Engine.MAIN, 5.0, (), (0,)),
        Step("s1", Engine.MAIN, 6.0, (0,), ()),
    )
    c_01 = CutCandidate("c_01", "op0", in_c, out_c, steps, (0, 1), 2, 16.0, 4.0)
    c_10 = CutCandidate("c_10", "op0", in_c, out_c, steps, (1, 0), 2, 16.0, 4.0)
    # In c_01 port 0 finishes at t=5; in c_10 port 0 finishes at t=11 and port 1 at t=5.
    assert check_pointwise_dominance(c_01, c_10) is None
    assert check_pointwise_dominance(c_10, c_01) is None


def test_2_64_vs_3_00_add_carry_carry_single_external_bridge() -> None:
    """2.64/3.00 invariant: add(carry, carry) with same (vid, cut) pays ONE external bridge."""
    m = Machine()
    nbytes = 2_097_152
    ts = {
        0: TensorSpec(
            0, "carry", Space.HBM, "bf16", FrozenMapping({"Rows": 256, "D": 4096}), nbytes
        ),
        1: TensorSpec(1, "out", Space.DM, "bf16", FrozenMapping({"Rows": 256, "D": 4096}), nbytes),
    }
    op = Op("add_self", "add", OpRole.ADD, (0, 0), (1,))
    prog = Program("add_self_prog", (0,), (1,), (op,), FrozenMapping(ts))
    dm_t = _tpl(Space.DM, nbytes)
    cand = CutCandidate(
        "add_dm",
        "add_self",
        (dm_t, dm_t),
        (dm_t,),
        (Step("add", Engine.MAIN, 0.5, (), (0, 1)),),
        (0,),
        2,
        0.0,
        2.0,
    )
    tl, _, errs = replay_program_primal(prog, {"add_self": "add_dm"}, {"add_self": (cand,)}, m)
    assert tl is not None and not errs
    # Exactly ONE HBM->DM load (~2.99 us), NOT two (~5.98 us).
    one_load = price_bridge(_tpl(Space.HBM, nbytes), dm_t, m)
    assert one_load is not None
    assert abs(tl.engine_busy_us["DMA"] - one_load.total_us) < 1e-6


def test_external_hbm_vid_dedup_across_different_dm_cuts_preserves_lb_soundness() -> None:
    """Two consumers reading one external HBM vid with different DM cuts pay ONE HBM gather."""
    m = Machine()
    nbytes = 33_554_432
    ts = {
        0: TensorSpec(
            0, "x_hbm", Space.HBM, "bf16", FrozenMapping({"Rows": 1024, "K": 16384}), nbytes
        ),
        1: TensorSpec(1, "y1", Space.DM, "bf16", FrozenMapping({"Rows": 1024, "N": 24}), 49152),
        2: TensorSpec(
            2, "y2", Space.DM, "bf16", FrozenMapping({"Rows": 1024, "N": 4096}), 8_388_608
        ),
    }
    ops = (
        Op("c1", "proj", OpRole.VE, (0,), (1,)),
        Op("c2", "ve", OpRole.VE, (0, 1), (2,)),
    )
    prog = Program("ext_dedup_cuts", (0,), (2,), ops, FrozenMapping(ts))
    cut1 = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 1024), ("K", 16384)),
        (AxisCut("Rows", 2, "cluster"), AxisCut("Rows", 16, "slice"), AxisCut("K", 8, "slice")),
        256,
        256,
        False,
        nbytes,
    )
    cut2 = ShapeTemplate(
        Space.DM, "bf16", (("Rows", 1024), ("K", 16384)), (), 512, 256, False, nbytes
    )
    out1 = _tpl(Space.DM, 49152)
    out2 = _tpl(Space.DM, 8_388_608)
    doms = {
        "c1": (
            CutCandidate(
                "c1_dm",
                "c1",
                (cut1,),
                (out1,),
                (Step("m", Engine.MAIN, 14.0, (), (0,)),),
                (0,),
                4,
                0.0,
                2.0,
            ),
        ),
        "c2": (
            CutCandidate(
                "c2_dm",
                "c2",
                (cut2, out1),
                (out2,),
                (Step("v", Engine.MAIN, 8.0, (), (0, 1)),),
                (0,),
                2,
                0.0,
                2.0,
            ),
        ),
    }
    tl, _, errs = replay_program_primal(prog, {"c1": "c1_dm", "c2": "c2_dm"}, doms, m)
    assert tl is not None and not errs
    one_hbm = price_bridge(_tpl(Space.HBM, nbytes), cut1, m)
    assert one_hbm is not None
    assert abs(tl.engine_busy_us["DMA"] - one_hbm.total_us) < 1e-6
    lb = compute_timeline_lb(prog, doms, m, order_mode="dag")
    assert lb <= tl.makespan_us + 1e-4
    lb_fix = compute_timeline_lb(prog, doms, m, order_mode="fixed")
    assert lb_fix <= tl.makespan_us + 1e-4


def test_reference_mapping_inclusion_preserves_3port_candidate() -> None:
    in_c = (_tpl(Space.DM), _tpl(Space.HBM), _tpl(Space.DM))
    out_c = (_tpl(Space.DM),)
    base = CutCandidate(
        "gen_0",
        "op",
        in_c,
        out_c,
        (Step("m", Engine.MAIN, 4.0, (), (0, 1, 2)),),
        (0,),
        2,
        16.0,
        4.0,
    )
    ref = CutCandidate(
        "ref_0",
        "op",
        in_c,
        out_c,
        (Step("m", Engine.MAIN, 3.0, (), (0, 1, 2)),),
        (0,),
        2,
        16.0,
        4.0,
        source="reference",
    )
    merged = include_reference_mapping((base,), ref)
    assert {c.name for c in merged} == {"gen_0", "ref_0"}
    kept, wits = prune_dominated(merged)
    assert len(kept) == 1 and kept[0].name == "ref_0" and len(wits) == 1
