"""Unit tests for Expansion 2 (loop fusion / rotation) and Expansion 4 (Main vs Sub offload)."""

from __future__ import annotations

from furiosa_opt_scheduler.api import SearchSpec, solve
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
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
from furiosa_opt_scheduler.search.space.attend import attend_candidates
from furiosa_opt_scheduler.search.space.bridge import classify_fetch_topology
from furiosa_opt_scheduler.search.space.ops import populate_all, populate_candidates


def test_loop_fusion_rotated_pipe_time_cut_coupling_and_attend_b3() -> None:
    """MLP emits tile_fused/rotated_pipe with TilePipe coupling; attend emits rotated b3."""
    m = Machine()
    sh_gu = ContractionShape(m=256, k=4096, n=2048, groups=1)
    sh_dn = ContractionShape(m=256, k=2048, n=4096, groups=1)
    ts = {
        0: TensorSpec(
            0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 256, "K": 4096}), 256 * 4096 * 2
        ),
        1: TensorSpec(
            1,
            "w1",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 4096, "N": 2048}),
            4096 * 2048 * 2,
            weight_bytes=4096 * 2048 * 2,
        ),
        2: TensorSpec(
            2,
            "h1",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 256, "N": 2048}),
            256 * 2048 * 2,
            contraction=sh_gu,
        ),
        3: TensorSpec(
            3, "h2", Space.DM, "bf16", FrozenMapping({"Rows": 256, "N": 2048}), 256 * 2048 * 2
        ),
        4: TensorSpec(
            4,
            "w2",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 2048, "N": 4096}),
            2048 * 4096 * 2,
            weight_bytes=2048 * 4096 * 2,
        ),
        5: TensorSpec(
            5,
            "y",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": 256, "N": 4096}),
            256 * 4096 * 2,
            contraction=sh_dn,
        ),
    }
    ops = (
        Op("gu", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh_gu),
        Op("act", "silu", OpRole.ACT, (2,), (3,)),
        Op("dn", "mm", OpRole.PROJ, (3, 4), (5,), shape=sh_dn),
    )
    prog = Program("mlp_pipe", (0, 1, 4), (5,), ops, FrozenMapping(ts))
    pruned, raw, _ = populate_all(prog, m)
    for oname in ("gu", "act", "dn"):
        assert {"sequential", "tile_fused", "rotated_pipe"} <= {c.loop_mode for c in raw[oname]}
        assert any(c.buffering == 3 and c.sram_pages <= m.sram_pages for c in raw[oname])
    t_pipe = ShapeTemplate(
        Space.DM, "bf16", (("Rows", 256), ("N", 2048)), (AxisCut("TilePipe", 2, "time"),), 512, 256
    )
    t_plain = ShapeTemplate(Space.DM, "bf16", (("Rows", 256), ("N", 2048)), (), 512, 256)
    assert classify_fetch_topology(t_pipe, t_plain) == FetchTopology.INVALID
    assert classify_fetch_topology(t_pipe, t_pipe) == FetchTopology.NOOP
    assert solve(prog, SearchSpec(machine=m)).verdict.verified and pruned

    att_ts = {
        0: TensorSpec(
            0, "q", Space.DM, "bf16", FrozenMapping({"Rows": 256, "D": 2048}), 256 * 2048 * 2
        ),
        1: TensorSpec(1, "kv", Space.HBM, "bf16", FrozenMapping({"Bytes": 33_554_432}), 33_554_432),
        2: TensorSpec(
            2,
            "o",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 256, "D": 2048}),
            256 * 2048 * 2,
            macs=2 * 256 * 2048 * 4096,
        ),
    }
    att_op = Op("attn", "attend", OpRole.ATTEND, (0, 1), (2,))
    att_c = attend_candidates(
        att_op, Program("att", (0, 1), (2,), (att_op,), FrozenMapping(att_ts)), m
    )
    assert {"sequential", "tile_fused", "rotated_pipe"} <= {c.loop_mode for c in att_c}
    assert any(c.buffering == 3 and "_b3_" in c.name for c in att_c)


def test_main_vs_sub_offload_wins_when_concurrent_and_stays_main_when_serial() -> None:
    """Solve offloads VE/quant to Sub under heavy concurrent Main, but keeps Main serially."""
    m = Machine()
    sh = ContractionShape(m=256, k=4096, n=4096, groups=1)
    ts = {
        0: TensorSpec(
            0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 256, "K": 4096}), 256 * 4096 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.DM,
            "bf16",
            FrozenMapping({"K": 4096, "N": 4096}),
            4096 * 4096 * 2,
            weight_bytes=4096 * 4096 * 2,
        ),
        2: TensorSpec(
            2,
            "y1",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 256, "N": 4096}),
            256 * 4096 * 2,
            contraction=sh,
        ),
        3: TensorSpec(
            3, "y2", Space.DM, "bf16", FrozenMapping({"Rows": 256, "N": 4096}), 256 * 4096 * 2
        ),
        4: TensorSpec(
            4, "out", Space.DM, "bf16", FrozenMapping({"Rows": 256, "N": 4096}), 256 * 4096 * 2
        ),
    }
    conc = Program(
        "conc_sub",
        (0, 1),
        (4,),
        (
            Op("heavy", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),
            Op("side_q", "quant", OpRole.QUANT, (0,), (3,)),
            Op("join", "add", OpRole.ADD, (2, 3), (4,)),
        ),
        FrozenMapping(ts),
    )
    doms = populate_candidates(conc, m)
    assert any("_sub_dm" in c.name and c.engine_us(Engine.SUB) > 0 for c in doms["side_q"])
    sol_c = solve(conc, SearchSpec(machine=m))
    assert sol_c.verdict.verified and "_sub_dm" in sol_c.chosen["side_q"]

    ser = Program(
        "serial_ve",
        (0,),
        (3,),
        (Op("only_ve", "ve", OpRole.VE, (0,), (3,)),),
        FrozenMapping({0: ts[0], 3: ts[3]}),
    )
    sol_s = solve(ser, SearchSpec(machine=m))
    assert sol_s.verdict.verified and "_sub_dm" not in sol_s.chosen["only_ve"]


def test_split_proj_overlaps_weight_dma_body_with_mac_body() -> None:
    """Multi-wave split_proj overlaps weight DMA body with MAC body while conserving work."""
    from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step
    from furiosa_opt_scheduler.search.space.loop_fusion import split_proj

    tpl = ShapeTemplate(Space.DM, "bf16", (("Rows", 256), ("K", 64)))
    base = CutCandidate(
        "base",
        "op",
        (tpl, tpl),
        (tpl,),
        (
            Step("w_dma", Engine.DMA, 100.0, (), (1,), 0, 100_000),
            Step("sto_trf", Engine.SUB, 20.0, (0,), (1,)),
            Step("mac", Engine.MAIN, 200.0, (0,), (0, 1)),
        ),
        (2,),
        4,
        16.0,
        8.0,
    )
    chain = split_proj(base, w=10, early_out=False, save_us=0.0)
    cand = CutCandidate(
        "piped", "op", (tpl, tpl), (tpl,), chain.steps, (chain.out_idx,), 4, 16.0, 8.0
    )
    assert abs(cand.engine_us(Engine.DMA) - 100.0) < 1e-6
    assert abs(cand.engine_us(Engine.SUB) - 20.0) < 1e-6
    assert abs(cand.engine_us(Engine.MAIN) - 200.0) < 1e-6
    assert cand.cp_us() < 235.0
    assert cand.cp_us() < base.cp_us() - 60.0


def test_standalone_buf2_overlaps_weight_dma_and_mac_conserving_work() -> None:
    """Standalone buf==2 contractions overlap weight-ring DMA with MAC and conserve work."""
    from furiosa_opt_scheduler.search.space.contraction_step import build_steps

    b1 = build_steps(1, 8, 160.0, 800_000, 0.0, 0, 20.0, 240.0, 0.0, 0, 0.0, Space.DM, 128)
    b2 = build_steps(2, 8, 160.0, 800_000, 0.0, 0, 20.0, 240.0, 0.0, 0, 0.0, Space.DM, 128)
    tpl = ShapeTemplate(Space.DM, "bf16", (("Rows", 256), ("K", 64)))
    from furiosa_opt_scheduler.search.space.cuts import CutCandidate

    c1 = CutCandidate("b1", "mm", (tpl, tpl), (tpl,), b1.steps, (b1.out_idx,), 4, 16.0, 8.0, 64, 1)
    c2 = CutCandidate("b2", "mm", (tpl, tpl), (tpl,), b2.steps, (b2.out_idx,), 4, 16.0, 8.0, 64, 2)
    assert abs(c2.engine_us(Engine.DMA) - 160.0) < 1e-6
    assert abs(c2.engine_us(Engine.SUB) - 20.0) < 1e-6
    assert abs(c2.engine_us(Engine.MAIN) - 240.0) < 1e-6
    assert sum(s.hbm_bytes for s in c2.steps) == 800_000
    assert c2.cp_us() < 265.0
    assert c2.cp_us() < c1.cp_us() - 120.0
