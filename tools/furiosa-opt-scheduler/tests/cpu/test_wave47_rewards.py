"""Active-engine and RLIR tests for OutCl/WideCl, row staging, xcluster Broadcast<2>, Sub VRF."""

from __future__ import annotations

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler.cost.timeline import DmPortMode, TimelineStep, simulate_timeline
from furiosa_opt_scheduler.ir.program import (
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import RlirCommand, RlirGraph
from furiosa_opt_scheduler.machine import dma_laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.rlir_defects import DefectKind
from furiosa_opt_scheduler.search.proof.rlir_verify import detect_defects


def test_outcl_vs_widecl_crossover_through_solver() -> None:
    """Solver picks OutCl at local_rows<=128 and WideCl at local_rows>=257."""
    m = Machine(chips=4)
    wb = 24 * 1024 * 1024
    for local_rows, want_prefix in ((4, "shared_outcl_128"), (448, "shared_widecl_256")):
        op = Op(
            "shared_w",
            "multicast",
            OpRole.MULTICAST,
            (0,),
            (1,),
            attrs=FrozenMapping(
                {"allow_out_cluster": True, "local_rows": local_rows, "weight_bytes": wb}
            ),
        )
        ts = {
            0: TensorSpec(0, "w_hbm", Space.HBM, "fp8", FrozenMapping({"W": wb}), wb),
            1: TensorSpec(1, "w_dm", Space.DM, "fp8", FrozenMapping({"W": wb}), wb),
        }
        prog = Program(f"outcl_{local_rows}", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=4)
        sol = fos.solve(prog, fos.SearchSpec(machine=m, chips=4))
        assert sol.verdict.verified
        assert sol.chosen["shared_w"] == want_prefix


def test_direct_2048b_row_copy_beats_64b_dm_staged_by_18x() -> None:
    """Direct 2048-B HBM row copy beats 64-B DM-staged scatter (~0.9 vs ~17.8 us/L) in solver."""
    m = Machine(chips=2)
    nb = 128 * 1024
    u_dir = dma_laws.row_stage_us(m, nb, 2048, active_slices=256)
    u_stg = dma_laws.row_stage_us(m, nb, 64, active_slices=256)
    assert u_dir == pytest.approx(0.894, abs=0.05)
    assert u_stg == pytest.approx(17.75, abs=0.15)
    assert u_stg / u_dir >= 17.0

    op = Op(
        "extract_kv",
        "dma",
        OpRole.GATHER,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {
                "transfer_nbytes": nb,
                "row_burst_bytes": 2048,
                "dm_stage_burst_bytes": 64,
                "active_slices": 256,
            }
        ),
    )
    ts = {
        0: TensorSpec(0, "src", Space.HBM, "bf16", FrozenMapping({"Rows": 64}), nb),
        1: TensorSpec(1, "dst", Space.HBM, "bf16", FrozenMapping({"Rows": 64}), nb),
    }
    prog = Program("row_copy", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=2)
    sol = fos.solve(prog, fos.SearchSpec(machine=m, chips=2))
    assert sol.verdict.verified
    assert sol.chosen["extract_kv"] == "dma_hbm_direct_row"


def test_tdma_ring_contention_and_xcluster_bcast2_in_timeline() -> None:
    """simulate_timeline charges TDMA preload ring contention and xcluster Broadcast<2> stall."""
    m = Machine(chips=2)
    hb = 24 * 1024 * 1024
    base_u = dma_laws.gather(m, hb, trusted=True)
    res_def = simulate_timeline((TimelineStep("pre", Engine.DMA, base_u, (), 0, hb),), m)
    res_ov = simulate_timeline(
        (TimelineStep("pre", Engine.DMA, base_u, (), 0, hb, dm_port=DmPortMode.TDMA_RING_CONTEND),),
        m,
    )
    assert res_ov.makespan_us - res_def.makespan_us == pytest.approx(hb / (m.stream_tbps * 1e6))

    tile_b = 655_360
    own_u = dma_laws.store(m, tile_b, 256, active_slices=512) + dma_laws.gather(m, tile_b)
    bc_u = 30.0
    t_own = simulate_timeline(
        (
            TimelineStep("bcast2", Engine.COLLECTIVE, bc_u, (), tile_b),
            TimelineStep("own_hbm", Engine.DMA, own_u, (), 0, tile_b),
        ),
        m,
    )
    t_xc = simulate_timeline(
        (
            TimelineStep("bcast2", Engine.COLLECTIVE, bc_u, (), tile_b),
            TimelineStep(
                "xcl_dm",
                Engine.DMA,
                own_u,
                (),
                0,
                tile_b,
                dm_port=DmPortMode.SRAM_XCLUSTER,
                sram_write_bytes=tile_b,
            ),
        ),
        m,
    )
    delta = t_xc.makespan_us - t_own.makespan_us
    assert 5.5 <= delta <= 6.5


def test_solver_prefers_dm_router_plan_conj_precomp_and_3way_residual() -> None:
    """Solver picks DM router->plan fusion, precomputed conjugate rot, and DM 3-way residual."""
    m = Machine(chips=4)
    # 1. DM router->plan fusion + PoolTile32 + Broadcast01(8,4)
    op_rp = Op(
        "rp",
        "route_plan",
        OpRole.OTHER,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {"router_plan_dm_fused": True, "pool_tile_32": True, "bcast01_32sl": True}
        ),
    )
    ts_rp = {
        0: TensorSpec(0, "logits", Space.DM, "bf16", FrozenMapping({"Rows": 448}), 448 * 256),
        1: TensorSpec(1, "plan", Space.DM, "bf16", FrozenMapping({"Rows": 448}), 448 * 256),
    }
    sol_rp = fos.solve(
        Program("rp_fuse", (0,), (1,), (op_rp,), FrozenMapping(ts_rp), chips_hint=4),
        fos.SearchSpec(machine=m, chips=4),
    )
    assert sol_rp.verdict.verified
    assert sol_rp.chosen["rp"] == "route_plan_dm_fused"

    # 2. Precomputed conjugate RoPE + UnitRmsNorm(q)
    op_att = Op(
        "sp_att",
        "attend",
        OpRole.ATTEND,
        (0, 1),
        (2,),
        attrs=FrozenMapping(
            {"unit_rms_norm_q": True, "conjugate_rot_o": True, "rows": 448, "ctx": 2048}
        ),
    )
    ts_att = {
        0: TensorSpec(0, "q", Space.DM, "bf16", FrozenMapping({"Rows": 448, "D": 128}), 448 * 256),
        1: TensorSpec(1, "kv", Space.HBM, "fp8", FrozenMapping({"Ctx": 2048, "D": 128}), 262_144),
        2: TensorSpec(2, "o", Space.DM, "bf16", FrozenMapping({"Rows": 448, "D": 128}), 448 * 256),
    }
    sol_att = fos.solve(
        Program("att_conj", (0, 1), (2,), (op_att,), FrozenMapping(ts_att), chips_hint=4),
        fos.SearchSpec(machine=m, chips=4),
    )
    assert sol_att.verdict.verified
    assert sol_att.chosen["sp_att"].startswith("attend_conj_precomp")

    # 3. DM-resident 3-way fused residual carry
    nb_res = 2048 * 2560 * 2
    op_res = Op(
        "res_add",
        "add",
        OpRole.ADD,
        (0,),
        (1,),
        attrs=FrozenMapping({"residual_dm_carry": True, "fused_3way_add": True}),
    )
    ts_res = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 2048, "H": 2560}), nb_res),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 2048, "H": 2560}), nb_res),
    }
    sol_res = fos.solve(
        Program("res_3way", (0,), (1,), (op_res,), FrozenMapping(ts_res), chips_hint=2),
        fos.SearchSpec(machine=Machine(chips=2), chips=2),
    )
    assert sol_res.verdict.verified
    assert sol_res.chosen["res_add"].startswith("add_dm_fused_3way")


def test_rlir_sub_vrf_fill_contend_red_and_green() -> None:
    """detect_defects flags Sub::to_vrf after land_panel before fill_trf and passes hoisted."""

    def cmd(
        idx: int,
        path: str,
        kind: str,
        ctx: str,
        name: str,
        b: int,
        e: int,
        detail: str,
        deps: tuple[str, ...] = (),
    ) -> RlirCommand:
        return RlirCommand(idx, path, kind, ctx, name, b, e, deps, (), (), (), (), (), detail)

    m = Machine(chips=2)
    g_bad = RlirGraph(
        schema="1.0",
        commands=(
            cmd(0, "root/lp0", "Renegade::Dma", "Main", "land_panel_0", 0, 15_000, "land_panel"),
            cmd(
                1,
                "root/sc_vrf",
                "Renegade::StoVrf",
                "Sub",
                "load_scale_tile",
                15_000,
                17_500,
                "to_vrf",
                deps=("root/lp0",),
            ),
            cmd(
                2,
                "root/ft0",
                "Renegade::StoTrf",
                "Sub",
                "fill_trf_0",
                17_500,
                20_000,
                "fill_trf",
                deps=("root/sc_vrf",),
            ),
        ),
    )
    bad = [d for d in detect_defects(g_bad, m) if d.kind == DefectKind.SUB_VRF_FILL_CONTEND]
    assert len(bad) == 1
    assert bad[0].us >= 2.25

    g_good = RlirGraph(
        schema="1.0",
        commands=(
            cmd(0, "root/sc_vrf", "Renegade::StoVrf", "Sub", "load_scale_tile", 0, 2_000, "to_vrf"),
            cmd(
                1, "root/lp0", "Renegade::Dma", "Main", "land_panel_0", 2_000, 17_000, "land_panel"
            ),
            cmd(
                2,
                "root/ft0",
                "Renegade::StoTrf",
                "Sub",
                "fill_trf_0",
                17_000,
                19_500,
                "fill_trf",
                deps=("root/lp0",),
            ),
        ),
    )
    good = [d for d in detect_defects(g_good, m) if d.kind == DefectKind.SUB_VRF_FILL_CONTEND]
    assert not good
