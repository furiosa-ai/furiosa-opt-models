"""Active-engine tests for HBM-mcast AllGather, Broadcast<2> frontier, RLIR checks, and MoE."""

from __future__ import annotations

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import RlirCommand, RlirGraph
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.rlir_defects import DefectKind
from furiosa_opt_scheduler.search.proof.rlir_verify import detect_defects
from furiosa_opt_scheduler.search.space import peer_modes, translayout
from furiosa_opt_scheduler.search.space.ops import populate_all


def test_hbm_multicast_beats_cross_cluster_dmdm_allgather() -> None:
    """HBM-staged multicast beats cross-cluster DM-to-DM AllGather by 3.3-6.0x at 80/320 KiB."""
    m = Machine(chips=2)
    for rows, nb, exp_dm in ((16, 81_920, 4.945), (64, 327_680, 10.407)):
        src = ShapeTemplate(
            Space.DM,
            "bf16",
            (("Rows", rows), ("Width", 2560)),
            (
                AxisCut("Rows", 2, "cluster"),
                AxisCut("Rows", 4, "pe"),
                AxisCut("Width", 64, "slice"),
            ),
            512,
            256,
            False,
            nb,
        )
        dst = ShapeTemplate(
            Space.DM,
            "bf16",
            (("Rows", rows), ("Width", 2560)),
            (
                AxisCut("Width", 2, "cluster"),
                AxisCut("Rows", 4, "pe"),
                AxisCut("Width", 64, "slice"),
            ),
            512,
            256,
            False,
            nb,
        )
        opts = {o.mode: o for o in translayout.options(src, dst, m)}
        assert opts["sram_tdma"].total_us == pytest.approx(exp_dm, abs=0.15)
        assert opts["hbm_repack"].total_us * 3.0 < opts["sram_tdma"].total_us


def test_pcie_bcast2_burst_size_pareto_frontier() -> None:
    """PCIe Broadcast<2> frontier prices 80/320/640/1280 B and prefers 640 B with paired loads."""
    m2 = Machine(chips=2)
    assert peer_modes.bcast2_burst_gbps(80, 128, 1) == pytest.approx(10.0)
    assert peer_modes.bcast2_burst_gbps(320, 128, 1) == pytest.approx(20.5)
    assert peer_modes.bcast2_burst_gbps(640, 256, 1) == pytest.approx(32.8)
    assert peer_modes.bcast2_burst_gbps(1280, 128, 1) == pytest.approx(41.0)
    assert peer_modes.bcast2_burst_gbps(640, 128, 4) == pytest.approx(21.0)

    op = Op(
        "bc",
        "broadcast",
        OpRole.PCIE,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {
                "collective": "broadcast",
                "bcast_burst_bytes": 640,
                "bcast_live_slices": 256,
                "bcast_bursts_per_slice": 1,
                "bcast_paired_load_bytes": 163_840,
            }
        ),
    )
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 64}), 163_840),
        1: TensorSpec(
            1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 64}), 163_840, comm_chips=2
        ),
    }
    prog = Program("bcast2_pareto", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=2)
    pk = populate_all(prog, m2, chips=2)
    sol = fos.solve(prog, fos.SearchSpec(machine=m2, chips=2))
    assert sol.verdict.verified
    c640 = min(c.cp_us() for c in pk.raw["bc"] if c.name.startswith("bcast2_sweet640_"))
    c1280 = min(c.cp_us() for c in pk.raw["bc"] if c.name.startswith("bcast2_contig_"))
    assert c640 < c1280
    assert sol.chosen["bc"].startswith("bcast2_sweet640_")


def test_rlir_verifiers_sub_barrier_pin_and_slice_reduce_pad1() -> None:
    """verify_rlir detects Sub .to_vrf() pinned across barrier and 1 # 8 padded slice reduce."""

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
            cmd(0, "root/sub_vrf", "Renegade::StoVrf", "Sub", "down_s_to_vrf", 0, 2_000, "to_vrf"),
            cmd(1, "root/mc_bar", "Sync", "Main", "MultiChipOnce", 1_000, 5_000, "multichiponce"),
            cmd(
                2,
                "root/cons",
                "Renegade::TuExec",
                "Main",
                "swiglu",
                6_000,
                9_000,
                "act",
                deps=("root/sub_vrf", "root/mc_bar"),
            ),
            cmd(
                3,
                "root/bad_red",
                "Renegade::TuExec",
                "Main",
                "local_sq",
                10_000,
                13_000,
                "inter_slice_reduce row_slices=1 1 # 8",
            ),
        ),
    )
    bad_kinds = {d.kind for d in detect_defects(g_bad, m)}
    assert DefectKind.SUB_BARRIER_PIN in bad_kinds
    assert DefectKind.SLICE_REDUCE_PAD1 in bad_kinds

    g_clean = RlirGraph(
        schema="1.0",
        commands=(
            cmd(0, "root/mc_bar", "Sync", "Main", "MultiChipOnce", 0, 4_000, "multichiponce"),
            cmd(
                1,
                "root/sub_vrf",
                "Renegade::StoVrf",
                "Sub",
                "down_s_to_vrf",
                4_500,
                5_500,
                "to_vrf",
                deps=("root/mc_bar",),
            ),
            cmd(
                2,
                "root/cons",
                "Renegade::TuExec",
                "Main",
                "swiglu",
                6_000,
                9_000,
                "act",
                deps=("root/sub_vrf",),
            ),
            cmd(
                3,
                "root/ok_red",
                "Renegade::TuExec",
                "Main",
                "local_sq",
                10_000,
                11_000,
                "inter_slice_reduce row_slices=2",
            ),
        ),
    )
    clean_kinds = {d.kind for d in detect_defects(g_clean, m)}
    assert DefectKind.SUB_BARRIER_PIN not in clean_kinds
    assert DefectKind.SLICE_REDUCE_PAD1 not in clean_kinds


def test_moe_paircl_19p2_active_pairgroup_and_blockwise_gather() -> None:
    """Active MoE prices PairCl (19.2 us/pair), active PairGroups, and 1.17 TB/s blockwise."""
    m2 = Machine(chips=2)

    def solve_moe(name: str, attrs: dict[str, object]) -> tuple[str, dict[str, float]]:
        sh = ContractionShape(64, 2048, 512, groups=256, fp8=True)
        wb = 256 * 2048 * 512 * 3 // 2
        ts = {
            0: TensorSpec(
                0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "K": 2048}), 262_144
            ),
            1: TensorSpec(
                1, "w", Space.HBM, "fp8", FrozenMapping({"E": 256}), wb, weight_bytes=wb, fp8=True
            ),
            2: TensorSpec(
                2, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 2048}), 262_144
            ),
        }
        op = Op("moe", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh, attrs=FrozenMapping(attrs))
        prog = Program(name, (0, 1), (2,), (op,), FrozenMapping(ts), chips_hint=2)
        pk = populate_all(prog, m2, chips=2)
        sol = fos.solve(prog, fos.SearchSpec(machine=m2, chips=2))
        assert sol.verdict.verified
        best: dict[str, float] = {}
        for c in pk.raw["moe"]:
            k = c.name.split("_k")[0]
            best[k] = min(best.get(k, 1e9), c.cp_us())
        return sol.chosen["moe"], best

    ch23, b23 = solve_moe(
        "moe_b16_2g", {"active_experts": 23, "active_pair_groups": 2, "paircl_dispatch": True}
    )
    assert b23["active_pairgroup_burst"] < b23["paircl_active_moe"] < b23["supergroup_fixed_moe"]
    assert ch23.startswith("active_pairgroup_burst_")

    ch60, b60 = solve_moe(
        "moe_b8_bw",
        {"active_experts": 60, "paircl_dispatch": True, "blockwise_active_gather": True},
    )
    assert b60["blockwise_active_gather"] < b60["supergroup_fixed_moe"] < b60["paircl_active_moe"]
    assert ch60.startswith("blockwise_active_gather_")
