"""Tests for low-batch recurrent/contraction/decode-attention and 2-chip link calibration."""

from __future__ import annotations

import subprocess
import sys

from furiosa_opt_scheduler.api import SearchSpec, prove_interval_bounds, solve
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import kernel_laws as kl, laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.space.ops import populate_all


def test_small_batch_recurrent_emits_decode_alongside_wy_chunk() -> None:
    """State <= 1 MiB emits gdn_decode alongside wy_chunk_dm only when rows <= 8."""
    m = Machine()
    for rows, expect_decode in ((1, True), (8, True), (64, False)):
        st_b = 1 * 24 * 128 * 128 * 2
        ts = {
            0: TensorSpec(
                0,
                "state",
                Space.HBM,
                "bf16",
                FrozenMapping({"Rows": 1, "V": 24, "K": 128, "D": 128}),
                st_b,
            ),
            1: TensorSpec(
                1,
                "qkv",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "QKV": 5120}),
                rows * 5120 * 2,
            ),
            2: TensorSpec(
                2,
                "out",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "O": 3072}),
                rows * 3072 * 2,
            ),
        }
        prog = Program(
            f"rec_r{rows}",
            (0, 1),
            (2,),
            (Op("rec", "gdn_rec", OpRole.WY, (0, 1), (2,)),),
            FrozenMapping(ts),
        )
        pack = populate_all(prog, m)
        names = {c.name for c in pack.raw["rec"]}
        assert "wy_chunk_dm" in names
        has_dec = any(n.startswith("gdn_decode_") for n in names)
        assert has_dec is expect_decode
        sol = solve(prog, SearchSpec(machine=m))
        ib = prove_interval_bounds(prog, sol, m)
        assert sol.verdict.verified and ib.verified
        if rows == 1:
            assert sol.chosen["rec"].startswith("gdn_decode_")
            assert sol.upper_bound_us < 20.0
        elif not expect_decode:
            assert sol.chosen["rec"] == "wy_chunk_dm"


def test_single_row_wide_weight_contraction_pipelines_stationary_tiles() -> None:
    """Single-row wide weights allow buf=2 stationary weight tiling without overflow."""
    m = Machine()
    r, k, n = 1, 5120, 8704
    sh = ContractionShape(r, k, n, fp8=True)
    wb = k * n
    ts = {
        0: TensorSpec(0, "a", Space.DM, "fp8", FrozenMapping({"Rows": r, "K": k}), r * k),
        1: TensorSpec(
            1, "w", Space.HBM, "fp8", FrozenMapping({"K": k, "N": n}), wb, weight_bytes=wb
        ),
        2: TensorSpec(
            2, "y", Space.DM, "bf16", FrozenMapping({"Rows": r, "N": n}), r * n * 2, contraction=sh
        ),
    }
    prog = Program(
        "b1_wide_fp8",
        (0, 1),
        (2,),
        (Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    pack = populate_all(prog, m)
    wei_b2 = [c for c in pack.raw["proj"] if c.name.startswith("wei_") and "_b2_" in c.name]
    assert wei_b2
    sol = solve(prog, SearchSpec(machine=m))
    ib = prove_interval_bounds(prog, sol, m)
    assert sol.verdict.verified and ib.verified
    assert sol.upper_bound_us < 60.0

    sh_lg = ContractionShape(64, k, n, fp8=True)
    ts_lg = {
        0: TensorSpec(0, "a", Space.DM, "fp8", FrozenMapping({"Rows": 64, "K": k}), 64 * k),
        1: TensorSpec(
            1, "w", Space.HBM, "fp8", FrozenMapping({"K": k, "N": n}), wb, weight_bytes=wb
        ),
        2: TensorSpec(
            2,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 64, "N": n}),
            64 * n * 2,
            contraction=sh_lg,
        ),
    }
    prog_lg = Program(
        "b64_wide_fp8",
        (0, 1),
        (2,),
        (Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh_lg),),
        FrozenMapping(ts_lg),
    )
    pack_lg = populate_all(prog_lg, m)
    wei_b1 = [c for c in pack_lg.raw["proj"] if c.name.startswith("wei_") and c.buffering == 1]
    wei_b2_lg = [c for c in pack_lg.raw["proj"] if c.name.startswith("wei_") and c.buffering == 2]
    assert wei_b1 and wei_b2_lg
    assert min(c.cp_us() for c in wei_b1) > 60.0
    assert min(c.cp_us() for c in wei_b2_lg) < 60.0


def test_single_row_long_context_decode_attention_uses_split_k_monotonically() -> None:
    """Single-row long-context decode distributes KV tiles across slices monotonically."""
    m = Machine()
    iv = m.interval_pair()
    lo_v = kl.attend_softmax_bcast_us(iv.lo, 1, 4096, 32_768, 33_554_432, 1, causal=False)
    nom_v = kl.attend_softmax_bcast_us(m, 1, 4096, 32_768, 33_554_432, 1, causal=False)
    hi_v = kl.attend_softmax_bcast_us(iv.hi, 1, 4096, 32_768, 33_554_432, 1, causal=False)
    assert lo_v <= nom_v + 1e-9 and nom_v <= hi_v + 1e-9
    assert nom_v < 100.0

    # Multi-row decode (rows > 16) retains unsplit 64-key tiling.
    multi_v = kl.attend_softmax_bcast_us(m, 32, 4096, 1024, 1048576, 1, causal=False)
    single_v = kl.attend_softmax_bcast_us(m, 1, 4096, 1024, 1048576, 1, causal=False)
    assert single_v < multi_v


def test_two_chip_pcie_p2p_and_hbm_bounce_calibration() -> None:
    """2-chip DM P2P prices ~20-25 us at 256 KiB and avoids 4-chip small-payload sync inflation."""
    m2 = Machine(chips=2)
    iv2 = m2.interval_pair()
    dm_256k = laws.pcie_p2p(m2, 262_144, to_hbm=False)
    assert 18.0 <= dm_256k <= 26.0
    assert laws.pcie_p2p(iv2.lo, 262_144, to_hbm=False) <= dm_256k + 1e-9
    assert dm_256k <= laws.pcie_p2p(iv2.hi, 262_144, to_hbm=False) + 1e-9
    assert laws.pcie_p2p(m2, 2_097_152, to_hbm=True) < laws.pcie_p2p(m2, 2_097_152, to_hbm=False)

    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 2048}), 262_144),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 2048}), 262_144),
    }
    op = Op(
        "ar", "allreduce", OpRole.PCIE, (0,), (1,), attrs=FrozenMapping({"collective": "allreduce"})
    )
    prog = Program("tp2_ar", (0,), (1,), (op,), FrozenMapping(ts))

    pack2 = populate_all(prog, m2, chips=2)
    by_name2 = {c.name: c.cp_us() for c in pack2.raw["ar"]}
    assert 18.0 <= by_name2["pcie_pair_dm"] <= 26.0
    assert by_name2["pcie_pair_hbm"] < 40.0

    # 4-chip collective keeps dual-switch multi-chip sync + small-payload HBM bounce overhead.
    m4 = Machine(chips=4)
    pack4 = populate_all(prog, m4, chips=4)
    by_name4 = {c.name: c.cp_us() for c in pack4.raw["ar"]}
    assert by_name4["pcie_2xtp2_hbm"] > by_name2["pcie_pair_hbm"] + 25.0


def test_cli_module_main_help_exits_zero() -> None:
    """Running python -m furiosa_opt_scheduler.cli --help works cleanly."""
    proc = subprocess.run(
        [sys.executable, "-m", "furiosa_opt_scheduler.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "furiosa-opt-schedule" in proc.stdout
