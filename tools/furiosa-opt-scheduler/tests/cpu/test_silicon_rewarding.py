"""Tests for block-paged KV decode, DM spill, SP slab/dtype, and prefill/chunk regimes."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.api import (
    SearchSpec,
    prove_interval_bounds,
    sequence_parallel_program,
    solve,
)
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.space.ops import populate_all


def make_ts(
    vid: int,
    name: str,
    space: Space,
    dtype: str,
    axes: dict[str, int],
    nbytes: int,
    *,
    wb: int = 0,
    sh: ContractionShape | None = None,
    comm: int | None = None,
) -> TensorSpec:
    return TensorSpec(vid, name, space, dtype, FrozenMapping(axes), nbytes, wb, sh, comm_chips=comm)


def test_paged_decode() -> None:
    """Block-paged multi-row decode pipelines KV trips monotonically without 32 KiB PERT bloat."""
    m = Machine()
    iv = m.interval_pair()
    kv_b = 536_870_912
    lo_g = laws.paged_kv_gather(iv.lo, kv_b, kv_b // 32_768, block_paged=True)
    nom_g = laws.paged_kv_gather(m, kv_b, kv_b // 32_768, block_paged=True)
    hi_g = laws.paged_kv_gather(iv.hi, kv_b, kv_b // 32_768, block_paged=True)
    assert lo_g <= nom_g + 1e-9 and nom_g <= hi_g + 1e-9
    raw_g = laws.paged_kv_gather(m, kv_b, kv_b // 32_768, block_paged=False)
    assert nom_g < raw_g - 250.0

    for rows, ctx, kv_tot, ub_cap in (
        (8, 32768, 536_870_912, 650.0),
        (32, 16384, 1_073_741_824, 1200.0),
    ):
        ts = {
            0: make_ts(0, "q", Space.DM, "bf16", {"Rows": rows, "QKV": 4096}, rows * 8192),
            1: make_ts(1, "kv", Space.HBM, "bf16", {"Rows": rows, "KV": ctx * 1024}, kv_tot),
            2: make_ts(2, "o", Space.DM, "bf16", {"Rows": rows, "O": 3072}, rows * 6144),
        }
        attrs = FrozenMapping(
            {"ctx": ctx, "causal": False, "allow_fp8_pv": False, "random_512b": False}
        )
        prog = Program(
            f"dec_{rows}_{ctx}",
            (0, 1),
            (2,),
            (Op("att", "att", OpRole.ATTEND, (0, 1), (2,), attrs=attrs),),
            FrozenMapping(ts),
        )
        sol = solve(prog, SearchSpec(machine=m))
        ib = prove_interval_bounds(prog, sol, m)
        assert sol.verdict.verified and ib.verified
        assert "k128_b2" in sol.chosen["att"]
        assert sol.upper_bound_us < ub_cap


def test_dm_spill() -> None:
    """Wide stationary projections exceeding 64 KiB/slice spill DM and auto-select chunked tiles."""
    m = Machine()
    iv = m.interval_pair()
    ok = laws.dm_spill_cost(m, 60 * 1024)
    assert ok.fits and ok.spill_us == 0.0
    lo_s = laws.dm_spill_cost(iv.lo, 108 * 1024)
    nom_s = laws.dm_spill_cost(m, 108 * 1024)
    hi_s = laws.dm_spill_cost(iv.hi, 108 * 1024)
    assert not nom_s.fits and nom_s.spill_us > 0.0
    assert lo_s.spill_us <= nom_s.spill_us + 1e-9 and nom_s.spill_us <= hi_s.spill_us + 1e-9

    rows, k, n_wide = 1024, 2560, 4608
    sh = ContractionShape(rows, k, n_wide, fp8=False, sharded=True)
    wb = k * n_wide * 2
    ts = {
        0: make_ts(0, "a", Space.DM, "bf16", {"Rows": rows, "K": k}, rows * k * 2),
        1: make_ts(1, "w", Space.HBM, "bf16", {"K": k, "N": n_wide}, wb, wb=wb),
        2: make_ts(2, "y", Space.DM, "bf16", {"Rows": rows, "N": n_wide}, rows * n_wide * 2, sh=sh),
    }
    prog = Program(
        "wide_proj",
        (0, 1),
        (2,),
        (Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    pack = populate_all(prog, m)
    wei_1024 = [c for c in pack.raw["proj"] if c.name.startswith("wei_") and c.tile_rows == 1024]
    wei_256 = [c for c in pack.raw["proj"] if c.name.startswith("wei_") and c.tile_rows == 256]
    assert wei_1024 and wei_256
    assert min(c.cp_us() for c in wei_256) < min(c.cp_us() for c in wei_1024)
    sol = solve(prog, SearchSpec(machine=m))
    ib = prove_interval_bounds(prog, sol, m)
    assert sol.verdict.verified and ib.verified
    chosen = next(c for c in pack.pruned["proj"] if c.name == sol.chosen["proj"])
    assert chosen.tile_rows < 1024


def test_sp_collectives() -> None:
    """SP collectives quantize small rows to Q2 over Q8 and select bf16 partials over f32."""
    m4 = Machine(chips=4)
    iv4 = m4.interval_pair()
    q2_b = laws.sp_slab_bytes(1, 2560, 4, slab_min_rows=8)
    q8_b = laws.sp_slab_bytes(1, 2560, 4, slab_min_rows=32)
    assert q8_b == 4 * q2_b

    lo_c = laws.sp_collective_us(iv4.lo, 1024, 2560, 4, partial_dtype="bf16")
    nom_c = laws.sp_collective_us(m4, 1024, 2560, 4, partial_dtype="bf16")
    hi_c = laws.sp_collective_us(iv4.hi, 1024, 2560, 4, partial_dtype="bf16")
    f32_c = laws.sp_collective_us(m4, 1024, 2560, 4, partial_dtype="f32")
    assert lo_c <= nom_c + 1e-9 and nom_c <= hi_c + 1e-9
    assert nom_c < f32_c

    ts = {
        0: make_ts(0, "x", Space.DM, "f32", {"Rows": 1, "H": 2560}, 10240),
        1: make_ts(1, "y", Space.DM, "bf16", {"Rows": 1, "H": 2560}, 5120, comm=4),
    }
    attrs = FrozenMapping(
        {"collective": "reduce_scatter", "allow_slab_tiers": True, "allow_partial_dtypes": True}
    )
    op = Op("rs", "rs", OpRole.PCIE, (0,), (1,), True, attrs=attrs)
    prog = Program("sp4_rs", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=4)
    pack = populate_all(prog, m4, chips=4)
    raw_names = {c.name for c in pack.raw["rs"]}
    assert any("_q2_bf16_" in n for n in raw_names)
    assert any("_q8_f32_" in n for n in raw_names)
    sol = solve(prog, SearchSpec(machine=m4, chips=4))
    ib = prove_interval_bounds(prog, sol, SearchSpec(machine=m4, chips=4))
    assert sol.verdict.verified and ib.verified
    assert "_q2_bf16_" in sol.chosen["rs"]

    # sequence_parallel_program attaches Q2 slab_min_rows and bf16 partial_dtype on RS.
    ts_f = {
        0: make_ts(0, "i", Space.HBM, "bf16", {"Rows": 64, "H": 1024}, 64 * 2048),
        1: make_ts(1, "c", Space.HBM, "bf16", {"Rows": 64, "H": 1024}, 64 * 2048),
        2: make_ts(2, "a", Space.DM, "bf16", {"Rows": 64, "H": 1024}, 64 * 2048, comm=4),
        3: make_ts(3, "o", Space.HBM, "bf16", {"Rows": 64, "H": 1024}, 64 * 2048),
        4: make_ts(4, "f", Space.HBM, "bf16", {"Rows": 64, "H": 1024}, 64 * 2048),
    }
    body = (
        Op(
            "ar",
            "pcie",
            OpRole.PCIE,
            (1,),
            (2,),
            True,
            attrs=FrozenMapping({"collective": "allreduce"}),
        ),
        Op("add", "add", OpRole.ADD, (1, 2), (3,)),
    )
    p_fold = Program(
        "sp_f",
        (0,),
        (4,),
        (Fold("l", "L", 2, (0,), (1,), (3,), (4,), body),),
        FrozenMapping(ts_f),
        chips_hint=4,
    )
    sp_p = sequence_parallel_program(p_fold, 4)
    rs_op = next(o for o in sp_p.all_ops() if o.attrs.get("collective") == "reduce_scatter")
    assert rs_op.attrs.get("slab_min_rows") == 8
    assert rs_op.attrs.get("partial_dtype") == "bf16"


def test_prefill_chunks() -> None:
    """Prefill selects 1-window at 2 windows and multi-window at >=3; chunk size crosses at >128."""
    m = Machine()
    iv = m.interval_pair()
    w2 = laws.prefill_window_cost(m, 1024, 4224, 1024, 2_097_152)
    w4 = laws.prefill_window_cost(m, 1024, 4224, 4096, 8_388_608)
    assert w2.active_windows == 2 and not w2.prefer_multi and w2.single_us < w2.multi_us
    assert w4.active_windows == 8 and w4.prefer_multi and w4.multi_us < w4.single_us
    w4_lo = laws.prefill_window_cost(iv.lo, 1024, 4224, 4096, 8_388_608)
    w4_hi = laws.prefill_window_cost(iv.hi, 1024, 4224, 4096, 8_388_608)
    assert w4_lo.multi_us <= w4.multi_us + 1e-9 and w4.multi_us <= w4_hi.multi_us + 1e-9

    for ctx, expect_mw in ((1024, False), (4096, True)):
        ts = {
            0: make_ts(0, "q", Space.DM, "bf16", {"Rows": 1024, "Q": 4096}, 1024 * 8192),
            1: make_ts(1, "kv", Space.HBM, "bf16", {"Ctx": ctx, "KV": 1024}, ctx * 2048),
            2: make_ts(2, "o", Space.DM, "bf16", {"Rows": 1024, "O": 4096}, 1024 * 8192),
        }
        attrs = FrozenMapping(
            {"ctx": ctx, "causal": True, "allow_fp8_pv": False, "random_512b": False}
        )
        prog = Program(
            f"pf_{ctx}",
            (0, 1),
            (2,),
            (Op("att", "att", OpRole.ATTEND, (0, 1), (2,), attrs=attrs),),
            FrozenMapping(ts),
        )
        sol = solve(prog, SearchSpec(machine=m))
        ib = prove_interval_bounds(prog, sol, m)
        assert sol.verdict.verified and ib.verified
        assert ("_mw_" in sol.chosen["att"]) is expect_mw

    c64_small = laws.chunk_tile_cost(m, 64, 64, 0.25)
    c256_small = laws.chunk_tile_cost(m, 64, 256, 0.25)
    assert c64_small.total_us < c256_small.total_us

    c64_big = laws.chunk_tile_cost(m, 1024, 64, 0.25)
    c256_big = laws.chunk_tile_cost(m, 1024, 256, 0.25)
    assert c256_big.total_us < c64_big.total_us

    with pytest.raises(ValueError, match="nonnegative"):
        laws.dm_spill_cost(m, -1)
