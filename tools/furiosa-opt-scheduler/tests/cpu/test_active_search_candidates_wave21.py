"""TDD RED->GREEN tests for active L17/L18, DpPair, BandOuter, and Shared-KV/N2 search."""

from __future__ import annotations

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler import Machine, SearchSpec, prove_interval_bounds, ratchet
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.search.space.ops import populate_all


def make_fp8_proj(rows: int, k: int, n: int) -> Program:
    sh = ContractionShape(rows, k, n, groups=1, fp8=True)
    ts = {
        0: TensorSpec(0, "a", Space.DM, "fp8", FrozenMapping({"Rows": rows, "K": k}), rows * k),
        1: TensorSpec(
            1, "w", Space.HBM, "fp8", FrozenMapping({"K": k, "N": n}), k * n, weight_bytes=k * n
        ),
        2: TensorSpec(
            2,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": n}),
            rows * n * 2,
            contraction=sh,
        ),
    }
    op = Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh)
    return Program(f"fp8_r{rows}", (0, 1), (2,), (op,), FrozenMapping(ts))


def make_bf16_multipass_proj(
    rows: int, k: int, n: int, *, routing: str = "", passes: int = 0
) -> Program:
    sh = ContractionShape(rows, k, n, groups=1, fp8=False)
    ts = {
        0: TensorSpec(
            0, "a", Space.DM, "bf16", FrozenMapping({"Rows": rows, "K": k}), rows * k * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": k, "N": n}),
            k * n * 2,
            weight_bytes=k * n * 2,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": n}),
            rows * n * 2,
            contraction=sh,
        ),
    }
    attrs: dict[str, object] = {}
    if routing:
        attrs["routing"] = routing
    if passes > 0:
        attrs["passes"] = passes
    op = Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh, attrs=FrozenMapping(attrs))
    return Program(f"bf16_{k}x{n}_r{rows}", (0, 1), (2,), (op,), FrozenMapping(ts))


def make_attend_prog(
    label: str,
    rows: int,
    ctx: int,
    qd: int,
    kv_dim: int,
    kv_b: int,
    *,
    causal: bool,
    shared_prefix: bool = False,
) -> Program:
    ts = {
        0: TensorSpec(
            0, "q", Space.DM, "bf16", FrozenMapping({"Rows": rows, "Q": qd}), rows * qd * 2
        ),
        1: TensorSpec(1, "kv", Space.HBM, "bf16", FrozenMapping({"Ctx": ctx, "KV": kv_dim}), kv_b),
        2: TensorSpec(
            2, "o", Space.DM, "bf16", FrozenMapping({"Rows": rows, "O": qd}), rows * qd * 2
        ),
    }
    attrs: dict[str, object] = {
        "ctx": ctx,
        "causal": causal,
        "random_512b": False,
        "allow_fp8_pv": False,
    }
    if shared_prefix:
        attrs["shared_prefix"] = True
    op = Op("attn", "attend", OpRole.ATTEND, (0, 1), (2,), attrs=FrozenMapping(attrs))
    return Program(label, (0, 1), (2,), (op,), FrozenMapping(ts))


def test_solver_selects_dp_pair_for_small_batch_fp8_and_full_chip_for_wide_batch() -> None:
    """CP-SAT chooses dp_pair for B=1..8 FP8 projections and full_chip for B=256."""
    m = Machine(chips=1)

    # RED: ignoring 2-cluster DP-pair weight halving flips small-batch FP8 ranking.
    red = ratchet.Pair(
        "naive_full_chip_small_batch_fp8_flip",
        ratchet.Arm("dp_pair", 18.3, 29.5),
        ratchet.Arm("full_chip", 29.5, 18.3),
        noise=0.5,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: B=1, B=8, B=32 select dp_pair with halved weight HBM traffic; B=256 selects full_chip.
    for rows in (1, 8, 32):
        prog = make_fp8_proj(rows, 5120, 5120)
        pack = populate_all(prog, m)
        assert any(c.name.startswith("dp_pair_") for c in pack.raw["proj"])
        assert any(c.name.startswith("wei_") for c in pack.raw["proj"])
        sol = fos.solve(prog, SearchSpec(machine=m))
        iv = prove_interval_bounds(prog, sol, m)
        assert sol.verdict.verified and iv.verified
        assert sol.chosen["proj"].startswith("dp_pair_")
        dp_cand = next(c for c in pack.raw["proj"] if c.name == sol.chosen["proj"])
        full_best = min(
            (c for c in pack.raw["proj"] if c.name.startswith("wei_")), key=lambda c: c.cp_us()
        )
        assert dp_cand.cp_us() < full_best.cp_us()
        dp_w_bytes = sum(s.hbm_bytes for s in dp_cand.steps if "w_dma" in s.name)
        assert dp_w_bytes == (5120 * 5120) // 2
        assert iv.l_phys_us <= sol.lower_bound_us + 1e-3
        assert sol.upper_bound_us <= iv.u_phys_us + 1e-3

    wide = make_fp8_proj(256, 5120, 5120)
    wide_pack = populate_all(wide, m)
    assert not any(c.name.startswith("dp_pair_") for c in wide_pack.raw["proj"])
    sol_w = fos.solve(wide, SearchSpec(machine=m))
    iv_w = prove_interval_bounds(wide, sol_w, m)
    assert sol_w.verdict.verified and iv_w.verified
    assert not sol_w.chosen["proj"].startswith("dp_pair_")


def test_solver_selects_band_outer_on_wide_replicated_and_slab_outer_on_ring() -> None:
    """CP-SAT chooses band_outer for input>4096 multi-pass Replicated and slab_outer for Ring."""
    m = Machine(chips=1)

    # RED: ignoring slab-outer Replicated broadcast repetition flips wide multi-pass ranking.
    red = ratchet.Pair(
        "naive_slab_outer_replicated_flip",
        ratchet.Arm("band_outer", 187.0, 4087.0),
        ratchet.Arm("slab_outer", 4087.0, 187.0),
        noise=5.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: input > 4096 multi-pass Replicated selects band_outer over slab_outer.
    for k, n in ((5120, 14336), (14336, 4096)):
        prog = make_bf16_multipass_proj(256, k, n)
        pack = populate_all(prog, m)
        bo = [c for c in pack.raw["proj"] if c.name.startswith("band_outer_")]
        so = [c for c in pack.raw["proj"] if c.name.startswith("slab_outer_")]
        assert bo and so
        assert min(c.cp_us() for c in bo) < min(c.cp_us() for c in so) * 0.25
        sol = fos.solve(prog, SearchSpec(machine=m))
        iv = prove_interval_bounds(prog, sol, m)
        assert sol.verdict.verified and iv.verified
        assert sol.chosen["proj"].startswith("band_outer_")
        assert iv.l_phys_us <= sol.lower_bound_us + 1e-3

    # GREEN: input <= 4096 Ring multi-pass selects slab_outer over band_outer.
    ring_prog = make_bf16_multipass_proj(256, 4096, 14336)
    ring_pack = populate_all(ring_prog, m)
    bo_r = [c for c in ring_pack.raw["proj"] if c.name.startswith("band_outer_")]
    so_r = [c for c in ring_pack.raw["proj"] if c.name.startswith("slab_outer_")]
    assert bo_r and so_r
    assert min(c.cp_us() for c in so_r) < min(c.cp_us() for c in bo_r)
    sol_r = fos.solve(ring_prog, SearchSpec(machine=m))
    iv_r = prove_interval_bounds(ring_prog, sol_r, m)
    assert sol_r.verdict.verified and iv_r.verified
    assert sol_r.chosen["proj"].startswith("slab_outer_")


def test_solver_selects_shared_kv_prefill_and_narrow_n2_decode() -> None:
    """CP-SAT chooses shared_kv_2phase_trf for prefill and narrow_decode_n2 for narrow decode."""
    m = Machine(chips=1)

    # RED: pricing chunked prefill only with per-row multi-window misses shared-KV 2-phase TRF.
    red = ratchet.Pair(
        "naive_per_row_chunked_prefill_flip",
        ratchet.Arm("shared_kv_2phase_trf", 70.0, 129.0),
        ratchet.Arm("per_row_multi_window", 129.0, 70.0),
        noise=2.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: shared-prefix chunked prefill C=256, ctx=4096 selects attend_shared_kv_2phase_trf.
    prefill = make_attend_prog(
        "prefill_c256_ctx4096",
        256,
        4096,
        4096,
        1024,
        4096 * 1024 * 2,
        causal=True,
        shared_prefix=True,
    )
    p_pack = populate_all(prefill, m)
    sh_c = [c for c in p_pack.raw["attn"] if c.name.startswith("attend_shared_kv_2phase_trf_")]
    mw_c = [c for c in p_pack.raw["attn"] if c.name.startswith("attend_bf16_pv_mw_")]
    assert sh_c and mw_c
    assert min(c.cp_us() for c in sh_c) < min(c.cp_us() for c in mw_c)
    sol_p = fos.solve(prefill, SearchSpec(machine=m))
    iv_p = prove_interval_bounds(prefill, sol_p, m)
    assert sol_p.verdict.verified and iv_p.verified
    assert sol_p.chosen["attn"].startswith("attend_shared_kv_2phase_trf_")
    assert iv_p.l_phys_us <= sol_p.lower_bound_us + 1e-3

    # GREEN: narrow decode B=1, ctx=32768 selects attend_narrow_decode_n2.
    decode = make_attend_prog(
        "decode_b1_ctx32768", 1, 32768, 4096, 1024, 32768 * 1024 * 2, causal=False
    )
    d_pack = populate_all(decode, m)
    n2_c = [c for c in d_pack.raw["attn"] if c.name.startswith("attend_narrow_decode_n2_")]
    t32_c = [c for c in d_pack.raw["attn"] if "_t32_" in c.name]
    assert n2_c and t32_c
    assert min(c.cp_us() for c in n2_c) < min(c.cp_us() for c in t32_c)
    sol_d = fos.solve(decode, SearchSpec(machine=m))
    iv_d = prove_interval_bounds(decode, sol_d, m)
    assert sol_d.verdict.verified and iv_d.verified
    assert sol_d.chosen["attn"].startswith("attend_narrow_decode_n2_")
    assert iv_d.l_phys_us <= sol_d.lower_bound_us + 1e-3


def test_solver_prefers_256b_burst_staging_over_unaligned_rmw_and_avoids_high_fanout_l17() -> None:
    """CP-SAT selects 256-B BurstDm staging over L18 RMW and avoids L17 high-fanout broadcast."""
    m = Machine(chips=1)

    # RED: ignoring L18 sub-256B RMW thrashing flips unaligned vs 256-B burst staging.
    red_l18 = ratchet.Pair(
        "naive_ignores_l18_rmw_flip",
        ratchet.Arm("burst_256b_stage", 29.9, 72.9),
        ratchet.Arm("unaligned_320b_rmw", 72.9, 29.9),
        noise=1.0,
    )
    assert red_l18.status() == ratchet.RankStatus.FLIPPED

    # GREEN (L18): unaligned 320-B DM->HBM store picks burst_256b; 256-B aligned stays direct.
    sb = 2_621_440
    ts_st = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Bytes": sb}), sb),
        1: TensorSpec(1, "y", Space.HBM, "bf16", FrozenMapping({"Bytes": sb}), sb),
    }
    p_rmw = Program(
        "rmw_320b",
        (0,),
        (1,),
        (
            Op(
                "st",
                "dmascatter",
                OpRole.GATHER,
                (0,),
                (1,),
                attrs=FrozenMapping({"run_bytes": 320}),
            ),
        ),
        FrozenMapping(ts_st),
    )
    pk_rmw = populate_all(p_rmw, m)
    c_rmw = next(c for c in pk_rmw.raw["st"] if c.name == "scatter_unaligned_rmw_dm")
    c_bst = next(c for c in pk_rmw.raw["st"] if c.name == "scatter_burst_256b_dm")
    assert c_rmw.engine_us(Engine.DMA) == pytest.approx(72.85, abs=0.3)
    assert c_bst.cp_us() < c_rmw.cp_us()
    sol_rmw = fos.solve(p_rmw, SearchSpec(machine=m))
    iv_rmw = prove_interval_bounds(p_rmw, sol_rmw, m)
    assert sol_rmw.verdict.verified and iv_rmw.verified
    assert sol_rmw.chosen["st"] == "scatter_burst_256b_dm"

    p_al = Program(
        "aligned_256b",
        (0,),
        (1,),
        (Op("st", "dma", OpRole.GATHER, (0,), (1,), attrs=FrozenMapping({"run_bytes": 256})),),
        FrozenMapping(ts_st),
    )
    sol_al = fos.solve(p_al, SearchSpec(machine=m))
    iv_al = prove_interval_bounds(p_al, sol_al, m)
    assert sol_al.verdict.verified and iv_al.verified
    assert sol_al.chosen["st"] == "dma_aligned_256b_dm"
    assert sol_al.upper_bound_us == pytest.approx(8.72, abs=0.2)

    # GREEN (L17): high-fanout HBM->DM chooses sharded VRU; low-fanout prices L17 DM-write BW.
    src_hi, dst_hi = 81_920, 10_485_760
    p_hi = Program(
        "l17_high_fanout",
        (0,),
        (1,),
        (
            Op(
                "bcast",
                "multicast",
                OpRole.MULTICAST,
                (0,),
                (1,),
                attrs=FrozenMapping(
                    {"dst_bytes_per_cluster": dst_hi, "fanout_slices": 256, "inner_row_bytes": 512}
                ),
            ),
        ),
        FrozenMapping(
            {
                0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Bytes": src_hi}), src_hi),
                1: TensorSpec(
                    1, "y", Space.DM, "bf16", FrozenMapping({"Bytes": dst_hi * 2}), dst_hi * 2
                ),
            }
        ),
    )
    pk_hi = populate_all(p_hi, m)
    c_tdma_hi = next(c for c in pk_hi.raw["bcast"] if c.name == "multicast_tdma")
    c_vru_hi = next(c for c in pk_hi.raw["bcast"] if c.name == "multicast_sharded_vru")
    assert c_tdma_hi.engine_us(Engine.DMA) == pytest.approx(53.99, abs=0.3)
    assert c_vru_hi.cp_us() < c_tdma_hi.cp_us()
    sol_hi = fos.solve(p_hi, SearchSpec(machine=m))
    iv_hi = prove_interval_bounds(p_hi, sol_hi, m)
    assert sol_hi.verdict.verified and iv_hi.verified
    assert sol_hi.chosen["bcast"] == "multicast_sharded_vru"

    # Low-fanout 512-B vs 128-B stride uses L17 destination DM-write bandwidth directly.
    src_lo, dst_lo = 4_194_304, 8_388_608
    lo_us: dict[int, float] = {}
    for irb in (512, 128):
        p_lo = Program(
            f"l17_low_{irb}",
            (0,),
            (1,),
            (
                Op(
                    "bcast",
                    "multicast",
                    OpRole.MULTICAST,
                    (0,),
                    (1,),
                    attrs=FrozenMapping(
                        {
                            "dst_bytes_per_cluster": dst_lo,
                            "fanout_slices": 4,
                            "inner_row_bytes": irb,
                        }
                    ),
                ),
            ),
            FrozenMapping(
                {
                    0: TensorSpec(
                        0, "x", Space.HBM, "bf16", FrozenMapping({"Bytes": src_lo}), src_lo
                    ),
                    1: TensorSpec(
                        1, "y", Space.DM, "bf16", FrozenMapping({"Bytes": dst_lo * 2}), dst_lo * 2
                    ),
                }
            ),
        )
        sol_lo = fos.solve(p_lo, SearchSpec(machine=m))
        iv_lo = prove_interval_bounds(p_lo, sol_lo, m)
        assert sol_lo.verdict.verified and iv_lo.verified
        assert sol_lo.chosen["bcast"] == "multicast_tdma"
        lo_us[irb] = sol_lo.upper_bound_us
    assert lo_us[512] == pytest.approx(13.80, abs=0.3)
    assert lo_us[128] == pytest.approx(26.71, abs=0.3)
    assert lo_us[512] < lo_us[128]


def test_active_search_candidates_interval_monotone_and_multi_op_chain() -> None:
    """Active candidates preserve lo <= nom <= hi interval monotonicity in multi-op chains."""
    m = Machine(chips=1)
    iv_pair = m.interval_pair()
    sh = ContractionShape(8, 5120, 5120, groups=1, fp8=True)
    kv_b = 1024 * 1024 * 2
    ts = {
        0: TensorSpec(0, "x", Space.DM, "fp8", FrozenMapping({"Rows": 8, "K": 5120}), 8 * 5120),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "fp8",
            FrozenMapping({"K": 5120, "N": 5120}),
            5120 * 5120,
            weight_bytes=5120 * 5120,
        ),
        2: TensorSpec(
            2,
            "q",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 8, "Q": 5120}),
            8 * 5120 * 2,
            contraction=sh,
        ),
        3: TensorSpec(3, "kv", Space.HBM, "bf16", FrozenMapping({"Ctx": 1024, "KV": 1024}), kv_b),
        4: TensorSpec(
            4, "o", Space.DM, "bf16", FrozenMapping({"Rows": 8, "O": 5120}), 8 * 5120 * 2
        ),
        5: TensorSpec(
            5, "out", Space.HBM, "bf16", FrozenMapping({"Rows": 8, "O": 5120}), 8 * 5120 * 2
        ),
    }
    ops = (
        Op("q_proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),
        Op(
            "dec_attn",
            "attend",
            OpRole.ATTEND,
            (2, 3),
            (4,),
            attrs=FrozenMapping(
                {"ctx": 1024, "causal": False, "random_512b": False, "allow_fp8_pv": False}
            ),
        ),
        Op(
            "out_store",
            "dmascatter",
            OpRole.GATHER,
            (4,),
            (5,),
            attrs=FrozenMapping({"run_bytes": 320}),
        ),
    )
    prog = Program("active_chain_b8", (0, 1, 3), (5,), ops, FrozenMapping(ts))
    sol_lo = fos.solve(prog, SearchSpec(machine=iv_pair.lo))
    sol_nom = fos.solve(prog, SearchSpec(machine=m))
    sol_hi = fos.solve(prog, SearchSpec(machine=iv_pair.hi))
    ib = prove_interval_bounds(prog, sol_nom, m)
    assert sol_nom.verdict.verified and ib.verified
    assert sol_nom.chosen["q_proj"].startswith("dp_pair_")
    assert sol_nom.chosen["dec_attn"].startswith("attend_narrow_decode_n2_")
    assert sol_nom.chosen["out_store"] == "scatter_burst_256b_dm"
    assert sol_lo.lower_bound_us <= sol_nom.lower_bound_us + 1e-3
    assert sol_nom.upper_bound_us <= sol_hi.upper_bound_us + 1e-3
    assert ib.l_phys_us <= sol_nom.lower_bound_us + 1e-3
    assert sol_nom.upper_bound_us <= ib.u_phys_us + 1e-3
