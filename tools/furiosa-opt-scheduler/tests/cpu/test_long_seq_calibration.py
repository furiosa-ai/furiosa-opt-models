"""Tests for long-sequence flash attention, DM-resident weight slabs, and wide K-slice factors."""

from __future__ import annotations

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
from furiosa_opt_scheduler.machine import kernel_laws as kl
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.space.factorize import (
    SliceFactor,
    enumerate_slice_factors,
    kn_tiles,
)
from furiosa_opt_scheduler.search.space.ops import populate_all


def make_bf16_tensor(
    vid: int,
    name: str,
    space: Space,
    axes: dict[str, int],
    nbytes: int,
    *,
    wb: int = 0,
    sh: ContractionShape | None = None,
) -> TensorSpec:
    return TensorSpec(
        vid, name, space, "bf16", FrozenMapping(axes), nbytes, weight_bytes=wb, contraction=sh
    )


def test_activation_stationary_dm_weight_slab_reuses_pass_without_trf_overflow() -> None:
    """Dense contractions with DM-fitting weight slabs avoid w_trf_ovf and m_waves HBM rereads."""
    m = Machine()
    r, k, n = 9472, 5376, 5376
    sh = ContractionShape(r, k, n)
    wb = k * n * 2
    ts = {
        0: make_bf16_tensor(0, "a", Space.HBM, {"Rows": r, "K": k}, r * k * 2),
        1: make_bf16_tensor(1, "w", Space.HBM, {"K": k, "N": n}, wb, wb=wb),
        2: make_bf16_tensor(2, "y", Space.HBM, {"Rows": r, "N": n}, r * n * 2, sh=sh),
    }
    prog = Program(
        "dm_slab_proj",
        (0, 1),
        (2,),
        (Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    pack = populate_all(prog, m)
    act_cands = [c for c in pack.raw["proj"] if c.name.startswith("act_") and "_hbm_hbm_" in c.name]
    assert act_cands
    best_act = min(act_cands, key=lambda c: c.cp_us())
    # HBM weight gather should be 1x weight slab, not m_waves * wb.
    w_hbm = sum(s.hbm_bytes for s in best_act.steps if s.name.startswith("w_dma"))
    assert w_hbm <= wb * 2
    assert best_act.cp_us() < 3_500.0

    sol = solve(prog, SearchSpec(machine=m))
    iv = prove_interval_bounds(prog, sol, m)
    assert sol.verdict.verified and iv.verified
    assert sol.upper_bound_us < 3_500.0


def test_wide_k_slice_factors_and_multi_pass_act_tiling() -> None:
    """Slice factorization exposes pk=64,128 on wide K and multi-N passes for large act weights."""
    m = Machine()
    sfs_5376 = enumerate_slice_factors(9472, 5376, 5376, 256, 2, m, 2.0, 2.0)
    assert any(sf.pm == 1 and sf.pk == 64 for sf in sfs_5376)

    sfs_7168 = enumerate_slice_factors(9472, 7168, 5376, 256, 2, m, 2.0, 2.0)
    assert any(sf.pm == 1 and sf.pk == 64 for sf in sfs_7168)
    assert any(sf.pm == 1 and sf.pk == 128 for sf in sfs_7168)

    sfs_14336 = enumerate_slice_factors(9472, 14336, 5376, 256, 2, m, 2.0, 2.0)
    assert any(sf.pm == 1 and sf.pk == 128 for sf in sfs_14336)

    kns = kn_tiles(16, 5376, 14336, SliceFactor(1, 4, 64), 2.0, 2.0, "act", 602.0, 1, m)
    assert {spec.n_tiles for spec in kns} >= {1, 2, 4, 8}


def test_long_sequence_bidirectional_flash_attention_tile_regime_and_monotonicity() -> None:
    """Long-sequence attention uses large flash tiles while preserving decode and monotonicity."""
    m = Machine()
    iv = m.interval_pair()
    rows, qd, ctx, kv_dim = 37_888, 1792, 37_888, 3584
    w_long = 10
    lo_v = kl.attend_softmax_bcast_us(iv.lo, rows, qd, ctx, kv_dim, w_long, causal=False)
    nom_v = kl.attend_softmax_bcast_us(m, rows, qd, ctx, kv_dim, w_long, causal=False)
    hi_v = kl.attend_softmax_bcast_us(iv.hi, rows, qd, ctx, kv_dim, w_long, causal=False)
    assert lo_v <= nom_v + 1e-9 and nom_v <= hi_v + 1e-9
    assert 40_000.0 <= nom_v <= 60_000.0

    # Decode regime (rows <= 64) retains 64-key tile pricing.
    dec_v = kl.attend_softmax_bcast_us(m, 32, 1792, 1024, 3584, 1, causal=True)
    assert dec_v > 0.0

    ts = {
        0: make_bf16_tensor(0, "q", Space.HBM, {"Rows": rows, "Q": qd}, rows * qd * 2),
        1: make_bf16_tensor(
            1, "kv", Space.HBM, {"Rows": rows, "Ctx": ctx, "KV": kv_dim}, rows * kv_dim * 2
        ),
        2: make_bf16_tensor(2, "o", Space.HBM, {"Rows": rows, "O": qd}, rows * qd * 2),
    }
    op = Op(
        "flash",
        "attend",
        OpRole.ATTEND,
        (0, 1),
        (2,),
        attrs=FrozenMapping({"ctx": ctx, "causal": False, "allow_fp8_pv": False}),
    )
    prog = Program("long_flash", (0, 1), (2,), (op,), FrozenMapping(ts))
    pack = populate_all(prog, m)
    assert any("_t4096_" in c.name for c in pack.raw["flash"])
    sol = solve(prog, SearchSpec(machine=m))
    ib = prove_interval_bounds(prog, sol, m)
    assert sol.verdict.verified and ib.verified
    assert 45_000.0 <= sol.upper_bound_us <= 60_000.0


def test_undecomposed_long_sequence_joint_block_calibrates_near_silicon() -> None:
    """Undecomposed 4-chip long-sequence joint block solves TCB+IV near 86.16 ms/block."""
    m4 = Machine(chips=4)
    r_tot, r_part, w_dim, a_dim, a_loc, f_dim, t_dim, mod_dim = (
        37_888,
        9472,
        5376,
        7168,
        1792,
        14_336,
        2688,
        24_192,
    )
    sh_mod = ContractionShape(2, t_dim, mod_dim)
    sh_qkv = ContractionShape(r_tot, w_dim, 3 * a_loc)
    sh_o = ContractionShape(r_part, a_dim, w_dim)
    sh_fc1 = ContractionShape(r_part, w_dim, 2 * f_dim)
    sh_fc2 = ContractionShape(r_part, f_dim, w_dim)
    ts = {
        0: make_bf16_tensor(0, "t", Space.HBM, {"Rows": 2, "K": t_dim}, 2 * t_dim * 2),
        1: make_bf16_tensor(
            1,
            "wm",
            Space.HBM,
            {"K": t_dim, "N": mod_dim},
            t_dim * mod_dim * 2,
            wb=t_dim * mod_dim * 2,
        ),
        2: make_bf16_tensor(
            2, "mo", Space.HBM, {"Rows": 2, "N": mod_dim}, 2 * mod_dim * 2, sh=sh_mod
        ),
        3: make_bf16_tensor(3, "x", Space.HBM, {"Rows": r_part, "W": w_dim}, r_part * w_dim * 2),
        4: make_bf16_tensor(4, "xn", Space.HBM, {"Rows": r_part, "W": w_dim}, r_part * w_dim * 2),
        5: make_bf16_tensor(
            5, "gx", Space.HBM, {"Rows": r_part, "W": w_dim}, 3 * r_part * w_dim * 2 // 4
        ),
        6: make_bf16_tensor(
            6,
            "wq",
            Space.HBM,
            {"K": w_dim, "N": 3 * a_loc},
            w_dim * 3 * a_loc * 2,
            wb=w_dim * 3 * a_loc * 2,
        ),
        7: make_bf16_tensor(
            7, "qkv", Space.HBM, {"Rows": r_tot, "N": 3 * a_loc}, r_tot * 3 * a_loc * 2, sh=sh_qkv
        ),
        8: make_bf16_tensor(8, "qn", Space.HBM, {"Rows": r_tot, "Q": a_loc}, r_tot * a_loc * 2),
        9: make_bf16_tensor(9, "kn", Space.HBM, {"Rows": r_tot, "K": a_loc}, r_tot * a_loc * 2),
        10: make_bf16_tensor(10, "qr", Space.HBM, {"Rows": r_tot, "Q": a_loc}, r_tot * a_loc * 2),
        11: make_bf16_tensor(
            11,
            "kv",
            Space.HBM,
            {"Rows": r_tot, "Ctx": r_tot, "KV": 2 * a_loc},
            r_tot * 2 * a_loc * 2,
        ),
        12: make_bf16_tensor(12, "ao", Space.HBM, {"Rows": r_tot, "O": a_loc}, r_tot * a_loc * 2),
        13: make_bf16_tensor(13, "eo", Space.HBM, {"Rows": r_part, "A": a_loc}, r_part * a_loc * 2),
        14: make_bf16_tensor(
            14, "wo", Space.HBM, {"K": a_dim, "N": w_dim}, a_dim * w_dim * 2, wb=a_dim * w_dim * 2
        ),
        15: make_bf16_tensor(
            15, "oo", Space.HBM, {"Rows": r_part, "N": w_dim}, r_part * w_dim * 2, sh=sh_o
        ),
        16: make_bf16_tensor(16, "h1", Space.HBM, {"Rows": r_part, "W": w_dim}, r_part * w_dim * 2),
        17: make_bf16_tensor(
            17, "h1n", Space.HBM, {"Rows": r_part, "W": w_dim}, r_part * w_dim * 2
        ),
        18: make_bf16_tensor(
            18,
            "wf1",
            Space.HBM,
            {"K": w_dim, "N": 2 * f_dim},
            w_dim * 2 * f_dim * 2,
            wb=w_dim * 2 * f_dim * 2,
        ),
        19: make_bf16_tensor(
            19, "f1", Space.HBM, {"Rows": r_part, "N": 2 * f_dim}, r_part * 2 * f_dim * 2, sh=sh_fc1
        ),
        20: make_bf16_tensor(20, "sw", Space.HBM, {"Rows": r_part, "K": f_dim}, r_part * f_dim * 2),
        21: make_bf16_tensor(
            21, "wf2", Space.HBM, {"K": f_dim, "N": w_dim}, f_dim * w_dim * 2, wb=f_dim * w_dim * 2
        ),
        22: make_bf16_tensor(
            22, "f2", Space.HBM, {"Rows": r_part, "N": w_dim}, r_part * w_dim * 2, sh=sh_fc2
        ),
        23: make_bf16_tensor(23, "h2", Space.HBM, {"Rows": r_part, "W": w_dim}, r_part * w_dim * 2),
    }
    ops = (
        Op("modulation", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh_mod),
        Op("norm1", "norm", OpRole.NORM, (3, 2), (4,)),
        Op("gather_x", "allgather", OpRole.PCIE, (4,), (5,)),
        Op("qkv_proj", "mm", OpRole.PROJ, (4, 6), (7,), shape=sh_qkv),
        Op("q_norm", "norm", OpRole.NORM, (7, 5), (8,)),
        Op("k_norm", "norm", OpRole.NORM, (7, 5), (9,)),
        Op("rotary", "ve", OpRole.VE, (8, 9), (10,)),
        Op("pack_kv", "act", OpRole.ACT, (9, 7), (11,)),
        Op(
            "flash_attn",
            "attend",
            OpRole.ATTEND,
            (10, 11),
            (12,),
            attrs=FrozenMapping({"ctx": r_tot, "causal": False, "allow_fp8_pv": False}),
        ),
        Op("exchange_o", "alltoall", OpRole.PCIE, (12,), (13,)),
        Op("out_proj", "mm", OpRole.PROJ, (12, 14), (15,), shape=sh_o),
        Op("add1", "add", OpRole.ADD, (3, 15, 13), (16,)),
        Op("norm2", "norm", OpRole.NORM, (16, 2), (17,)),
        Op("fc1", "mm", OpRole.PROJ, (17, 18), (19,), shape=sh_fc1),
        Op("swiglu", "act", OpRole.ACT, (19,), (20,)),
        Op("fc2", "mm", OpRole.PROJ, (20, 21), (22,), shape=sh_fc2),
        Op("add2", "add", OpRole.ADD, (16, 22), (23,)),
    )
    prog = Program("long_seq_joint_blk", (0, 1, 3, 6, 14, 18, 21), (23,), ops, FrozenMapping(ts))
    sol = solve(prog, SearchSpec(machine=m4, chips=4))
    ib = prove_interval_bounds(prog, sol, m4)
    assert sol.verdict.verified and ib.verified
    assert 78.0 <= sol.lower_bound_us / 1e3 <= 95.0
    assert 80.0 <= sol.upper_bound_us / 1e3 <= 95.0
    assert ib.l_phys_us / 1e3 <= 86.16 <= ib.u_phys_us / 1e3
