"""Unit tests for Expansion 1 (factorized TU, slice_order, RowW) and MoE quartet skew."""

from __future__ import annotations

from furiosa_opt_scheduler.api import SearchSpec, solve
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.space.factorize import (
    SliceFactor,
    act_broadcast_us,
    enumerate_slice_factors,
    k_reduction_us,
    kn_tiles,
    moe_row_block_law,
)
from furiosa_opt_scheduler.search.space.ops import populate_candidates


def test_factorized_pm_pk_pn_slice_order_dm_hbm_and_precision() -> None:
    """Factorized TU emits intermediate pm in {2,4,8}, k_inner/n_inner, (DM,HBM), and mixed fp8."""
    m = Machine()
    sfs = enumerate_slice_factors(256, 4096, 4096, 256, 2, m, 2.0, 2.0)
    assert {1, 2, 4, 8, 16} <= {pm for pm, _, _ in sfs}

    ab_ki = act_broadcast_us(m, 2.0, 64, 4096, (1, 8, 8), ("N", 2), 4, slice_order="k_inner")
    ab_ni = act_broadcast_us(m, 2.0, 64, 4096, (1, 8, 8), ("N", 2), 4, slice_order="n_inner")
    kr_ki = k_reduction_us(m, 8, "N", 2, 16, 4, pn=8, slice_order="k_inner")
    kr_ni = k_reduction_us(m, 8, "N", 2, 16, 4, pn=8, slice_order="n_inner")
    assert ab_ni < ab_ki and kr_ki < kr_ni

    sh = ContractionShape(m=512, k=4096, n=4096, groups=1)
    ts = {
        0: TensorSpec(
            0, "a", Space.DM, "bf16", FrozenMapping({"Rows": 512, "K": 4096}), 512 * 4096 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 4096, "N": 4096}),
            4096 * 4096 * 2,
            weight_bytes=4096 * 4096 * 2,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": 512, "N": 4096}),
            512 * 4096 * 2,
            contraction=sh,
        ),
    }
    op_s = Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh)
    c_s = populate_candidates(Program("p_s", (0, 1), (2,), (op_s,), FrozenMapping(ts)), m)["proj"]
    assert any(c.in_cuts[0].space == Space.DM and c.out_cuts[0].space == Space.HBM for c in c_s)
    assert any("_ni_" in c.name for c in c_s)
    assert any(c.tile_rows in (256, 512) for c in c_s)
    assert not any("_fp8_" in c.name for c in c_s)

    op_m = Op(
        "proj",
        "mm",
        OpRole.PROJ,
        (0, 1),
        (2,),
        shape=sh,
        attrs=FrozenMapping({"allow_mixed_precision": True}),
    )
    c_m = populate_candidates(Program("p_m", (0, 1), (2,), (op_m,), FrozenMapping(ts)), m)["proj"]
    assert any("_fp8_" in c.name for c in c_m) and any("_bf16_" in c.name for c in c_m)


def test_moe_roww_256_vs_512_quartet_skew_tradeoff() -> None:
    """MoE RowW=256 beats 512 at m=64 (quartet=256); RowW=512 beats 256 at m=128/256."""
    _, w256_s, pad256_s, rm256_s = moe_row_block_law(64, 64, 256, "wei", lockstep=4)
    _, w512_s, pad512_s, rm512_s = moe_row_block_law(64, 64, 512, "wei", lockstep=4)
    assert (
        w256_s == 1 and w512_s == 1 and pad256_s == 1.0 and pad512_s == 2.0 and rm256_s == rm512_s
    )

    _, w256_l, pad256_l, rm256_l = moe_row_block_law(128, 64, 256, "wei", lockstep=4)
    _, w512_l, pad512_l, rm512_l = moe_row_block_law(128, 64, 512, "wei", lockstep=4)
    assert w256_l == 2 and w512_l == 1 and pad256_l == 1.0 and pad512_l == 1.0 and rm512_l < rm256_l

    m = Machine()
    sh = ContractionShape(m=256, k=4096, n=2048, groups=64, fp4=True)
    ts = {
        0: TensorSpec(
            0, "a", Space.HBM, "bf16", FrozenMapping({"Rows": 16384, "K": 4096}), 16384 * 4096 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "fp4",
            FrozenMapping({"G": 64, "K": 4096, "N": 2048}),
            64 * 4096 * 1024,
            weight_bytes=64 * 4096 * 1024,
            fp4=True,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": 16384, "N": 2048}),
            16384 * 2048 * 2,
            contraction=sh,
            restore_elems=64 * 4096 * 2048,
        ),
    }
    prog = Program(
        "moe_rw",
        (0, 1),
        (2,),
        (Op("moe_gu", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    cands = populate_candidates(prog, m)["moe_gu"]
    c256 = [c for c in cands if "_t256_e4" in c.name]
    c512 = [c for c in cands if "_t512_e4" in c.name]
    assert c512
    if c256:
        assert min(c.cp_us() for c in c512) < min(c.cp_us() for c in c256)
    assert solve(prog, SearchSpec(machine=m)).verdict.verified


def test_moe_routing_skew_increases_lockstep_pad_restore_and_cost() -> None:
    """Empirical routing_skew > 1.0 strictly prices lockstep E4/E8 heavy-tail pad and restores."""
    rb_uni = moe_row_block_law(128, 64, 256, "wei", lockstep=4, routing_skew=1.0)
    rb_skw = moe_row_block_law(128, 64, 256, "wei", lockstep=4, routing_skew=1.24)
    assert rb_skw.pad_skew > rb_uni.pad_skew * 1.2
    assert rb_skw.restore_mult > rb_uni.restore_mult
    assert rb_skw.m_waves >= rb_uni.m_waves

    m = Machine()
    sh = ContractionShape(m=128, k=4096, n=2048, groups=64, fp4=True)
    ts = {
        0: TensorSpec(
            0, "a", Space.HBM, "bf16", FrozenMapping({"Rows": 8192, "K": 4096}), 8192 * 4096 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "fp4",
            FrozenMapping({"G": 64, "K": 4096, "N": 2048}),
            64 * 4096 * 1024,
            weight_bytes=64 * 4096 * 1024,
            fp4=True,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": 8192, "N": 2048}),
            8192 * 2048 * 2,
            contraction=sh,
            restore_elems=64 * 4096 * 2048,
        ),
    }
    p_uni = Program(
        "moe_uni",
        (0, 1),
        (2,),
        (Op("moe_gu", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    p_skw = Program(
        "moe_skw",
        (0, 1),
        (2,),
        (
            Op(
                "moe_gu",
                "mm",
                OpRole.PROJ,
                (0, 1),
                (2,),
                shape=sh,
                attrs=FrozenMapping({"routing_skew": 1.24}),
            ),
        ),
        FrozenMapping(ts),
    )
    s_uni = solve(p_uni, SearchSpec(machine=m))
    s_skw = solve(p_skw, SearchSpec(machine=m))
    assert s_uni.verdict.verified and s_skw.verdict.verified
    assert s_skw.upper_bound_us > s_uni.upper_bound_us * 1.10


def test_full_slice_factors_and_deep_n_tiling_cover_wide_projections() -> None:
    """Slice enumeration keeps balanced (pk, pn) pairs and kn_tiles exposes nt=4..16 on large W."""
    m = Machine()
    sfs = enumerate_slice_factors(64, 1024, 12288, 256, 2, m, 2.0, 2.0)
    assert SliceFactor(1, 8, 32) in sfs
    assert SliceFactor(1, 4, 64) in sfs

    kns = kn_tiles(16, 2048, 32768, SliceFactor(1, 4, 64), 2.0, 2.0, "wei", 512.0, 1, m)
    assert {spec.n_tiles for spec in kns} >= {2, 4, 8, 16}

    for k, n, target_us in (
        (2048, 12288, 141.1),
        (4096, 32768, 410.0),
        (5120, 51200, 782.0),
    ):
        sh = ContractionShape(m=64, k=k, n=n)
        ts = {
            0: TensorSpec(
                0, "a", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "K": k}), 64 * k * 2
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
                Space.HBM,
                "bf16",
                FrozenMapping({"Rows": 64, "N": n}),
                64 * n * 2,
                contraction=sh,
            ),
        }
        prog = Program(
            f"wide_{k}x{n}",
            (0, 1),
            (2,),
            (Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),),
            FrozenMapping(ts),
        )
        sol = solve(prog, SearchSpec(machine=m))
        assert sol.verdict.verified
        assert sol.upper_bound_us <= target_us, (
            f"({k}, {n}): {sol.upper_bound_us:.2f} us > {target_us:.2f} us ({sol.chosen['proj']})"
        )
