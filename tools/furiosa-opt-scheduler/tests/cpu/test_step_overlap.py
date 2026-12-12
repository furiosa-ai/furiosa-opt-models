"""Tests for decode lower-bound soundness, SP+TEP4, WY64, low-rank mix, and microbatch overlap."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler.api import (
    SearchSpec,
    microbatch_program,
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
from furiosa_opt_scheduler.machine import kernel_laws as kl, laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.space.ops import populate_all


def make_tensor(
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


def test_small_decode() -> None:
    """Small-batch recurrent ops emit decode steps for <=1 MiB state; >=512 rows emit WY64."""
    m = Machine()
    sb = 1 * 24 * 128 * 128 * 2
    ts1 = {
        0: make_tensor(0, "st", Space.HBM, "bf16", {"Rows": 1, "V": 24, "K": 128, "D": 128}, sb),
        1: make_tensor(1, "qkv", Space.DM, "bf16", {"Rows": 1, "QKV": 5120}, 10240),
        2: make_tensor(2, "out", Space.DM, "bf16", {"Rows": 1, "O": 3072}, 6144),
    }
    p1 = Program(
        "rec1", (0, 1), (2,), (Op("rec", "wy", OpRole.WY, (0, 1), (2,)),), FrozenMapping(ts1)
    )
    sol1 = solve(p1, SearchSpec(machine=m))
    iv1 = prove_interval_bounds(p1, sol1, m)
    assert sol1.verdict.verified and iv1.verified
    assert sol1.chosen["rec"].startswith("gdn_decode_")
    assert sol1.upper_bound_us < 15.0

    ts1k = {
        0: make_tensor(0, "qkv", Space.DM, "bf16", {"Rows": 1024, "QKV": 2560}, 1024 * 5120),
        1: make_tensor(1, "st", Space.DM, "f32", {"Slot": 1, "V": 12, "K": 128, "D": 128}, sb),
        2: make_tensor(2, "out", Space.DM, "bf16", {"Rows": 1024, "O": 1536}, 1024 * 3072),
    }
    p1k = Program(
        "rec1k", (0, 1), (2,), (Op("wy", "wy", OpRole.WY, (0, 1), (2,)),), FrozenMapping(ts1k)
    )
    pack1k = populate_all(p1k, m)
    names = {c.name for c in pack1k.raw["wy"]}
    assert {"wy_chunk_dm", "wy_chunk_dm_c64"} <= names
    sol1k = solve(p1k, SearchSpec(machine=m))
    assert sol1k.verdict.verified and sol1k.chosen["wy"] == "wy_chunk_dm_c64"


def test_panel_buffer() -> None:
    """Multi-panel B=1 contractions double-buffer weight panels without monolithic TRF overflow."""
    m = Machine()
    k, n = 5120, 8704
    wb = k * n
    sh = ContractionShape(1, k, n, fp8=True, sharded=True)
    ts = {
        0: make_tensor(0, "a", Space.DM, "fp8", {"Rows": 1, "K": k}, k),
        1: make_tensor(1, "w", Space.HBM, "fp8", {"K": k, "N": n}, wb, wb=wb),
        2: make_tensor(2, "y", Space.DM, "bf16", {"Rows": 1, "N": n}, n * 2, sh=sh),
    }
    prog = Program(
        "mlp1",
        (0, 1),
        (2,),
        (Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    sol = solve(prog, SearchSpec(machine=m))
    iv = prove_interval_bounds(prog, sol, m)
    assert sol.verdict.verified and iv.verified
    assert sol.upper_bound_us < 65.0
    assert iv.l_phys_us <= sol.upper_bound_us


def test_splitk_decode() -> None:
    """Long-context single-row decode uses slice-parallel split-K softmax and piped KV gather."""
    m = Machine()
    iv = m.interval_pair()
    lo_u = kl.attend_softmax_bcast_us(iv.lo, 1, 3072, 32768, 1024, 1, causal=False)
    nom_u = kl.attend_softmax_bcast_us(m, 1, 3072, 32768, 1024, 1, causal=False)
    hi_u = kl.attend_softmax_bcast_us(iv.hi, 1, 3072, 32768, 1024, 1, causal=False)
    assert lo_u <= nom_u + 1e-9 and nom_u <= hi_u + 1e-9
    assert nom_u < 120.0

    kv_b = 67_108_864
    ts = {
        0: make_tensor(0, "q", Space.DM, "bf16", {"Rows": 1, "QKV": 4096}, 8192),
        1: make_tensor(1, "kv", Space.HBM, "bf16", {"Ctx": 32768, "KV": 1024}, kv_b),
        2: make_tensor(2, "o", Space.DM, "bf16", {"Rows": 1, "O": 3072}, 6144),
    }
    attrs = FrozenMapping(
        {"ctx": 32768, "causal": False, "allow_fp8_pv": False, "random_512b": False}
    )
    prog = Program(
        "dec32k",
        (0, 1),
        (2,),
        (Op("att", "att", OpRole.ATTEND, (0, 1), (2,), attrs=attrs),),
        FrozenMapping(ts),
    )
    sol = solve(prog, SearchSpec(machine=m))
    ib = prove_interval_bounds(prog, sol, m)
    assert sol.verdict.verified and ib.verified
    assert sol.upper_bound_us < 200.0


def test_pair_collective() -> None:
    """Two-chip collectives use TDMA/PDMA shuffle; TEP4 and deduped EP4 honor reduce_scatter."""
    m2 = Machine(chips=2)
    pay = 262_144
    ts = {
        0: make_tensor(0, "x", Space.DM, "bf16", {"Rows": 64, "H": 2048}, pay),
        1: make_tensor(1, "y", Space.DM, "bf16", {"Rows": 64, "H": 2048}, pay, comm=2),
    }
    op = Op(
        "ar", "ar", OpRole.PCIE, (0,), (1,), True, attrs=FrozenMapping({"collective": "allreduce"})
    )
    prog = Program("ar2", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=2)
    sol = solve(prog, SearchSpec(machine=m2, chips=2))
    assert sol.verdict.verified
    assert sol.upper_bound_us < 35.0

    m4 = Machine(chips=4)
    ep_full = laws.collective_topology_us(m4, 1_048_576, "EP4", top_k=8, dedup_dispatch=False)
    ep_dedup = laws.collective_topology_us(m4, 1_048_576, "EP4", top_k=8, dedup_dispatch=True)
    tep4 = laws.collective_topology_us(m4, 1_048_576, "TEP4")
    assert tep4 < ep_dedup < ep_full


def test_lowrank_hypermix() -> None:
    """Low-rank W->Low->W expansion emits DM-resident hypermix_dm without narrow DMN inflation."""
    m = Machine()
    r, wide, low = 64, 10240, 320
    sh_dn = ContractionShape(r, wide, low, sharded=True)
    sh_up = ContractionShape(r, low, wide, sharded=True)
    wb = wide * low * 2
    ts = {
        0: make_tensor(0, "x", Space.DM, "bf16", {"Rows": r, "W": wide}, r * wide * 2),
        1: make_tensor(1, "wd", Space.HBM, "bf16", {"K": wide, "N": low}, wb, wb=wb),
        2: make_tensor(2, "wu", Space.HBM, "bf16", {"K": low, "N": wide}, wb, wb=wb),
        3: make_tensor(3, "h", Space.DM, "bf16", {"Rows": r, "Low": low}, r * low * 2, sh=sh_dn),
        4: make_tensor(4, "y", Space.DM, "bf16", {"Rows": r, "W": wide}, r * wide * 2, sh=sh_up),
    }
    ops = (
        Op("mix.down", "mm", OpRole.PROJ, (0, 1), (3,), shape=sh_dn),
        Op("mix.up", "mm", OpRole.PROJ, (3, 2), (4,), shape=sh_up),
    )
    prog = Program("hm", (0, 1, 2), (4,), ops, FrozenMapping(ts))
    pack = populate_all(prog, m)
    assert any(c.name == "hypermix_dm" for c in pack.raw["mix.up"])
    sol = solve(prog, SearchSpec(machine=m))
    iv = prove_interval_bounds(prog, sol, m)
    assert sol.verdict.verified and iv.verified


def build_fold_layer(rows: int) -> Program:
    wide, hid, low, groups = 4096, 1024, 128, 16
    sh_d = ContractionShape(rows, wide, low, sharded=True)
    sh_u = ContractionShape(rows, low, wide, sharded=True)
    sh_g = ContractionShape(max(1, rows // 8), hid, 512, groups, fp8=True, sharded=True)
    sh_n = ContractionShape(max(1, rows // 8), 256, hid, groups, fp8=True, sharded=True)
    wb_l, wb_g, wb_n = wide * low * 2, groups * hid * 512, groups * 256 * hid
    ts = {
        0: make_tensor(0, "init", Space.HBM, "bf16", {"Rows": rows, "W": wide}, rows * wide * 2),
        1: make_tensor(1, "cin", Space.HBM, "bf16", {"Rows": rows, "W": wide}, rows * wide * 2),
        2: make_tensor(2, "wd", Space.HBM, "bf16", {"K": wide, "N": low}, wb_l, wb=wb_l),
        3: make_tensor(3, "wu", Space.HBM, "bf16", {"K": low, "N": wide}, wb_l, wb=wb_l),
        4: make_tensor(4, "wg", Space.HBM, "fp8", {"G": groups, "K": hid, "N": 512}, wb_g, wb=wb_g),
        5: make_tensor(5, "wn", Space.HBM, "fp8", {"G": groups, "K": 256, "N": hid}, wb_n, wb=wb_n),
        6: make_tensor(6, "nrm", Space.DM, "bf16", {"Rows": rows, "W": wide}, rows * wide * 2),
        7: make_tensor(
            7, "dn", Space.DM, "bf16", {"Rows": rows, "Low": low}, rows * low * 2, sh=sh_d
        ),
        8: make_tensor(
            8, "up", Space.DM, "bf16", {"Rows": rows, "W": wide}, rows * wide * 2, sh=sh_u
        ),
        9: make_tensor(9, "mx", Space.DM, "bf16", {"Rows": rows, "H": hid}, rows * hid * 2),
        10: make_tensor(
            10, "gu", Space.DM, "bf16", {"Rows": rows, "I2": 512}, rows * 1024, sh=sh_g
        ),
        11: make_tensor(11, "act", Space.DM, "bf16", {"Rows": rows, "I": 256}, rows * 512),
        12: make_tensor(
            12, "md", Space.DM, "bf16", {"Rows": rows, "H": hid}, rows * hid * 2, sh=sh_n
        ),
        13: make_tensor(
            13, "ar", Space.DM, "bf16", {"Rows": rows, "H": hid}, rows * hid * 2, comm=4
        ),
        14: make_tensor(14, "co", Space.HBM, "bf16", {"Rows": rows, "W": wide}, rows * wide * 2),
        15: make_tensor(15, "out", Space.HBM, "bf16", {"Rows": rows, "W": wide}, rows * wide * 2),
    }
    body = (
        Op("norm", "norm", OpRole.NORM, (1,), (6,)),
        Op("down", "mm", OpRole.PROJ, (6, 2), (7,), shape=sh_d),
        Op("up", "mm", OpRole.PROJ, (7, 3), (8,), shape=sh_u),
        Op("mix", "ve", OpRole.VE, (1, 8), (9,)),
        Op("moe.gu", "mm", OpRole.PROJ, (9, 4), (10,), shape=sh_g),
        Op("moe.act", "act", OpRole.ACT, (10,), (11,)),
        Op("moe.dn", "mm", OpRole.PROJ, (11, 5), (12,), shape=sh_n),
        Op(
            "moe.ar",
            "pcie",
            OpRole.PCIE,
            (12,),
            (13,),
            True,
            attrs=FrozenMapping({"collective": "allreduce"}),
        ),
        Op("inject", "add", OpRole.ADD, (1, 13), (14,)),
    )
    fold = Fold("layers", "Layers", 4, (0,), (1,), (14,), (15,), body)
    return Program("step", (0, 2, 3, 4, 5), (15,), (fold,), FrozenMapping(ts), chips_hint=4)


def test_sp_microbatch() -> None:
    """SP4+TEP4 and 2-microbatch overlap (1x MoE weights) certify cleanly and reject bad specs."""
    prog = build_fold_layer(256)
    sp = sequence_parallel_program(prog, 4)
    sp_ops = sp.all_ops()
    assert any(o.attrs.get("collective") == "all_gather" for o in sp_ops)
    assert any(o.attrs.get("collective") == "reduce_scatter" for o in sp_ops)

    mb_share = microbatch_program(sp, 2, share_moe_weights=True)
    mb_full = microbatch_program(sp, 2, share_moe_weights=False)
    g_share = sum(o.shape.groups for o in mb_share.all_ops() if o.shape and o.shape.groups > 1)
    g_full = sum(o.shape.groups for o in mb_full.all_ops() if o.shape and o.shape.groups > 1)
    assert g_share * 2 == g_full

    spec_sp = SearchSpec(chips=4, sequence_parallel=True, time_limit_s=1.0)
    sol_sp = solve(prog, spec_sp)
    iv_sp = prove_interval_bounds(prog, sol_sp, spec_sp)
    assert sol_sp.verdict.verified and iv_sp.verified

    spec_mb = SearchSpec(
        chips=4,
        sequence_parallel=True,
        microbatch_factor=2,
        share_moe_weights=True,
        time_limit_s=1.5,
    )
    sol_mb = solve(prog, spec_mb)
    iv_mb = prove_interval_bounds(prog, sol_mb, spec_mb)
    assert sol_mb.verdict.verified and iv_mb.verified

    with pytest.raises(ValueError, match="microbatch_factor"):
        SearchSpec(microbatch_factor=3)
    with pytest.raises(ValueError, match="time_limit_s"):
        SearchSpec(time_limit_s=0.0)


def test_share_moe_weights_preserves_cross_microbatch_causality() -> None:
    """Full-m shared-weight MoE ops must depend causally on every microbatch's pre-MoE ops."""
    from furiosa_opt_scheduler.ir.dag import DagPoset
    from furiosa_opt_scheduler.search.proof.replay import replay_program_primal

    prog = build_fold_layer(256)
    mb = microbatch_program(prog, 2, share_moe_weights=True)
    fold = mb.nodes[0]
    assert isinstance(fold, Fold)
    ops = [n for n in fold.body if isinstance(n, Op)]
    idx_by_name = {o.name: i for i, o in enumerate(ops)}
    dag = DagPoset.from_ops(ops)

    pre_moe = [o for o in ops if o.name.startswith(("norm.", "down.", "up.", "mix."))]
    full_moe = [
        o for o in ops if o.role == OpRole.PROJ and o.shape is not None and o.shape.groups > 1
    ]
    assert len(pre_moe) == 8 and len(full_moe) == 4
    for moe_op in full_moe:
        assert moe_op.shape is not None and moe_op.shape.m == 32
        anc = dag.ancestors(idx_by_name[moe_op.name])
        for pre in pre_moe:
            assert idx_by_name[pre.name] < idx_by_name[moe_op.name]
            assert idx_by_name[pre.name] in anc

    m4 = Machine(chips=4)
    spec = SearchSpec(machine=m4, chips=4, microbatch_factor=2, share_moe_weights=True)
    sol = solve(prog, spec)
    iv = prove_interval_bounds(prog, sol, spec)
    assert sol.verdict.verified and iv.verified
    joins = [o for o in ops if o.op_type == "mb_join"]
    assert len(joins) == 1 and joins[0].name in sol.chosen
    pack = populate_all(mb, m4, chips=4)
    rep = replay_program_primal(
        mb,
        sol.chosen,
        pack.raw,
        m4,
        op_order=sol.certificate.op_order,
        edge_bridges=sol.certificate.edge_bridges,
    )
    assert rep.timeline is not None and not rep.errors
    assert rep.timeline.makespan_us == pytest.approx(sol.upper_bound_us, rel=1e-4)

    mb_unshared = microbatch_program(prog, 2, share_moe_weights=False)
    unshared_moe = [
        o
        for o in mb_unshared.all_ops()
        if o.role == OpRole.PROJ and o.shape is not None and o.shape.groups > 1
    ]
    assert all(o.shape is not None and o.shape.m == 16 for o in unshared_moe)
    assert not any(o.op_type == "mb_join" for o in mb_unshared.all_ops())
