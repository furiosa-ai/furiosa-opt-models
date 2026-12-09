"""Unit tests for RNGD machine spec, calibrated hardware laws, S3, B3, B4, B6, B8."""

from __future__ import annotations

import pytest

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
from furiosa_opt_scheduler.ir.rlir import RlirCommand, price_rlir_command_us
from furiosa_opt_scheduler.machine import Machine, laws
from furiosa_opt_scheduler.search.space.factorize import prefer_tdma_broadcast
from furiosa_opt_scheduler.search.space.ops import populate_candidates


def test_machine_json_rejects_bool_nonfinite_and_overflow() -> None:
    m = Machine.from_json({"chips": 4, "pcie_upstream_gbps": 45.9})
    assert m.chips == 4
    assert abs(m.pcie_upstream_us_per_mib - 1_048_576.0 / 45_900.0) < 1e-6

    with pytest.raises(ValueError, match="not bool"):
        Machine.from_json({"chips": True})
    with pytest.raises(ValueError, match="finite"):
        Machine.from_json({"gather_tbps": float("nan")})
    with pytest.raises(ValueError, match="overflow"):
        Machine.from_json({"gather_tbps": 10**400})


def test_fp4_restore_and_fp32_mac_laws() -> None:
    m = Machine()
    # 512 slices * 8 vals/cycle * 1000 MHz -> ~3.07 us + 0.23 us for 12.58M elems (M1).
    t_fp4 = laws.fp4_restore(m, 12_582_912)
    assert 3.0 < t_fp4 < 3.5

    t_bf16 = laws.mac(m, 1_000_000_000)
    t_fp8 = laws.mac(m, 1_000_000_000, fp8=True)
    t_fp32 = laws.mac(m, 1_000_000_000, fp32=True)
    assert t_fp8 < t_bf16 < t_fp32
    assert abs((t_fp32 - m.tu_start_us) / (t_bf16 - m.tu_start_us) - 2.0) < 1e-6


def test_narrow_slice_hbm_store_penalty_b6() -> None:
    m = Machine()
    # 89.6 KB stored from 8 active slices vs 512 slices must apply narrow-slice & cliff penalty.
    wide = laws.store(m, 89_600, 256, active_slices=512)
    narrow = laws.store(m, 89_600, 256, active_slices=8)
    assert wide < 1.0
    assert narrow > 30.0


def test_gdn_decode_step_hbm_state_floor_b3() -> None:
    m = Machine()
    # [128, 12, 128, 128] FP32 = 100.66 MB read + 100.66 MB write -> >= 160 us DMA floor.
    state_b = 128 * 12 * 128 * 128 * 4
    dma_us, main_us = laws.gdn_decode_step(m, state_b, rows=128, heads=12, head_dim=128, waves=4)
    assert dma_us > 200.0
    assert main_us > 10.0


def test_tdma_uses_per_slice_bytes_b4() -> None:
    m = Machine()
    whole_chip_b = 134_742_016
    per_slice_b = whole_chip_b // m.slices_per_chip
    assert laws.tdma(m, per_slice_b, run_bytes=64) < 2000.0


def test_dual_switch_4chip_2xtp2_beats_ep4_by_12ms_per_40l_s3() -> None:
    m = Machine(chips=4)
    payload_b = 1024 * 4096
    ep4_40l_ms = 2 * laws.collective_topology_us(m, payload_b, "EP4", top_k=8) * 40.0 / 1000.0
    tp2_40l_ms = 2 * laws.collective_topology_us(m, payload_b, "2xTP2", top_k=8) * 40.0 / 1000.0
    assert ep4_40l_ms - tp2_40l_ms >= 12.0


def test_pcie_p2p_hbm_vs_dm_and_rlir_command_laws_b8_m5() -> None:
    m = Machine(chips=4)
    assert laws.pcie_p2p(m, 2_097_152, to_hbm=True) < laws.pcie_p2p(m, 2_097_152, to_hbm=False)

    cmd_sync = RlirCommand(
        0, "root/0", "CoreSync", "sync", "", 0, 200, (), (), (), (), (), (), "CoreSync(Spm)"
    )
    cmd_pdma = RlirCommand(
        1,
        "root/1",
        "PcieDmaDramToDram",
        "pdma",
        "",
        0,
        34_830,
        (),
        (),
        (),
        (),
        (),
        (),
        "PdmaDesc { len: 2097152, src_chip: 0, dst_chip: 2 }",
    )
    cmd_tu = RlirCommand(
        2, "root/2", "RenegadeCommand", "main", "", 0, 190, (), (), (), (), (), (), "TuExec"
    )
    assert price_rlir_command_us(m, cmd_sync) == pytest.approx(m.core_sync_us)
    assert price_rlir_command_us(m, cmd_pdma) > 80.0
    assert price_rlir_command_us(m, cmd_tu) == pytest.approx(m.tu_start_us)


def test_silicon_calibrated_512b_gather_bank_conflict_and_sub_strided_laws() -> None:
    m = Machine()
    t_stream = laws.gather(m, 20_971_520)
    t_rand = laws.gather(m, 20_971_520, random_512b=True)
    assert 28.0 <= t_rand <= 32.0
    assert t_rand > t_stream * 1.3

    t_base = laws.transpose(m, 5120, 1, 1)
    t_ppc1 = laws.transpose(m, 5120, 1, 1, inner_stride_bytes=512, fetch_bytes=8, ppc=1)
    t_ppc2 = laws.transpose(m, 5120, 1, 1, inner_stride_bytes=512, fetch_bytes=8, ppc=2)
    assert t_ppc1 > t_ppc2 > t_base

    assert laws.sto_trf(m, 1.0, sub_strided=True) == pytest.approx(4.0 * laws.sto_trf(m, 1.0))
    assert laws.broadcast(m, 100, 1, 1, mode="tiles", sub=True) > 3.5 * laws.broadcast(
        m, 100, 1, 1, mode="tiles"
    )

    m4 = Machine(chips=4)
    t_512k = laws.collective_topology_us(m4, 524_288, "TP4")
    t_1m = laws.collective_topology_us(m4, 1_048_576, "TP4")
    t_4m = laws.collective_topology_us(m4, 4_194_304, "TP4")
    assert t_512k == pytest.approx(5.0 + 3 * 524_288 / 22_300.0)
    assert t_1m == pytest.approx(5.0 + 3 * 1_048_576 / 28_500.0)
    assert t_4m == pytest.approx(5.0 + 3 * 4_194_304 / 35_100.0)


def test_broadcast_slice0_ring_stride_subflit_and_tdma_preference() -> None:
    """Broadcast1 scales with slice0 and ceil(flit_bytes/fetch_bytes); TDMA wins if faster."""
    m = Machine()
    b_stride = laws.broadcast(m, 320, 8, 32)
    a_b = 320 * 4096 * 2
    tdma_16 = laws.burst(m, a_b, fanout=16)
    assert b_stride == pytest.approx(82.92, abs=0.05)
    assert tdma_16 < 35.4 < b_stride
    assert laws.broadcast(m, 128, 8, 32) == pytest.approx(33.768, abs=0.05)

    b_32 = laws.broadcast(m, 420, 8, 1, fetch_bytes=32)
    b_8 = laws.broadcast(m, 420, 8, 1, fetch_bytes=8)
    assert (b_8 - m.broadcast_start_us) == pytest.approx(4.0 * (b_32 - m.broadcast_start_us))
    t_32 = laws.broadcast(m, 100, 1, 1, mode="tiles", fetch_bytes=32)
    t_8 = laws.broadcast(m, 100, 1, 1, mode="tiles", fetch_bytes=8)
    assert (t_8 - m.broadcast1_start_us) == pytest.approx(4.0 * (t_32 - m.broadcast1_start_us))

    assert prefer_tdma_broadcast(m, b_stride, a_b, 16, slice0=32, fetch_bytes=32)
    assert prefer_tdma_broadcast(m, b_8, 65_536, 8, slice0=1, fetch_bytes=8)
    assert not prefer_tdma_broadcast(m, b_32, a_b, 16, slice0=1, fetch_bytes=32)

    sh = ContractionShape(320, 4096, 2560, groups=1)
    w_b, o_b = 4096 * 2560 * 2, 320 * 2560 * 2
    ts = {
        0: TensorSpec(0, "a", Space.HBM, "bf16", FrozenMapping({"Rows": 320, "K": 4096}), a_b),
        1: TensorSpec(
            1, "w", Space.HBM, "bf16", FrozenMapping({"K": 4096, "N": 2560}), w_b, weight_bytes=w_b
        ),
        2: TensorSpec(
            2, "y", Space.DM, "bf16", FrozenMapping({"Rows": 320, "N": 2560}), o_b, contraction=sh
        ),
    }
    prog = Program(
        "bcast_tdma",
        (0, 1),
        (2,),
        (Op("mm", "proj", OpRole.PROJ, (0, 1), (2,), shape=sh),),
        FrozenMapping(ts),
    )
    cands = populate_candidates(prog, m)["mm"]
    act_kb = [
        c for c in cands if c.name.startswith("act_") and "_kb_" in c.name and "_hbm_" in c.name
    ]
    assert act_kb
    assert any(
        any(s.name == "a_dma" and s.hbm_bytes > a_b for s in c.steps)
        and c.engine_us(Engine.DMA) > laws.gather(m, w_b) + laws.gather(m, a_b)
        for c in act_kb
    )


def test_sub_sfu_and_ve_quarter_rate_slowdown() -> None:
    """Sub SFU (Exp/DivF) and VE ops pay machine.sub_switch_slowdown (4x hardware rate)."""
    m = Machine()
    main_sfu = laws.sfu(m, 4096, sub=False)
    sub_sfu = laws.sfu(m, 4096, sub=True)
    assert (sub_sfu - m.tu_start_us) == pytest.approx(
        m.sub_switch_slowdown * (main_sfu - m.tu_start_us)
    )
    assert laws.ve(m, 4096, sub=True, sfu=True) == pytest.approx(sub_sfu)
    assert laws.ve(m, 4096, sub=True) > laws.ve(m, 4096, sub=False)


def test_intra_node_tdma_chip_shuffle_vs_pdma_crossover() -> None:
    """Aligned <= 1.25 MiB payloads prefer TDMA chip_shuffle; > 1.25 MiB or unaligned stay PDMA."""
    m = Machine(chips=2)
    small_fp8 = 655_360
    limit_bf16 = 1_310_720
    large_2m = 2_097_152

    assert laws.prefer_tdma_chip_shuffle(m, small_fp8)
    assert laws.prefer_tdma_chip_shuffle(m, limit_bf16)
    assert not laws.prefer_tdma_chip_shuffle(m, large_2m)
    assert not laws.prefer_tdma_chip_shuffle(m, limit_bf16, per_slice_bytes=160)

    eng_s, us_s = laws.intra_node_shuffle_us(m, small_fp8)
    eng_m, us_m = laws.intra_node_shuffle_us(m, limit_bf16)
    eng_l, us_l = laws.intra_node_shuffle_us(m, large_2m)
    assert (eng_s, eng_m, eng_l) == ("tdma", "tdma", "pdma")
    assert 27.0 <= laws.pdma_hbm_shuffle(m, small_fp8) - us_s <= 35.0
    assert 27.0 <= laws.pdma_hbm_shuffle(m, limit_bf16) - us_m <= 35.0
    assert us_m == pytest.approx(42.0)
    assert us_l == pytest.approx(laws.pdma_hbm_shuffle(m, large_2m))
    assert laws.tdma_chip_shuffle(m, small_fp8, per_slice_bytes=160) > us_s * 2.5
