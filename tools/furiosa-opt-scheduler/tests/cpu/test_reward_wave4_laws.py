"""TDD RED->GREEN tests for Wave-4 contraction routing, contiguous DMA, and FP8 overlap laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, SearchSpec, prove_interval_bounds, ratchet, solve
from furiosa_opt_scheduler.ir.rlir import audit_rlir, load_rlir
from furiosa_opt_scheduler.ir.visa import load_visa_json
from furiosa_opt_scheduler.machine import routing_laws as rl


def test_dm_to_dm_fanout_ring_and_wide_blocks_reduction_laws() -> None:
    """DM->DM Replicated scales linearly with blocks; Ring wins <=4096; halved blocks win >4096."""
    m = Machine()
    iv = m.interval_pair()
    f8 = rl.dm_to_dm_fanout_us(m, 524_288, 8, chunk_spread=16)
    f16 = rl.dm_to_dm_fanout_us(m, 524_288, 16, chunk_spread=16)
    f32 = rl.dm_to_dm_fanout_us(m, 524_288, 32, chunk_spread=16)
    assert 160.0 <= f8 <= 178.0
    assert f16 == pytest.approx(2.0 * f8)
    assert f32 == pytest.approx(4.0 * f8)
    assert rl.dm_to_dm_fanout_us(iv.lo, 524_288, 8) < f8 < rl.dm_to_dm_fanout_us(iv.hi, 524_288, 8)
    assert rl.dm_to_dm_fanout_us(m, 0, 8) == 0.0
    assert rl.dm_to_dm_fanout_us(m, 524_288, 1) == 0.0

    ring = rl.contraction_routing_cost(m, 4096, 24576, 4, 64, 2, "Ring")
    repl = rl.contraction_routing_cost(m, 4096, 24576, 32, 8, 4, "Replicated")
    assert ring.legal and ring.fanout_us == 0.0 and ring.total_us < repl.total_us - 120.0

    illegal_ring = rl.contraction_routing_cost(m, 12288, 4096, 32, 8, 1, "Ring")
    assert not illegal_ring.legal
    wide_b8 = rl.contraction_routing_cost(m, 12288, 4096, 32, 8, 1, "Replicated")
    wide_b4 = rl.contraction_routing_cost(m, 12288, 4096, 32, 4, 2, "Replicated")
    assert wide_b4.fanout_us < wide_b8.fanout_us - 80.0
    assert wide_b4.total_us < wide_b8.total_us - 20.0


def test_contiguous_dma_avoids_indirect_gather_issuer_hold_in_visa_lb() -> None:
    """Contiguous vISA Dma ops charge burst launch/BW with zero indirect gather_issuer_hold_us."""
    m = Machine(chips=1)
    iv = m.interval_pair()
    u16k = rl.contiguous_dma_us(m, 16_384, active_slices=256)
    u2m = rl.contiguous_dma_us(m, 2_097_152, active_slices=256)
    u3m = rl.contiguous_dma_us(m, 3_145_728, active_slices=256)
    assert 0.45 <= u16k <= 0.60
    assert 3.00 <= u2m <= 3.40
    assert 4.30 <= u3m <= 4.80
    assert rl.contiguous_dma_us(iv.lo, 3_145_728) < u3m < rl.contiguous_dma_us(iv.hi, 3_145_728)

    dram_sh = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "InSlice": {"Symbol": {"symbol": "X", "size": 4096}},
        },
    }
    sram_sh = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "InSlice": {"Symbol": {"symbol": "X", "size": 4096}},
        },
    }
    raw = {
        "functions": {
            "contig_chain": {
                "params": [
                    {
                        "Tensor": {
                            "decl": {"var": 0, "shape": dram_sh, "element_type": "Float32"},
                            "metadata": {"name": "src", "shape": "", "source": None},
                        }
                    }
                ],
                "constants": {},
                "body": [
                    {
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_shape": dram_sh,
                                        "output_shape": sram_sh,
                                        "input_element_type": "Float32",
                                        "output_element_type": "Float32",
                                    },
                                    "input": 0,
                                    "output": {"Fresh": {"result": i + 1}},
                                }
                            }
                        },
                        "metadata": None,
                    }
                    for i in range(10)
                ]
                + [{"kind": {"Return": {"values": [10]}}, "metadata": None}],
            }
        },
        "launches": [["contig_chain", {"chip": 1}]],
    }
    prog = load_visa_json(raw)
    assert all(bool(op.attrs.get("contiguous_dma")) for op in prog.all_ops())
    sol = solve(prog, SearchSpec(machine=m, chips=1))
    ib = prove_interval_bounds(prog, sol, SearchSpec(machine=m, chips=1))
    assert sol.verdict.verified and ib.verified
    assert ib.l_phys_us < 10.0


def test_rlir_audit_serializes_engines_across_top_level_clustersync() -> None:
    """ClusterSync barriers prevent Main and DMA in separate epochs from falsely overlapping."""
    raw = {
        "schema": "rlir-structure/v3",
        "commands": [
            {"path": "root/0", "kind": "DmaCommand", "context": "dma", "begin": 0, "end": 20000},
            {
                "path": "root/1",
                "kind": "ClusterSync",
                "context": "core",
                "begin": 20000,
                "end": 21500,
            },
            {
                "path": "root/2",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 21500,
                "end": 41500,
            },
        ],
    }
    aud = audit_rlir(load_rlir(raw), Machine(chips=1))
    assert aud.engine_us["DMA"] == pytest.approx(20.0)
    assert aud.engine_us["Main"] == pytest.approx(20.0)
    assert aud.engine_us["Sync"] == pytest.approx(1.5)
    assert aud.schedule_us == pytest.approx(41.5)


def test_packets_fp8_read_dm_contention_burstdm_and_pcie_broadcast_laws() -> None:
    """FP8 aligned/halfburst reads, Main||TDMA contention, BurstDm stores, and TP2 broadcast."""
    m = Machine(chips=2)
    iv = m.interval_pair()
    aligned = rl.packets_fp8_hbm_read_us(m, 11_141_120, 2560, aligned_256b=True, static_us=9.46)
    halfb = rl.packets_fp8_hbm_read_us(m, 11_141_120, 2176, aligned_256b=False, static_us=13.11)
    assert 17.5 <= aligned <= 19.5
    assert 26.0 <= halfb <= 29.0
    assert halfb > aligned * 1.40
    assert (
        rl.packets_fp8_hbm_read_us(iv.lo, 11_141_120, 2560)
        < aligned
        < rl.packets_fp8_hbm_read_us(iv.hi, 11_141_120, 2560)
    )

    iso = rl.main_tdma_dm_contention_us(m, 22.97, 0.0)
    ov = rl.main_tdma_dm_contention_us(m, 22.97, 30.55)
    assert iso.stretch_ratio == pytest.approx(1.0)
    assert 1.33 <= ov.stretch_ratio <= 1.40
    assert 29.8 <= ov.stretched_main_us <= 32.0
    assert ov.hidden_dma_us / 30.55 >= 0.70

    st = rl.burstdm_hbm_store_us(m, 1_114_112, 4352, dm_stage_us=8.55, static_us=2.41)
    assert 10.5 <= st <= 11.8
    assert (
        rl.burstdm_hbm_store_us(iv.lo, 1_114_112, 4352, dm_stage_us=8.55)
        < st
        < rl.burstdm_hbm_store_us(iv.hi, 1_114_112, 4352, dm_stage_us=8.55)
    )

    ag = rl.pcie_hbm_broadcast_us(m, 1_310_720, chips=2, static_us=19.86)
    assert 34.0 <= ag <= 37.5
    pair = ratchet.Pair(
        "aligned_vs_halfburst",
        ratchet.Arm("aligned", 18.50, aligned),
        ratchet.Arm("halfburst", 27.66, halfb),
        noise=1.0,
    )
    assert pair.status() == ratchet.RankStatus.OK
