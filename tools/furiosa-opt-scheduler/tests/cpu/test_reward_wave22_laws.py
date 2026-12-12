"""RED->GREEN unit tests for Wave 22 mapping/extent, structured codegen, and PDMA FIFO laws."""

from __future__ import annotations

from typing import Any

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.visa import load_visa_json
from furiosa_opt_scheduler.ir.visa_mapping import (
    make_tensor_spec,
    mapped_sym_extents,
    parse_mapping_shape,
)
from furiosa_opt_scheduler.ir.visa_ops import DM_MAX_CHIP_BYTES
from furiosa_opt_scheduler.machine import pdma_fifo_laws as pfl
from furiosa_opt_scheduler.search.codegen.module_lift import EmitOptions
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    ConvertStmt,
    RunStmt,
    build_schedule_ir,
    mapping_spec,
)
from furiosa_opt_scheduler.search.space.cuts import Step, make_candidate


def sym(name: str, size: int) -> dict[str, Any]:
    return {"Symbol": {"symbol": name, "size": size}}


def pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {"Pair": {"left": left, "right": right}}


def bcast(size: int) -> dict[str, Any]:
    return {"Broadcast": {"size": size}}


def stmt(kind: dict[str, Any], rname: str | None = None) -> dict[str, Any]:
    meta = {"result": {"name": rname}} if rname else None
    return {"kind": kind, "metadata": meta}


def test_repeated_symbol_across_axis_classes_never_over_multiplies() -> None:
    """Repeated symbols across Chip/Cluster/Partitioning/InSlice cap at true per-chip extent."""
    sh = parse_mapping_shape(
        {
            "region": "Sram",
            "mappings": {
                "Chip": {"Stride": {"inner": sym("Hidden", 4096), "stride": 1024}},
                "Cluster": {"Resize": {"inner": sym("Hidden", 4096), "resize": 2}},
                "Partitioning": {"Stride": {"inner": sym("Hidden", 4096), "stride": 16}},
                "InSlice": pair(
                    sym("Rows", 64),
                    {"Modulo": {"inner": sym("Hidden", 4096), "modulo": 16}},
                ),
            },
        }
    )
    all_ext = mapped_sym_extents(sh.mappings, exclude_chip=False)
    per_chip = mapped_sym_extents(sh.mappings, exclude_chip=True)
    assert all_ext["Hidden"] == 4096
    assert per_chip["Hidden"] == 1024
    spec = make_tensor_spec(0, "sharded_act", sh, "bf16")
    assert spec.nbytes == 64 * 1024 * 2


def test_visa_dma_extent_valid_length_write_view_and_dm_overflow_guard() -> None:
    """Dma.extent, DmaGather.valid_length, WriteView, and 256 MiB DM cap prevent PB/GiB blowups."""
    s_dram_full = {
        "region": "Dram",
        "mappings": {"Chip": bcast(1), "InSlice": pair(sym("Rows", 1024), sym("Cols", 512))},
    }
    s_dm_tile = {
        "region": "Sram",
        "mappings": {
            "Chip": bcast(1),
            "Cluster": bcast(2),
            "Partitioning": bcast(64),
            "InSlice": pair(sym("Rows", 1024), sym("Cols", 512)),
        },
    }
    s_dm_overflow = {
        "region": "Sram",
        "mappings": {
            "Chip": sym("Chips", 4),
            "Cluster": sym("Pc", 512),
            "Partitioning": sym("Ps", 18432),
            "InSlice": pair(sym("Pp", 32768), sym("Pe", 2048)),
        },
    }
    s_tbl_small = {
        "region": "Dram",
        "mappings": {"Chip": sym("Chips", 4), "InSlice": pair(sym("Qr", 64), sym("Rb", 512))},
    }
    s_idx_huge = {
        "region": "Dram",
        "mappings": {
            "Chip": sym("Chips", 4),
            "InSlice": pair(sym("Tt", 32), pair(sym("G", 64), sym("Ep", 18432))),
        },
    }
    s_vals_huge = {
        "region": "Sram",
        "mappings": {
            "Chip": sym("Chips", 4),
            "Cluster": bcast(2),
            "Partitioning": pair(sym("Tt", 32), sym("G", 64)),
            "InSlice": pair(sym("Ep", 18432), sym("Rb", 512)),
        },
    }
    s_idx_vl = {
        "region": "Dram",
        "mappings": {"Chip": bcast(1), "InSlice": sym("Idx", 1024)},
    }
    s_vals_vl = {
        "region": "Sram",
        "mappings": {
            "Chip": bcast(1),
            "Cluster": bcast(2),
            "Partitioning": bcast(64),
            "InSlice": pair(sym("Idx", 1024), sym("Cols", 512)),
        },
    }
    raw = {
        "functions": {
            "bounds_step": {
                "params": [
                    {
                        "Tensor": {
                            "decl": {"var": 0, "shape": s_dram_full, "element_type": "Bfloat16"}
                        }
                    },
                    {
                        "Tensor": {
                            "decl": {"var": 1, "shape": s_tbl_small, "element_type": "Float8e4m3"}
                        }
                    },
                    {"Tensor": {"decl": {"var": 2, "shape": s_idx_huge, "element_type": "Int32"}}},
                    {"Tensor": {"decl": {"var": 3, "shape": s_idx_vl, "element_type": "Int32"}}},
                ],
                "constants": {
                    "0": {"Int": {"I64": 128}},
                    "1": {"Int": {"I64": 64}},
                },
                "body": [
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_shape": s_dram_full,
                                        "output_shape": s_dm_tile,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 0,
                                    "extent": {"axis": sym("Rows", 1024), "count": {"Var": 0}},
                                    "output": {"Fresh": {"result": 10}},
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_shape": s_dram_full,
                                        "output_shape": s_dm_overflow,
                                        "output_element_type": "Float32",
                                    },
                                    "input": 0,
                                    "output": {"Fresh": {"result": 11}},
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "DmaGather": {
                                    "args": {
                                        "table_shape": s_tbl_small,
                                        "indices_shape": s_idx_huge,
                                        "values_shape": s_vals_huge,
                                        "element_type": "Float8e4m3",
                                    },
                                    "table": 1,
                                    "indices": 2,
                                    "output": {"Fresh": {"result": 12}},
                                }
                            }
                        }
                    ),
                    stmt(
                        {
                            "TensorOp": {
                                "DmaGather": {
                                    "args": {
                                        "table_shape": s_dram_full,
                                        "indices_shape": s_idx_vl,
                                        "values_shape": s_vals_vl,
                                        "element_type": "Bfloat16",
                                    },
                                    "table": 0,
                                    "indices": 3,
                                    "valid_length": {"Var": 1},
                                    "output": {"Fresh": {"result": 13}},
                                }
                            }
                        }
                    ),
                    stmt({"Return": {"values": [10]}}),
                ],
            }
        },
        "launches": [["bounds_step", {"chip": 4}]],
    }
    prog = load_visa_json(raw)
    ops = prog.all_ops()
    # Dma.extent scales 1024 -> 128 rows (128 * 512 * 2 = 131,072 B).
    assert ops[0].attrs["transfer_nbytes"] == 128 * 512 * 2
    assert "symbolic_envelope_overflow" not in ops[0].attrs
    # Petabyte DM overflow flags symbolic_envelope_overflow and clamps via source/DM cap.
    assert ops[1].attrs["symbolic_envelope_overflow"] is True
    assert ops[1].attrs["transfer_nbytes"] <= DM_MAX_CHIP_BYTES
    assert ops[1].attrs["transfer_nbytes"] == 1024 * 512 * 2
    # 77.3 GiB DmaGather flags overflow and resolves to its 32 KiB table bound.
    assert ops[2].attrs["symbolic_envelope_overflow"] is True
    assert ops[2].attrs["transfer_nbytes"] == 64 * 512
    # DmaGather.valid_length scales 1024 -> 64 rows (64 * 512 * 2 = 65,536 B).
    assert ops[3].attrs["valid_length"] == 64
    assert ops[3].attrs["transfer_nbytes"] == 64 * 512 * 2


def test_structured_mapping_spec_axis_expressions_and_unique_names() -> None:
    """mapping_spec emits structured VISA axis expressions and distinct names per layout."""
    hbm = mapping_spec(ShapeTemplate(Space.HBM, "bf16", (("Rows", 8), ("Hidden", 512))), 8, chips=1)
    assert (hbm.sequence, hbm.chip, hbm.cluster, hbm.slice) == ("1", "1", "1", "1")
    assert hbm.in_slice == "Rows, Hidden"

    dm_a = mapping_spec(
        ShapeTemplate(
            Space.DM,
            "bf16",
            (("Rows", 8), ("Hidden", 512)),
            cuts=(AxisCut("Hidden", 2, "cluster"), AxisCut("Hidden", 16, "slice")),
            active_slices=128,
        ),
        8,
        chips=1,
    )
    dm_b = mapping_spec(
        ShapeTemplate(
            Space.DM,
            "bf16",
            (("Rows", 8), ("Hidden", 512)),
            cuts=(AxisCut("Hidden", 2, "cluster"), AxisCut("Hidden", 32, "slice")),
            active_slices=128,
        ),
        8,
        chips=1,
    )
    assert dm_a.cluster == "Hidden / 256"
    assert dm_a.slice == "Hidden % 256 / 16 # 256"
    assert dm_a.in_slice == "Rows, Hidden % 16"
    assert dm_b.cluster == "Hidden / 256"
    assert dm_b.slice == "Hidden % 256 / 8 # 256"
    assert dm_b.in_slice == "Rows, Hidden % 8"
    assert dm_a.name != dm_b.name

    # Two distinct axis layouts with identical total element count never collide.
    alt = mapping_spec(ShapeTemplate(Space.HBM, "bf16", (("Rows", 8), ("Inter", 512))), 8, chips=1)
    assert alt.in_slice == "Rows, Inter"
    assert alt.name != hbm.name

    # Flat-integer fallback remains intact when no axis metadata is available.
    flat = mapping_spec(ShapeTemplate(Space.HBM, "bf16", (), nbytes_override=1024), 8, chips=1)
    assert flat.in_slice == "512"


def test_schedule_lower_emits_convert_only_for_same_logical_tensor_placement() -> None:
    """SpecLowerer emits ConvertStmt only across same-logical-tensor placement changes."""
    hbm_act = ShapeTemplate(Space.HBM, "bf16", (("Rows", 64), ("Hidden", 512)))
    dm_act = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 64), ("Hidden", 512)),
        cuts=(AxisCut("Hidden", 2, "cluster"), AxisCut("Hidden", 16, "slice")),
        active_slices=128,
    )
    mismatched_tile = ShapeTemplate(Space.DM, "bf16", (("Rows", 8), ("Hidden", 64)))
    different_axes = ShapeTemplate(Space.DM, "bf16", (("Rows", 64), ("Inter", 512)))

    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "Hidden": 512}), 64 * 512 * 2
        ),
        1: TensorSpec(
            1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "Hidden": 512}), 64 * 512 * 2
        ),
        2: TensorSpec(
            2, "z", Space.DM, "bf16", FrozenMapping({"Rows": 64, "Hidden": 512}), 64 * 512 * 2
        ),
        3: TensorSpec(
            3, "w", Space.DM, "bf16", FrozenMapping({"Rows": 64, "Hidden": 512}), 64 * 512 * 2
        ),
    }
    op_same = Op("norm", "ve", OpRole.NORM, (0,), (1,))
    op_mismatch_vol = Op("tile_consumer", "ve", OpRole.VE, (1,), (2,))
    op_mismatch_ax = Op("inter_consumer", "ve", OpRole.VE, (2,), (3,))
    prog = Program(
        "same_tensor_conv",
        (0,),
        (3,),
        (op_same, op_mismatch_vol, op_mismatch_ax),
        FrozenMapping(ts),
    )
    st = (Step("ve", Engine.SUB, 1.0, (), (0,)),)
    domains = {
        "norm": (make_candidate("c0", op_same, (dm_act,), (dm_act,), st, 1),),
        "tile_consumer": (
            make_candidate("c1", op_mismatch_vol, (mismatched_tile,), (dm_act,), st, 1),
        ),
        "inter_consumer": (
            make_candidate("c2", op_mismatch_ax, (different_axes,), (hbm_act,), st, 1),
        ),
    }
    chosen = {"norm": "c0", "tile_consumer": "c1", "inter_consumer": "c2"}
    ir_s = build_schedule_ir(prog, chosen, domains, chips=1, opts=EmitOptions(module_lift=False))
    convs = [s for s in ir_s.stmts if isinstance(s, ConvertStmt)]
    runs = {s.path: s for s in ir_s.stmts if isinstance(s, RunStmt)}

    # Exactly ONE ConvertStmt (HBM -> DM on same logical tensor Rows x Hidden for `norm`).
    assert len(convs) == 1
    assert convs[0].transfer == "Tdma"
    assert convs[0].arg == "x"
    assert runs["norm"].args == [convs[0].bind]
    assert runs["tile_consumer"].args == ["norm"]
    assert runs["inter_consumer"].args == ["tile_consumer"]


def test_switch_ring_broadcast_vs_tdma_stos_red_to_green() -> None:
    """CustomBroadcast ring_size=256 is 7.27x slower than TDMA StoS for 512 KB payloads."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: pricing CustomBroadcast as zero-cost flips against TDMA StoS.
    red = ratchet.Pair(
        "naive_switch_ring256_zero_cost_flip",
        ratchet.Arm("tdma_stos_512kb", 4.66, 5.74),
        ratchet.Arm("custom_bcast_ring256", 33.87, 0.0),
        noise=0.5,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: O(packets * ring_size) captures 33.87 us vs 4.66 us TDMA StoS and 17.88 ms step delta.
    custom = pfl.switch_ring_broadcast_vs_stos_us(
        m, 524_288, ring_size=256, packets=128, use_custom_broadcast=True
    )
    stos = pfl.switch_ring_broadcast_vs_stos_us(
        m, 524_288, ring_size=256, packets=128, use_custom_broadcast=False
    )
    assert custom.custom_broadcast_us == pytest.approx(33.87, abs=0.05)
    assert stos.tdma_stos_us == pytest.approx(4.66, abs=0.05)
    assert custom.prefer_tdma_stos is True
    assert stos.selected_group_us < custom.selected_group_us
    assert (
        pfl.switch_ring_broadcast_vs_stos_us(iv.lo, 524_288).custom_broadcast_us
        < custom.custom_broadcast_us
        < pfl.switch_ring_broadcast_vs_stos_us(iv.hi, 524_288).custom_broadcast_us
    )


def test_hidden_contraction_and_subburst_scale_gather_red_to_green() -> None:
    """Shrinking a hidden contraction yields 0 us while sub-256B scale gathers regress +213 us/L."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: crediting contraction speedup inside overlapping weight DMA flips W8A8 vs BF16.
    red = ratchet.Pair(
        "naive_hidden_contraction_flip",
        ratchet.Arm("bf16_hidden_down", 1281.90, 1361.90),
        ratchet.Arm("w8a8_prequant_down", 1495.13, 1281.90),
        noise=5.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: 4.81 us contraction inside 13.69 us weight load is 100% hidden (0 us gain).
    bf16 = pfl.hidden_contraction_and_subburst_gather_us(
        m,
        weight_bytes=8_388_608,
        contraction_us=4.81,
        gather_rows=64,
        row_bytes=2_048,
        groups_per_layer=20.70,
        base_us=939.00,
    )
    w8a8 = pfl.hidden_contraction_and_subburst_gather_us(
        m,
        weight_bytes=8_388_608,
        contraction_us=2.40,
        gather_rows=64,
        row_bytes=2_048,
        prequant_dm_copy_us=6.40,
        scale_gather_rows=64,
        scale_row_bytes=32,
        groups_per_layer=20.70,
        base_us=939.00,
    )
    assert bf16.weight_load_us == pytest.approx(13.69, abs=0.05)
    assert bf16.contraction_hidden and w8a8.contraction_hidden
    assert bf16.exposed_contraction_us == 0.0 and w8a8.exposed_contraction_us == 0.0
    assert bf16.gather_us == pytest.approx(2.88, abs=0.05)
    assert w8a8.scale_gather_us == pytest.approx(3.90, abs=0.05)
    assert w8a8.scale_gather_us > bf16.gather_us
    assert bf16.total_us == pytest.approx(1281.90, abs=1.0)
    assert w8a8.total_us == pytest.approx(1495.13, abs=1.0)
    assert bf16.total_us < w8a8.total_us
    assert (
        pfl.hidden_contraction_and_subburst_gather_us(iv.lo, scale_gather_rows=64).total_us
        < pfl.hidden_contraction_and_subburst_gather_us(m, scale_gather_rows=64).total_us
        < pfl.hidden_contraction_and_subburst_gather_us(iv.hi, scale_gather_rows=64).total_us
    )


def test_pdma_shared_tdma_fifo_shared_bcast_burst_tile_and_4chip_routing() -> None:
    """PDMA overlaps preloaded Main only, serializes post-PDMA TDMA; 4-chip routing scales."""
    m2, m4 = Machine(chips=2), Machine(chips=4)
    iv4 = m4.interval_pair()

    # Shared TDMA FIFO: preloaded Main overlaps 100%, post-PDMA TDMA stalls 100%.
    streamed = pfl.pdma_shared_tdma_fifo_us(m2, half_streamed=True, preload_before_pdma=True)
    unstreamed = pfl.pdma_shared_tdma_fifo_us(m2, half_streamed=False, preload_before_pdma=True)
    pdma_first = pfl.pdma_shared_tdma_fifo_us(
        m2, half_streamed=False, preload_before_pdma=False, base_us=38.45
    )
    preload_first = pfl.pdma_shared_tdma_fifo_us(
        m2, half_streamed=True, preload_before_pdma=True, base_us=24.74
    )
    assert streamed.pdma_half_us == pytest.approx(12.78, abs=0.05)
    assert streamed.overlapped_main_us == pytest.approx(11.22, abs=0.05)
    assert streamed.fifo_stall_us == pytest.approx(9.82, abs=0.05)
    assert streamed.window_us == pytest.approx(35.15, abs=0.05)
    assert streamed.window_us - unstreamed.window_us == pytest.approx(-3.62, abs=0.05)
    assert preload_first.total_us == pytest.approx(59.89, abs=0.1)
    assert pdma_first.total_us == pytest.approx(72.27, abs=0.1)
    assert preload_first.total_us < pdma_first.total_us

    # Shared HBM broadcast + 256-B tile alignment + quantized gate-mul tax.
    c2 = pfl.shared_hbm_bcast_and_burst_tile_us(m2, metadata_clusters=2, base_us=828.71)
    c1 = pfl.shared_hbm_bcast_and_burst_tile_us(m2, metadata_clusters=1, base_us=828.71)
    assert c2.hbm_bcast_gain_us == 0.0 and c2.dm_copy_gain_us == pytest.approx(5.77, abs=0.05)
    assert c2.total_us == pytest.approx(822.94, abs=0.1)
    assert c2.total_us < c1.total_us
    aligned = pfl.shared_hbm_bcast_and_burst_tile_us(m2, kept_cols=128, dtype_bytes=2)
    unaligned = pfl.shared_hbm_bcast_and_burst_tile_us(m2, kept_cols=192, dtype_bytes=2)
    assert aligned.burst_aligned_256b and not unaligned.burst_aligned_256b
    assert unaligned.burst_staging_us == pytest.approx(30.40, abs=0.1)

    # 4-chip bucket-free live-group & router scaling + 43L rolled-step overlap.
    l4 = pfl.four_chip_routed_layer_scaling_us(
        m4, live_groups_per_chip=4, router_mode="sparse_index"
    )
    l16_sp = pfl.four_chip_routed_layer_scaling_us(
        m4, live_groups_per_chip=16, router_mode="sparse_index"
    )
    l16_dh = pfl.four_chip_routed_layer_scaling_us(
        m4, live_groups_per_chip=16, router_mode="dense_history"
    )
    l16_wt = pfl.four_chip_routed_layer_scaling_us(
        m4, live_groups_per_chip=16, router_mode="window_table"
    )
    step_rolled = pfl.four_chip_routed_layer_scaling_us(
        m4,
        live_groups_per_chip=16,
        total_layers=43,
        dense_history_layers=20,
        window_table_layers=2,
        rolled_step=True,
    )
    step_unrolled = pfl.four_chip_routed_layer_scaling_us(
        m4,
        live_groups_per_chip=16,
        total_layers=43,
        dense_history_layers=20,
        window_table_layers=2,
        rolled_step=False,
    )
    assert l4.total_us == pytest.approx(2043.21, abs=0.5)
    assert l16_sp.total_us == pytest.approx(3670.83, abs=0.5)
    assert l16_dh.total_us == pytest.approx(3411.47, abs=0.5)
    assert l16_wt.total_us == pytest.approx(3274.24, abs=0.5)
    assert step_rolled.total_us == pytest.approx(149893.87, abs=2.0)
    assert l4.total_us < l16_wt.total_us < l16_dh.total_us < l16_sp.total_us
    assert step_rolled.total_us < step_unrolled.total_us
    assert (
        pfl.four_chip_routed_layer_scaling_us(iv4.lo, live_groups_per_chip=16).total_us
        < l16_sp.total_us
        < pfl.four_chip_routed_layer_scaling_us(iv4.hi, live_groups_per_chip=16).total_us
    )
