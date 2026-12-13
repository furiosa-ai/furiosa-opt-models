"""Tests for phase diagnosis, Amdahl gate, TCB compilability, ranking ratchet, and corpus."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from furiosa_opt_scheduler import (
    Interval,
    Machine,
    SearchSpec,
    SpanCheck,
    WindowCheck,
    WindowSample,
    diagnose,
    liveness,
    prove_interval_bounds,
    ratchet,
    solve,
)
from furiosa_opt_scheduler.cli import main as cli_main
from furiosa_opt_scheduler.cost.timeline import (
    DispatchKind,
    DispatchSpec,
    DmPortMode,
    TimelineStep,
    simulate_timeline,
)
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
from furiosa_opt_scheduler.machine import (
    alignment_laws as allaws,
    batch_tu_laws as btlaws,
    broadcast_rmw_laws as brlaws,
    collective_laws as claws,
    decode_skew_laws as dslaws,
    dma_laws as dmalaws,
    dpe_rate_laws as drlaws,
    engine_laws as el,
    expert_dispatch_laws as edlaws,
    fusion_laws as fulaws,
    hbm_laws as hlaws,
    kernel_laws as kl,
    laws,
    merge_bcast_laws as mblaws,
    pdma_fifo_laws as pflaws,
    port_laws as ptlaws,
    redistribute_laws as xdlaws,
    routing_laws as rlaws,
    sparse_block_laws as sblaws,
    switch_laws as swlaws,
    window_sweep_laws as wslaws,
)
from furiosa_opt_scheduler.search.space import (
    attend_shared,
    moe_modes,
    peer_modes,
    stage_modes,
    translayout,
)
from tests.calibration import (
    arbitration_laws as alaws,
    branch_seam_laws as bslaws,
    dispatch_laws as dlaws,
    fifo_laws as fl,
    moe_repack_laws as mrlaws,
    pacing_laws as plaws,
    step_laws as stlaws,
    sync_laws as slaws,
    tile_laws as tl,
    vpu_laws as vl,
)

CORPUS_PATH = Path(__file__).resolve().parents[1] / "calibration" / "corpus.json"


def eval_interval(m: Machine, fn: Callable[[Machine], float]) -> Interval:
    iv = m.interval_pair()
    lo, hi = fn(iv.lo), fn(iv.hi)
    return Interval(min(lo, hi), max(lo, hi))


def eval_moe(m: Machine, params: Mapping[str, Any]) -> kl.SmallMoe:
    isr = el.InterReduce(int(params.get("isr_ops", 0)), int(params.get("isr_slices", 1)))
    qb = el.QueueBreak(
        bcast_breaks=int(params.get("bcast_breaks", 0)),
        strided_bytes=int(params.get("strided_bytes", 0)),
    )
    sub = el.SubQueue(
        serial_ops=int(params.get("sub_serial", 0)),
        free_ops=int(params.get("sub_free", 0)),
    )
    store = (
        el.PrefixStore(
            int(params["store_rows"]),
            int(params.get("store_row_bytes", 4096)),
            int(params.get("store_slice_bytes", 1024)),
        )
        if "store_rows" in params
        else None
    )
    return kl.SmallMoe.price(
        m,
        p1_launches=int(params["p1_launches"]),
        shared_launches=int(params["shared_launches"]),
        routed_launches=int(params["routed_launches"]),
        gather_bytes=int(params["gather_bytes"]),
        active_slices=int(params.get("active_slices", 512)),
        routed_bytes=int(params.get("routed_bytes", 12_582_912)),
        epilogue_launches=int(params.get("epilogue_launches", 7)),
        dm_syncs=int(params.get("dm_syncs", 3)),
        isr=isr,
        qbreak=qb,
        aux_hbm_bytes=int(params.get("aux_hbm_bytes", 0)),
        dm_copy_us=float(params.get("dm_copy_us", 0.0)),
        sub=sub,
        store=store,
    )


def eval_span(m: Machine, law: str, params: Mapping[str, Any]) -> Interval:
    if law == "grouped_weight":
        return eval_interval(
            m,
            lambda x: kl.grouped_weight_us(
                x,
                int(params["wdb0"]),
                groups=int(params["groups"]),
                kc=int(params["kc"]),
                nc=int(params["nc"]),
                web=float(params["web"]),
            ),
        )
    if law == "gather":
        return eval_interval(m, lambda x: laws.gather(x, int(params["nbytes"])))
    if law == "gather_512b":
        return eval_interval(m, lambda x: laws.gather(x, int(params["nbytes"]), random_512b=True))
    if law == "chunk_dma":
        return eval_interval(
            m, lambda x: el.chunk_dma_us(x, int(params["nbytes"]), int(params["chunks"]))
        )
    if law == "indirect_dma":
        return eval_interval(
            m,
            lambda x: (
                laws.indirect_dma_floor_overhead(
                    x,
                    int(params["gather_bytes"]),
                    int(params["scatter_bytes"]),
                    gather_repl=int(params["gather_repl"]),
                    random_512b_paged=bool(params.get("random_512b_paged", False)),
                ).indirect_us
            ),
        )
    if law == "tu_launch":
        return eval_interval(m, lambda x: kl.SmallMoe.launch_us(x, int(params["launches"])))
    if law == "moe_dma":
        return eval_interval(m, lambda x: eval_moe(x, params).dma_us)
    if law == "prefix_store":
        return eval_interval(
            m,
            lambda x: el.PrefixStore(
                int(params["rows"]), int(params["row_bytes"]), int(params["slice_bytes"])
            ).cost(x),
        )
    if law == "dense_floor":
        rows, ctx, kv = int(params["rows"]), int(params["ctx"]), int(params["kv_bytes"])
        ml, rl, al = (
            int(params["mlp_layers"]),
            int(params["rec_layers"]),
            int(params["attn_layers"]),
        )
        use_sp = bool(params["sp"])

        def floor_fn(x: Machine) -> float:
            mlp = ml * kl.fp8_mlp_us(
                x,
                rows,
                5120,
                9216,
                gu_bytes=95_551_488,
                dn_bytes=48_365_568,
                gu_panels=10,
                dn_panels=9,
            )
            rec = rl * max(laws.gdn_decode_step(x, rows * 24 * 128 * 128 * 2, rows, heads=24))
            attn = el.WideDecode(rows, ctx, kv, row_tile=16, key_tile=64, layers=al).cost(x)
            sp_tr = kl.SpTransfer(rows, 5120, layers=ml)
            coll = sp_tr.sp_us(x) if use_sp else sp_tr.ar_us(x)
            return mlp + rec + attn + coll

        return eval_interval(m, floor_fn)
    if law == "switch_fanout":
        sf = laws.SwitchFanout(
            flits=int(params["flits"]),
            slice1=int(params["slice1"]),
            slice0=int(params["slice0"]),
            ops=int(params["ops"]),
            base_us=float(params.get("base_us", 0.0)),
            trf_pad_us=float(params.get("trf_pad_us", 0.0)),
        )
        return eval_interval(m, sf.cost)
    if law == "rolled_drain":
        rl = laws.RolledLoop(
            envelope_rows=int(params["envelope_rows"]),
            live_rows=int(params["live_rows"]),
            chunk_rows=int(params["chunk_rows"]),
            op_calls=int(params["op_calls"]),
            chunks=int(params.get("chunks", 1)),
        )
        return eval_interval(m, rl.drain_us)
    if law == "chunked_send":
        cs = fl.ChunkedSendLoop(
            chunk_bytes=int(params["chunk_bytes"]),
            chunks_per_layer=int(params["chunks_per_layer"]),
            main_chunk_us=float(params.get("main_chunk_us", 0.0)),
            coalesce_chunks=int(params.get("coalesce_chunks", 1)),
            layers=int(params.get("layers", 1)),
        )
        return eval_interval(m, cs.cost)
    if law == "vpu_narrow_reduce":
        vn = vl.VpuNarrowReduce(
            per_slice_vecs=int(params["per_slice_vecs"]),
            reduce_passes=int(params["reduce_passes"]),
            logic_chain_ops=int(params.get("logic_chain_ops", 3)),
            narrow_lanes=int(params.get("narrow_lanes", 4)),
            setup_us_per_pass=float(params.get("setup_us_per_pass", 0.0)),
        )
        return eval_interval(m, vn.cost)
    if law == "pcie_allgather_4chip":
        return eval_interval(
            m,
            lambda x: (
                laws.chip_reduce(x, int(params["payload_bytes"]), 2, 2, scatter=True)
                + x.pdma_hbm_bounce_us
            ),
        )
    if law == "attn_mass_trip":
        am = tl.AttentionMassChoice(
            qk_us=float(params["qk_us"]),
            pv_base_us=float(params["pv_base_us"]),
            ve_exp_us=float(params["ve_exp_us"]),
            mode=tl.AttentionMassMode(str(params["mode"])),
            head_dim=int(params.get("head_dim", 128)),
            extra_tu_channels=int(params.get("extra_tu_channels", 8)),
            sub_extra_us=float(params.get("sub_extra_us", 2.2)),
            trf_fill_us=float(params.get("trf_fill_us", 1.37)),
        )
        return eval_interval(m, am.cost)
    if law == "pdma_hbm_shuffle":
        return eval_interval(
            m,
            lambda x: laws.pdma_hbm_shuffle(
                x,
                int(params["payload_bytes"]),
                concurrent_hbm_traffic=bool(params.get("concurrent_hbm_traffic", False)),
                include_bounce=bool(params.get("include_bounce", True)),
                three_tensor_bounce=bool(params.get("three_tensor_bounce", False)),
            ),
        )
    if law == "tdma_chip_shuffle":
        return eval_interval(
            m,
            lambda x: laws.tdma_chip_shuffle(
                x,
                int(params["payload_bytes"]),
                per_slice_bytes=int(params["per_slice_bytes"]),
                tile_bytes=int(params["tile_bytes"]),
            ),
        )
    if law == "microbatch_branch_barrier":
        return eval_interval(
            m,
            lambda x: (
                stlaws.microbatch_branch_barrier_cost(
                    x,
                    float(params.get("in_flight_pdma_us", 0.0)),
                    order_mode="source"
                    if str(params.get("order_mode", "source")) == "source"
                    else "dag",
                    runtime_branch_guarded=bool(params.get("runtime_branch_guarded", True)),
                    microbatch_factor=int(params.get("microbatch_factor", 1)),
                    extra_weight_reload_us=float(params.get("extra_weight_reload_us", 0.0)),
                    bounce_ops=int(params.get("bounce_ops", 0)),
                    branch_guard_pairs=int(params.get("branch_guard_pairs", 0)),
                    overlap_work_us=float(params.get("overlap_work_us", 0.0)),
                    prefix_credit_us=float(params.get("prefix_credit_us", 0.0)),
                    layers=int(params.get("layers", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "sp_collective":
        return eval_interval(
            m,
            lambda x: laws.sp_collective_us(
                x,
                int(params["rows"]),
                int(params["width"]),
                int(params["chips"]),
                partial_dtype="f32"
                if str(params.get("partial_dtype", "bf16")) == "f32"
                else "bf16",
                slab_min_rows=int(params["slab_min_rows"]) if "slab_min_rows" in params else None,
                scatter=bool(params.get("scatter", True)),
                to_hbm=bool(params.get("to_hbm", False)),
                same_socket=bool(params.get("same_socket", False)),
            ),
        )
    if law == "dm_cast_pass":
        return eval_interval(
            m,
            lambda x: (
                laws.dm_cast_pass_us(
                    x,
                    int(params["rows"]),
                    int(params["cols"]),
                    fused_epilogue=bool(params.get("fused_epilogue", False)),
                    min_prefix_rows=int(params.get("min_prefix_rows", 128)),
                    sites=int(params.get("sites", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "strided_sram_to_dram_store":
        return eval_interval(
            m,
            lambda x: laws.strided_sram_to_dram_store(
                x,
                int(params["total_bytes"]),
                int(params["burst_bytes"]),
                active_slices=int(params.get("active_slices", 128)),
                aligned_256b=bool(params["aligned_256b"]) if "aligned_256b" in params else None,
                repack_us=float(params.get("repack_us", 0.0)),
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "hbm_leaf_linear":
        return eval_interval(
            m,
            lambda x: laws.hbm_leaf_linear(
                x,
                int(params["rows"]),
                int(params["k"]),
                int(params["n"]),
                dtype_bytes=int(params.get("dtype_bytes", 2)),
            ),
        )
    if law == "unaligned_dram_to_sram_read":
        return eval_interval(
            m,
            lambda x: laws.unaligned_dram_to_sram_read(
                x,
                int(params["total_bytes"]),
                int(params["burst_bytes"]),
                aligned_256b=bool(params["aligned_256b"]) if "aligned_256b" in params else None,
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "pcie_dram_to_dram_gather":
        return eval_interval(
            m,
            lambda x: fl.pcie_dram_to_dram_gather_us(
                x,
                int(params["remote_bytes_per_chip"]),
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "sub_window_compatibility_stall":
        return eval_interval(
            m,
            lambda x: laws.sub_window_compatibility_stall_us(
                x,
                "calculate_no_ve"
                if str(params["main_phase"]) == "calculate_no_ve"
                else "multiply_with_ve",
                "ve_pointwise" if str(params["sub_op"]) == "ve_pointwise" else "transpose_switch",
                float(params["main_us"]),
                float(params["sub_us"]),
            ),
        )
    if law == "binary_tail_pack":
        return eval_interval(
            m,
            lambda x: laws.binary_tail_pack_us(
                x,
                int(params["bulk_bytes"]),
                int(params["active_binary_tails"]),
                int(params.get("skipped_tail_checks", 0)),
            ),
        )
    if law == "dm_to_dm_fanout":
        return eval_interval(
            m,
            lambda x: rlaws.dm_to_dm_fanout_us(
                x,
                int(params["act_bytes"]),
                int(params["blocks"]),
                chunk_spread=int(params.get("chunk_spread", 16)),
                source_slices=int(params.get("source_slices", 256)),
            ),
        )
    if law == "contiguous_dma":
        return eval_interval(
            m,
            lambda x: rlaws.contiguous_dma_us(
                x, int(params["nbytes"]), active_slices=int(params.get("active_slices", 256))
            ),
        )
    if law == "packets_fp8_hbm_read":
        return eval_interval(
            m,
            lambda x: rlaws.packets_fp8_hbm_read_us(
                x,
                int(params["total_bytes"]),
                int(params["burst_bytes"]),
                aligned_256b=bool(params["aligned_256b"]) if "aligned_256b" in params else None,
                active_slices=int(params["active_slices"]) if "active_slices" in params else None,
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "main_tdma_dm_contention":
        return eval_interval(
            m,
            lambda x: (
                rlaws.main_tdma_dm_contention_us(
                    x, float(params["isolated_main_us"]), float(params["concurrent_dma_us"])
                ).stretched_main_us
            ),
        )
    if law == "burstdm_hbm_store":
        return eval_interval(
            m,
            lambda x: rlaws.burstdm_hbm_store_us(
                x,
                int(params["pass_bytes"]),
                int(params["burst_bytes"]),
                dm_stage_us=float(params.get("dm_stage_us", 0.0)),
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "pcie_hbm_broadcast":
        return eval_interval(
            m,
            lambda x: rlaws.pcie_hbm_broadcast_us(
                x,
                int(params["payload_bytes"]),
                chips=int(params.get("chips", 2)),
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "broadcast4_pdma":
        return eval_interval(
            m,
            lambda x: dlaws.broadcast4_pdma_us(
                x, int(params["tx_bytes"]), static_us=float(params.get("static_us", 0.0))
            ),
        )
    if law == "broadcast4_tdma":
        return eval_interval(
            m,
            lambda x: dlaws.broadcast4_tdma_us(
                x, int(params["tx_bytes"]), static_us=float(params.get("static_us", 0.0))
            ),
        )
    if law == "cluster_broadcast_hbm_read":
        return eval_interval(
            m,
            lambda x: dlaws.cluster_broadcast_hbm_read_us(
                x,
                int(params["per_cluster_bytes"]),
                int(params.get("cluster_broadcast", 2)),
                aligned_256b=bool(params.get("aligned_256b", True)),
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "unpacked_fp8_block_expert":
        return eval_interval(
            m,
            lambda x: (
                dlaws.unpacked_fp8_block_expert_us(
                    x,
                    int(params["hidden"]),
                    int(params["inter"]),
                    active_experts=int(params.get("active_experts", 1)),
                    rows_per_expert=int(params.get("rows_per_expert", 1)),
                    packed=bool(params.get("packed", False)),
                    per_expert_bytes=int(params["per_expert_bytes"])
                    if "per_expert_bytes" in params
                    else None,
                ).total_us
            ),
        )
    if law == "dynamic_loop_tospm":
        return eval_interval(
            m,
            lambda x: (
                dlaws.dynamic_loop_tospm_us(
                    x,
                    int(params["outer_trips"]),
                    int(params["inner_trips"]),
                    us_per_iter=float(params.get("us_per_iter", 3.70)),
                ).total_us
            ),
        )
    if law == "dm_cross_pe_redistribute":
        return eval_interval(
            m,
            lambda x: (
                xdlaws.dm_cross_pe_redistribute_us(
                    x,
                    int(params["src_bytes"]),
                    int(params["fanout"]),
                    int(params["k_slices"]),
                    int(params["run_bytes"]),
                    clusters=int(params.get("clusters", 2)),
                    static_us=float(params.get("static_us", 0.0)),
                ).latency_us
            ),
        )
    if law == "hbm_multicast_load":
        return eval_interval(
            m,
            lambda x: xdlaws.hbm_multicast_load_us(
                x,
                int(params["src_bytes"]),
                int(params["fanout"]),
                clusters=int(params.get("clusters", 2)),
                run_bytes=int(params["run_bytes"]) if "run_bytes" in params else None,
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "sram_to_sram_main_contention":
        return eval_interval(
            m,
            lambda x: (
                xdlaws.sram_to_sram_main_contention_us(
                    x,
                    float(params["isolated_main_us"]),
                    float(params["sram_transfer_us"]),
                    slice_tile_offset=int(params.get("slice_tile_offset", 0)),
                    bounce_tensor_us=float(params.get("bounce_tensor_us", 4.97)),
                ).stretched_main_us
            ),
        )
    if law == "listed_gather_backpressure":
        return eval_interval(
            m,
            lambda x: (
                xdlaws.listed_gather_backpressure_us(
                    x,
                    float(params["base_cp_hold_us"]),
                    float(params.get("queued_tdma_ahead_us", 0.0)),
                ).cp_hold_us
            ),
        )
    if law == "w8a8_fp8_rowtile_main":
        return eval_interval(
            m,
            lambda x: (
                xdlaws.w8a8_fp8_rowtile_main_us(
                    x,
                    int(params["rows"]),
                    int(params["k"]),
                    int(params["n"]),
                    static_us=float(params.get("static_us", 0.0)),
                    quant_overhead_us=float(params.get("quant_overhead_us", 0.0)),
                    pass0_weight_dma_us=float(params.get("pass0_weight_dma_us", 0.0)),
                ).total_us
            ),
        )
    if law == "softmax_topk_router":
        return eval_interval(
            m,
            lambda x: xdlaws.softmax_topk_router_us(
                x,
                int(params["rows"]),
                int(params["experts"]),
                int(params["top_k"]),
                hidden=int(params.get("hidden", 2048)),
                chips=int(params.get("chips", 2)),
            ),
        )
    if law == "pcie_allreduce_algorithm":
        alg = "rs_ag" if str(params["algorithm"]) == "rs_ag" else "recursive_doubling"
        return eval_interval(
            m,
            lambda x: fl.pcie_allreduce_algorithm_us(
                x,
                int(params["wire_bytes_per_chip"]),
                algorithm=alg,
                chips=int(params.get("chips", 2)),
            ),
        )
    if law == "merge_pending_sync_penalty":
        return eval_interval(
            m,
            lambda x: (
                slaws.merge_pending_sync_penalty_us(
                    x,
                    loop_limit=int(params.get("loop_limit", 1)),
                    has_scatter=bool(params.get("has_scatter", False)),
                    merge_attempted=bool(params.get("merge_attempted", True)),
                    extra_dram_reuse=int(params["extra_dram_reuse"])
                    if "extra_dram_reuse" in params
                    else None,
                    extra_page_updates=int(params["extra_page_updates"])
                    if "extra_page_updates" in params
                    else None,
                    extra_reuse_dma_waits=int(params["extra_reuse_dma_waits"])
                    if "extra_reuse_dma_waits" in params
                    else None,
                ).penalty_us
            ),
        )
    if law == "feature_split_stride_dma":
        return eval_interval(
            m,
            lambda x: (
                claws.feature_split_stride_dma_us(
                    x,
                    int(params["total_bytes"]),
                    int(params["burst_bytes"]),
                    int(params["feature_slices"]),
                    main_single_wave_us=float(params.get("main_single_wave_us", 13.0)),
                ).dma_us
            ),
        )
    if law == "dual_cluster_pointwise_add":
        return eval_interval(
            m,
            lambda x: (
                claws.dual_cluster_pointwise_add_us(
                    x,
                    int(params["elements"]),
                    dual_cluster=bool(params.get("dual_cluster", True)),
                    dtype_bytes=int(params.get("dtype_bytes", 2)),
                ).latency_us
            ),
        )
    if law == "inter_slice_reduce_main":
        return eval_interval(
            m,
            lambda x: (
                claws.inter_slice_reduce_main_us(
                    x,
                    int(params["reduce_slices"]),
                    active_slices=int(params.get("active_slices", 512)),
                    rows=int(params.get("rows", 8)),
                    base_mac_us=float(params.get("base_mac_us", 0.0)),
                ).total_us
            ),
        )
    if law == "dma_gather_dest_rate":
        return eval_interval(
            m,
            lambda x: (
                claws.dma_gather_dest_rate_us(
                    x,
                    int(params["dest_bytes"]),
                    int(params["burst_bytes"]),
                    static_us=float(params.get("static_us", 0.0)),
                ).latency_us
            ),
        )
    if law == "sub_custom_broadcast_256":
        return eval_interval(
            m,
            lambda x: (
                claws.sub_custom_broadcast_vs_dm_us(
                    x,
                    int(params["source_slices"]),
                    int(params["rows"]),
                    dm_source_bytes=int(params.get("dm_source_bytes", 4096)),
                    dm_fanout=int(params.get("dm_fanout", 8)),
                ).custom_bcast_us
            ),
        )
    if law == "hbm_strided_row_read":
        return eval_interval(
            m,
            lambda x: (
                claws.hbm_strided_row_read_us(
                    x,
                    int(params["rows_per_cluster"]),
                    int(params["slices"]),
                    int(params["run_bytes"]),
                    static_us=float(params.get("static_us", 0.0)),
                ).latency_us
            ),
        )
    if law == "w8a8_main_tdma_stretch":
        return eval_interval(
            m,
            lambda x: (
                rlaws.w8a8_main_tdma_stretch_us(
                    x,
                    float(params["isolated_main_us"]),
                    concurrent_wt_dma=bool(params.get("concurrent_wt_dma", False)),
                    concurrent_store_dma=bool(params.get("concurrent_store_dma", False)),
                    concurrent_dma_us=float(params.get("concurrent_dma_us", 0.0)),
                ).stretched_main_us
            ),
        )
    if law == "chunk_wy_recurrence":
        return eval_interval(
            m,
            lambda x: (
                claws.chunk_wy_recurrence_us(
                    x,
                    int(params["chunks"]),
                    int(params.get("chunk_len", 32)),
                    k_heads=int(params.get("k_heads", 8)),
                    groups=int(params.get("groups", 3)),
                    dk=int(params.get("dk", 128)),
                    dv=int(params.get("dv", 128)),
                    hbm_multicast=bool(params.get("hbm_multicast", True)),
                ).recurrence_us
            ),
        )
    if law == "windowed_gqa_head_slice":
        return eval_interval(
            m,
            lambda x: (
                claws.windowed_gqa_head_slice_us(
                    x,
                    int(params["kv_heads"]),
                    int(params["groups"]),
                    int(params["head_dim"]),
                    int(params["passes"]),
                    live_windows=int(params.get("live_windows", 1)),
                    static_windows=int(params.get("static_windows", 4)),
                ).attention_us
            ),
        )
    if law == "custom_broadcast_ring":
        return eval_interval(
            m,
            lambda x: (
                rlaws.custom_broadcast_ring_us(
                    x,
                    int(params["ring_size"]),
                    int(params["rows"]),
                    source_slices=int(params.get("source_slices", 8)),
                    pre_copy_bytes=int(params.get("pre_copy_bytes", 0)),
                ).switch_us
            ),
        )
    if law == "dma_scatter_burst_cliff":
        return eval_interval(
            m,
            lambda x: (
                slaws.dma_scatter_burst_cliff_us(
                    x,
                    int(params["payload_bytes"]),
                    int(params["burst_bytes"]),
                    overlap_tu_us=float(params.get("overlap_tu_us", 0.0)),
                ).scatter_us
            ),
        )
    if law == "batched_vau_swiglu":
        return eval_interval(
            m,
            lambda x: claws.batched_vau_swiglu_us(
                x,
                int(params["rows"]),
                int(params["active_slices_per_cluster"]),
                invocations=int(params.get("invocations", 1)),
            ),
        )
    if law == "dm_xcluster_exchange":
        return eval_interval(
            m,
            lambda x: claws.dm_xcluster_exchange_us(
                x,
                int(params["bytes_per_dir"]),
                static_us=float(params.get("static_us", 0.0)),
            ),
        )
    if law == "source_order_cluster_sync_stall":
        return eval_interval(
            m,
            lambda x: (
                slaws.source_order_cluster_sync_stall_us(
                    x,
                    float(params["preceding_dma_us"]),
                    float(params["interleaved_tu_us"]),
                    groups=int(params.get("groups", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_stall_us
            ),
        )
    if law == "wave_offsets_extract":
        return eval_interval(
            m,
            lambda x: slaws.wave_offsets_extract_us(x, int(params["waves"])).extract_us,
        )
    if law == "gqa_packed_head_slots":
        return eval_interval(
            m,
            lambda x: (
                swlaws.gqa_packed_head_slots_us(
                    x,
                    int(params["kv_heads"]),
                    int(params["groups"]),
                    int(params["head_dim"]),
                    int(params["unpacked_passes"]),
                    pack_factor=int(params.get("pack_factor", 1)),
                    double_buffer=bool(params.get("double_buffer", False)),
                ).attention_us
            ),
        )
    if law == "sharded_broadcast01":
        mode = str(params.get("mode", "bcast01"))
        return eval_interval(
            m,
            lambda x: (
                swlaws.sharded_broadcast01_vs_custom_us(
                    x,
                    int(params["flits_per_slice"]),
                    int(params["ring_size"]),
                    slice0=int(params.get("slice0", 1)),
                    single_source_flits=int(params["single_source_flits"])
                    if "single_source_flits" in params
                    else None,
                ).custom_bcast_us
                if mode == "custom"
                else swlaws.sharded_broadcast01_vs_custom_us(
                    x,
                    int(params["flits_per_slice"]),
                    int(params["ring_size"]),
                    slice0=int(params.get("slice0", 1)),
                    single_source_flits=int(params["single_source_flits"])
                    if "single_source_flits" in params
                    else None,
                ).bcast01_us
            ),
        )
    if law == "intertranspose_vs_tdma":
        mode = str(params.get("mode", "inter"))
        fused = "bf16_cast" if params.get("fused_op") == "bf16_cast" else "silu"
        return eval_interval(
            m,
            lambda x: (
                swlaws.intertranspose_vs_tdma_us(
                    x, int(params["slice_bytes"]), int(params.get("slice1", 16)), fused_op=fused
                ).tdma_per_op_us
                if mode == "tdma"
                else swlaws.intertranspose_vs_tdma_us(
                    x, int(params["slice_bytes"]), int(params.get("slice1", 16)), fused_op=fused
                ).inter_per_op_us
            ),
        )
    if law == "hbm_multi_unit_split":
        return eval_interval(
            m,
            lambda x: (
                swlaws.hbm_multi_unit_split_us(
                    x,
                    int(params["payload_bytes"]),
                    int(params["units"]),
                    zero_copy=bool(params.get("zero_copy", False)),
                ).latency_us
            ),
        )
    if law == "dual_cluster_sigmoid_mul":
        return eval_interval(
            m,
            lambda x: (
                swlaws.dual_cluster_sigmoid_mul_us(
                    x,
                    int(params["rw_bytes"]),
                    dual_cluster=bool(params.get("dual_cluster", True)),
                    serial_loops=int(params.get("serial_loops", 6)),
                ).latency_us
            ),
        )
    if law == "control_table_prologue_drain":
        return eval_interval(
            m,
            lambda x: (
                slaws.control_table_prologue_drain_us(
                    x,
                    cluster_syncs=int(params.get("cluster_syncs", 2)),
                    core_syncs=int(params.get("core_syncs", 5)),
                    extra_dmas=int(params.get("extra_dmas", 7)),
                    published_in_dispatch=bool(params.get("published_in_dispatch", False)),
                    layers=int(params.get("layers", 40)),
                ).total_drain_us
            ),
        )
    if law == "per_cluster_hbm_read":
        return eval_interval(
            m,
            lambda x: (
                hlaws.per_cluster_hbm_read_us(
                    x, int(params["total_bytes"]), int(params.get("active_clusters", 1))
                ).latency_us
            ),
        )
    if law == "w8a8_packet_k_main":
        return eval_interval(
            m,
            lambda x: (
                hlaws.w8a8_packet_k_main_us(
                    x,
                    int(params["rows"]),
                    int(params["k"]),
                    int(params["n"]),
                    packet_k=int(params.get("packet_k", 8)),
                ).main_us
            ),
        )
    if law == "min_contiguous_burst":
        return eval_interval(
            m,
            lambda x: (
                hlaws.min_contiguous_burst_us(
                    x,
                    int(params["total_bytes"]),
                    int(params["burst_bytes"]),
                    int(params.get("parts", 1)),
                    single_wave_main_us=float(params.get("single_wave_main_us", 0.0)),
                    single_wave_dma_us=float(params.get("single_wave_dma_us", 0.0)),
                    fixed_overhead_us=float(params.get("fixed_overhead_us", 0.0)),
                ).total_us
            ),
        )
    if law == "k_grouped_activation_dma":
        return eval_interval(
            m,
            lambda x: (
                hlaws.k_grouped_activation_dma_us(
                    x,
                    int(params["k_groups"]),
                    int(params["rows"]),
                    int(params["group_k"]),
                    dtype_bytes=int(params.get("dtype_bytes", 2)),
                    k_grouped=bool(params.get("k_grouped", True)),
                ).latency_us
            ),
        )
    if law == "null_record_gather_storm":
        return eval_interval(
            m,
            lambda x: (
                hlaws.null_record_gather_storm_us(
                    x,
                    float(params["modeled_delta_us"]),
                    float(params.get("null_record_frac", 1.0)),
                    unique_null_pages=int(params.get("unique_null_pages", 2)),
                    layers=int(params.get("layers", 22)),
                ).total_delta_us
            ),
        )
    if law == "dm_noc_timeout_trip":
        return eval_interval(
            m,
            lambda x: (
                plaws.dm_noc_timeout_us(
                    x,
                    int(params["main_dmn_util_pct"]),
                    int(params["sub_dmn_util_pct"]),
                    float(params.get("sub_us", 0.70)),
                    sram_dma_in_flight=bool(params.get("sram_dma_in_flight", True)),
                    inner_stride_bytes=int(params.get("inner_stride_bytes", 0)),
                    base_trip_us=float(params.get("base_trip_us", 35.15)),
                ).trip_us
            ),
        )
    if law == "slab_quarter_stretch":
        return eval_interval(
            m,
            lambda x: (
                plaws.slab_quarter_pacing_us(
                    x,
                    int(params["passes"]),
                    int(params["slab_kib"]),
                    float(params["contraction_us"]),
                    quarter0_on_block0=bool(params.get("quarter0_on_block0", True)),
                ).total_stretch_us
            ),
        )
    if law == "dm_elementwise_fusion":
        return eval_interval(
            m,
            lambda x: (
                plaws.dm_elementwise_fusion_us(
                    x, float(params["hbm_mb"]), int(params.get("passes", 1))
                ).total_us
            ),
        )
    if law == "pdma_split_overhead":
        return eval_interval(
            m,
            lambda x: (
                plaws.pdma_split_pipeline_us(
                    x,
                    int(params["pdma_transfers"]),
                    baseline_transfers=int(params.get("baseline_transfers", 1)),
                    extra_multichip_buffers=int(params.get("extra_multichip_buffers", 0)),
                    cross_branch_pdma=bool(params.get("cross_branch_pdma", False)),
                    pdma_tdma_shared_buffer=bool(params.get("pdma_tdma_shared_buffer", False)),
                    layers=int(params.get("layers", 43)),
                ).total_overhead_us
            ),
        )
    if law == "single_cluster_prefix_load":
        return eval_interval(
            m,
            lambda x: (
                plaws.single_cluster_prefix_load_us(
                    x,
                    int(params["total_bytes"]),
                    single_cluster=bool(params.get("single_cluster", False)),
                    layers=int(params.get("layers", 1)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "rowdm_indm_shuffle":
        return eval_interval(
            m,
            lambda x: (
                alaws.rowdm_indm_shuffle_us(
                    x,
                    int(params["width"]),
                    int(params.get("rows", 256)),
                    source=params.get("source", "hbm_tensor"),
                    chunk_bytes=(int(params["chunk_bytes"]) if "chunk_bytes" in params else None),
                    passes=int(params.get("passes", 1)),
                    projections=int(params.get("projections", 1)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).selected_us
            ),
        )
    if law == "sub_live_across_tdma_step":
        return eval_interval(
            m,
            lambda x: (
                alaws.sub_live_across_tdma_us(
                    x,
                    float(params["tdma_fifo_us"]),
                    float(params.get("base_tu_us", 1.21)),
                    sub_live_across_tdma=bool(params.get("sub_live_across_tdma", True)),
                    source_graph_order=bool(params.get("source_graph_order", True)),
                ).step_us
            ),
        )
    if law == "sub_bcast_main_vru":
        return eval_interval(
            m,
            lambda x: (
                alaws.sub_bcast_main_vru_contention_us(
                    x,
                    float(params["isolated_main_us"]),
                    float(params.get("sub_bcast_us", 1.901)),
                    overlap_fraction=float(params.get("overlap_fraction", 1.0)),
                ).contended_main_us
            ),
        )
    if law == "w8a8_small_k_exp":
        return eval_interval(
            m,
            lambda x: (
                alaws.w8a8_small_k_crossover_us(
                    x,
                    int(params["k"]),
                    int(params["n"]),
                    wave=int(params.get("wave", 8)),
                    use_w8a8=bool(params.get("use_w8a8", True)),
                    active_slices=int(params.get("active_slices", 512)),
                ).selected_exp_us
            ),
        )
    if law == "butterfly_compaction":
        return eval_interval(
            m,
            lambda x: (
                alaws.butterfly_compaction_us(
                    x,
                    int(params["rows"]),
                    int(params.get("waves", 1)),
                    mode=params.get("mode", "butterfly"),
                    wave_group=int(params.get("wave_group", 8)),
                    compute_base_us=float(params.get("compute_base_us", 0.0)),
                    fixed_overhead_us=float(params.get("fixed_overhead_us", 0.0)),
                ).compaction_us
            ),
        )
    if law == "hbm_kblocked_alignment":
        return eval_interval(
            m,
            lambda x: (
                allaws.hbm_kblocked_64kib_alignment_us(
                    x,
                    int(params["payload_bytes"]),
                    int(params.get("chunk_stride_bytes", 655_360)),
                    layout=params.get("layout", "kblocked_fp8"),
                    linear_loads=int(params.get("linear_loads", 1)),
                    scale_loads=int(params.get("scale_loads", 0)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).selected_dma_us
            ),
        )
    if law == "dm_cross_pe_tx_wall":
        return eval_interval(
            m,
            lambda x: (
                allaws.dm_cross_pe_tx_wall_us(
                    x,
                    int(params["transfers_per_cluster"]),
                    int(params["bytes_per_transfer"]),
                    direct_bypass=bool(params.get("direct_bypass", False)),
                    quant_overhead_us=float(params.get("quant_overhead_us", 0.0)),
                ).stage_us
            ),
        )
    if law == "burst_store_contract_order_block":
        return eval_interval(
            m,
            lambda x: (
                allaws.burst_store_contract_order_us(
                    x,
                    int(params.get("blocks", 1)),
                    float(params.get("store_us", allaws.BURST_STORE_BLOCK_US)),
                    store_before_contract=bool(params.get("store_before_contract", True)),
                    source_graph_order=bool(params.get("source_graph_order", True)),
                ).exposed_per_block_us
            ),
        )
    if law == "sp2_fp8_allgather_span":
        return eval_interval(
            m,
            lambda x: (
                allaws.sp2_fp8_allgather_rsnorm_us(
                    x,
                    int(params["bf16_payload_bytes"]),
                    int(params.get("rows", 256)),
                    fp8_allgather=bool(params.get("fp8_allgather", True)),
                    separate_scales_ag=bool(params.get("separate_scales_ag", True)),
                    fused_rsnorm=bool(params.get("fused_rsnorm", True)),
                ).scales_ag_us
                if bool(params.get("scales_only", False))
                else allaws.sp2_fp8_allgather_rsnorm_us(
                    x,
                    int(params["bf16_payload_bytes"]),
                    int(params.get("rows", 256)),
                    fp8_allgather=bool(params.get("fp8_allgather", True)),
                    separate_scales_ag=bool(params.get("separate_scales_ag", True)),
                    fused_rsnorm=bool(params.get("fused_rsnorm", True)),
                ).ag_us
            ),
        )
    if law == "dma_gather_affine_floor_span":
        return eval_interval(
            m,
            lambda x: (
                allaws.dma_gather_affine_floor_us(
                    x,
                    int(params["elem_bytes"]),
                    silicon_tile_scale=float(params.get("silicon_tile_scale", 1.0)),
                    main_tile_floor_us=float(params.get("main_tile_floor_us", 0.0)),
                ).tile_wall_us
            ),
        )
    if law == "sub_128b_scatter_cliff_span":
        return eval_interval(
            m,
            lambda x: (
                allaws.sub_128b_scatter_cliff_us(
                    x,
                    int(params["record_bytes"]),
                    base_scatter_cy=float(
                        params.get("base_scatter_cy", allaws.SCATTER_128B_BASE_CY)
                    ),
                ).scatter_us
            ),
        )
    if law == "per_pe_hbm_port_span":
        return eval_interval(
            m,
            lambda x: (
                ptlaws.per_pe_hbm_port_us(
                    x,
                    int(params["total_bytes"]),
                    active_clusters=int(params.get("active_clusters", 2)),
                    active_pes_per_cluster=int(params.get("active_pes_per_cluster", 4)),
                ).latency_us
            ),
        )
    if law == "inter_slice_reduce_linear_span":
        return eval_interval(
            m,
            lambda x: (
                ptlaws.inter_slice_reduce_linear_us(
                    x,
                    int(params["reduced_f32_elements"]),
                    slices=int(params.get("slices", 256)),
                    calls=int(params.get("calls", 1)),
                    unbatched_call_overhead_us=float(params.get("unbatched_call_overhead_us", 0.0)),
                ).reduce_us
            ),
        )
    if law == "indirect_token_gather_cliff_span":
        return eval_interval(
            m,
            lambda x: (
                ptlaws.indirect_token_gather_cliff_us(
                    x,
                    int(params["entry_bytes"]),
                    int(params["entries"]),
                    concurrent_rows=int(params.get("concurrent_rows", 1)),
                    contiguous_block_pool=bool(params.get("contiguous_block_pool", False)),
                ).gather_us
            ),
        )
    if law == "weight_gather_dequant_crossover_span":
        return eval_interval(
            m,
            lambda x: (
                ptlaws.weight_gather_dequant_crossover_us(
                    x,
                    int(params["expanded_projs"]),
                    groups=int(params.get("groups", 1)),
                    gather_bw_gbps=float(
                        params.get("gather_bw_gbps", ptlaws.DEFAULT_GATHER_BW_GBPS)
                    ),
                    restore_us_per_proj=float(
                        params.get("restore_us_per_proj", ptlaws.RESTORE_OUTPACKET8_US)
                    ),
                    placement=params.get("placement", "loop_top"),
                ).net_per_group_us
            ),
        )
    if law == "batched_tu_contraction_span":
        return eval_interval(
            m,
            lambda x: (
                btlaws.batched_tu_contraction_us(
                    x,
                    params["mode"],
                    op_kind=params.get("op_kind", "down_w8a16"),
                    calls=int(params.get("calls", 8)),
                    epilogue_slices=int(params.get("epilogue_slices", 64)),
                ).contraction_us
            ),
        )
    if law == "batched_tu_epilogue_span":
        return eval_interval(
            m,
            lambda x: (
                btlaws.batched_tu_contraction_us(
                    x,
                    params.get("mode", "batched_shared"),
                    epilogue_slices=int(params["epilogue_slices"]),
                ).epilogue_us
            ),
        )
    if law == "inner_pad_burst_span":
        return eval_interval(
            m,
            lambda x: (
                btlaws.inner_pad_burst_cliff_us(
                    x,
                    params["mode"],
                    slices=int(params.get("slices", 128)),
                    bytes_per_slice=int(params.get("bytes_per_slice", 256)),
                    tensors=int(params.get("tensors", 1)),
                    blocks=int(params.get("blocks", 1)),
                ).transfer_us
            ),
        )
    if law == "source_order_barrier_span":
        return eval_interval(
            m,
            lambda x: (
                btlaws.source_order_barrier_us(
                    x,
                    int(params["rows"]),
                    sub_before_main_after_dma=bool(params.get("sub_before_main_after_dma", False)),
                    loop_interior_if_drain=bool(params.get("loop_interior_if_drain", False)),
                ).total_stall_us
            ),
        )
    if law == "pe_slice_occupancy_hbm_span":
        return eval_interval(
            m,
            lambda x: (
                sblaws.pe_slice_occupancy_hbm_us(
                    x,
                    int(params["total_bytes"]),
                    active_clusters=int(params.get("active_clusters", 2)),
                    active_pes_per_cluster=int(params.get("active_pes_per_cluster", 4)),
                    active_slices_per_pe=int(params.get("active_slices_per_pe", 64)),
                ).latency_us
            ),
        )
    if law == "block_paged_gather_span":
        return eval_interval(
            m,
            lambda x: (
                sblaws.block_paged_gather_bw_us(
                    x,
                    int(params["block_bytes"]),
                    int(params["blocks"]),
                    blocks_per_slice=int(params.get("blocks_per_slice", 1)),
                    active_slices=int(params.get("active_slices", 512)),
                    concurrent_rows=int(params.get("concurrent_rows", 64)),
                ).gather_us
            ),
        )
    if law == "vau_vs_tu_span":
        field = {
            "vau": "vau_us",
            "transpose": "dm_transpose_us",
            "tu": "tu_contract_us",
            "store": "store_us",
        }[str(params["metric"])]
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    sblaws.vau_vs_tu_contraction_us(
                        x,
                        vau_fmas=int(params.get("vau_fmas", 51_200)),
                        transpose_chunks=int(params.get("transpose_chunks", 16_384)),
                        store_slices=int(params.get("store_slices", 0)),
                        store_bytes_per_slice=int(params.get("store_bytes_per_slice", 8)),
                        staged_1slice_store=bool(params.get("staged_1slice_store", True)),
                    ),
                    field,
                )
            ),
        )
    if law == "trf_small_operand_attend_span":
        return eval_interval(
            m,
            lambda x: (
                sblaws.trf_small_operand_attend_us(
                    x,
                    int(params["steps"]),
                    small_operand_in_trf=bool(params.get("small_operand_in_trf", True)),
                ).attend_compute_us
            ),
        )
    if law == "packed_gqa_tile_span":
        return eval_interval(
            m,
            lambda x: (
                sblaws.trf_small_operand_attend_us(
                    x,
                    0,
                    packed_gqa_tiles=int(params.get("packed_gqa_tiles", 1)),
                ).packed_gqa_staging_us
            ),
        )
    if law == "tdma_replicated_fanout_span":
        field = str(params.get("metric", "fanout_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    wslaws.tdma_replicated_fanout_us(
                        x,
                        int(params["input_dim"]),
                        int(params["chunk"]),
                        float(params.get("fanout_mib", 0.0)),
                        routing=params.get("routing", "replicated"),
                        fanout_ops=int(params.get("fanout_ops", 1)),
                        passes=int(params.get("passes", 1)),
                        bands=int(params.get("bands", 1)),
                        slab_outer=bool(params.get("slab_outer", False)),
                        xpe_stage_us=float(params.get("xpe_stage_us", 0.0)),
                        conditioning_sites=int(params.get("conditioning_sites", 0)),
                    ),
                    field,
                )
            ),
        )
    if law == "window_sweep_span":
        field = str(params.get("metric", "per_window_wall_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    wslaws.windowed_prefix_and_narrow_sweep_us(
                        x,
                        params["mode"],
                        int(params.get("prefix_windows", 1)),
                        chunk_rows=int(params.get("chunk_rows", 1)),
                    ),
                    field,
                )
            ),
        )
    if law == "shard_c0_envelope_span":
        field = str(params.get("metric", "linear_c0_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    wslaws.shard_reduce_and_c0_envelope_us(
                        x,
                        passes=int(params.get("passes", 1)),
                        shard_elems=int(params.get("shard_elems", 5_120)),
                        elem_bytes=int(params.get("elem_bytes", 2)),
                        fused_shard_reduce=bool(params.get("fused_shard_reduce", True)),
                        calls=int(params.get("calls", 2)),
                        c0_rows=int(params.get("c0_rows", 8)),
                        chunked_k=int(params.get("chunked_k", 192)),
                        epilogue_old_us=float(params.get("epilogue_old_us", 7.65)),
                        epilogue_new_us=float(params.get("epilogue_new_us", 0.78)),
                        shadow_us=float(params.get("shadow_us", 6.7)),
                        epilogue_iters=int(params.get("epilogue_iters", 0)),
                        eliminated_hbm_bytes=int(params.get("eliminated_hbm_bytes", 0)),
                    ),
                    field,
                )
            ),
        )
    if law == "control_drain_scatter_span":
        field = str(params.get("metric", "scatter_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    bslaws.control_drain_contention_scatter_us(
                        x,
                        pdma_uncontested_us=float(params.get("pdma_uncontested_us", 0.0)),
                        pdma_overlaps_tdma=bool(params.get("pdma_overlaps_tdma", False)),
                        bcast_op_us=float(params.get("bcast_op_us", 0.0)),
                        concurrent_dma_us=float(params.get("concurrent_dma_us", 0.0)),
                        scatter_entries=int(params.get("scatter_entries", 0)),
                        scatter_coalesced_128b=bool(params.get("scatter_coalesced_128b", True)),
                        layers=int(params.get("layers", 1)),
                    ),
                    field,
                )
            ),
        )
    if law == "switch_ring_narrow_span":
        return eval_interval(
            m,
            lambda x: (
                bslaws.switch_ring_narrow_gather_us(
                    x,
                    params["mode"],
                    flits=int(params.get("flits", 64)),
                    ring_size=int(params.get("ring_size", 256)),
                    slice1=int(params.get("slice1", 2)),
                    slice0=int(params.get("slice0", 1)),
                    bytes_per_slice=int(params.get("bytes_per_slice", 256)),
                    calls=int(params.get("calls", 1)),
                    bytes_per_cluster=int(params.get("bytes_per_cluster", 524_288)),
                    transpose_in_slice=bool(params.get("transpose_in_slice", False)),
                    entries=int(params.get("entries", 2_048)),
                    burst_bytes=int(params.get("burst_bytes", 32)),
                    groups=int(params.get("groups", 1)),
                    use_dynamic_fp8=bool(params.get("use_dynamic_fp8", False)),
                ).op_us
            ),
        )
    if law == "band_outer_shared_kv_span":
        field = str(params.get("metric", "per_window_wall_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    fulaws.band_outer_and_shared_kv_window_us(
                        x,
                        projections=int(params.get("projections", 0)),
                        bands=int(params.get("bands", 4)),
                        passes=int(params.get("passes", 3)),
                        slab_outer=bool(params.get("slab_outer", False)),
                        stage_via_hbm=bool(params.get("stage_via_hbm", False)),
                        bcast_scale=float(params.get("bcast_scale", 1.0)),
                        kv_mode=params.get("kv_mode", "shared_kv_2phase_trf"),
                        prefix_windows=int(params.get("prefix_windows", 0)),
                        window_scale=float(params.get("window_scale", 1.0)),
                    ),
                    field,
                )
            ),
        )
    if law == "rotary_strip_widening_span":
        field = str(params.get("metric", "raw_strip_overhead_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    fulaws.rotary_strip_widening_us(
                        x,
                        int(params["direct_strips"]),
                        depth_rows=int(params.get("depth_rows", 4)),
                        head_dim=int(params.get("head_dim", 128)),
                        zero_all_spans=bool(params.get("zero_all_spans", True)),
                        inward_short_copy=bool(params.get("inward_short_copy", True)),
                        store_between_rotates=bool(params.get("store_between_rotates", False)),
                        operand_before_norm=bool(params.get("operand_before_norm", False)),
                    ),
                    field,
                )
            ),
        )
    if law == "sink_fusion_task_span":
        field = str(params.get("metric", "standalone_pack_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    fulaws.sink_fusion_and_task_split_us(
                        x,
                        blocks=int(params.get("blocks", 148)),
                        contraction_us=float(params.get("contraction_us", 57.64)),
                        total_tdma_us=float(params.get("total_tdma_us", 8.0)),
                        fused_packed_sink=bool(params.get("fused_packed_sink", True)),
                        standalone_pack_us=float(params.get("standalone_pack_us", 232.7)),
                        task_count=int(params.get("task_count", 1)),
                        dead_branch_retained=bool(params.get("dead_branch_retained", False)),
                        isolated_boundary_task=bool(params.get("isolated_boundary_task", False)),
                    ),
                    field,
                )
            ),
        )
    if law == "ve_stovrf_barrier_span":
        field = str(params.get("metric", "per_block_ve_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    fulaws.ve_stovrf_and_cf_barrier_us(
                        x,
                        int(params.get("blocks", 259)),
                        use_sub_stovrf=bool(params.get("use_sub_stovrf", True)),
                        runtime_if_after_block0=bool(params.get("runtime_if_after_block0", False)),
                        cross_op_mutable_slab=bool(params.get("cross_op_mutable_slab", False)),
                        slab_kib=float(params.get("slab_kib", 196.0)),
                    ),
                    field,
                )
            ),
        )
    if law == "broadcast_sram_write_span":
        field = str(params.get("metric", "broadcast_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    brlaws.hbm_broadcast_sram_write_us(
                        x,
                        int(params["dst_dm_bytes_per_cluster"]),
                        mode=params.get("mode", "hbm_broadcast"),
                        unique_hbm_bytes=int(params.get("unique_hbm_bytes", 1_048_576)),
                        inner_row_bytes=int(params.get("inner_row_bytes", 512)),
                        fanout_slices=int(params.get("fanout_slices", 32)),
                        clusters=int(params.get("clusters", 2)),
                    ),
                    field,
                )
            ),
        )
    if law == "unaligned_store_rmw_span":
        field = str(params.get("metric", "store_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    brlaws.unaligned_hbm_store_rmw_us(
                        x,
                        int(params.get("store_bytes", 0)),
                        int(params.get("slice_run_bytes", 256)),
                        residual_mode=params.get("residual_mode", "none"),
                        use_fp8_weight_lookup=bool(params.get("use_fp8_weight_lookup", True)),
                        weight_bytes=int(params.get("weight_bytes", 0)),
                    ),
                    field,
                )
            ),
        )
    if law == "burst_stos_gather_contention_span":
        field = str(params.get("metric", "stovrf_total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    brlaws.burst_stos_and_gather_contention_us(
                        x,
                        remaining_dram_to_s_us=float(params.get("remaining_dram_to_s_us", 0.0)),
                        store_needs_burst=bool(params.get("store_needs_burst", False)),
                        burst_overlaps_slab=bool(params.get("burst_overlaps_slab", False)),
                        slab_count=int(params.get("slab_count", 1)),
                        gather_dma_us=float(params.get("gather_dma_us", 0.0)),
                        uncontended_stovrf_us=float(params.get("uncontended_stovrf_us", 0.0)),
                        weighted_sum_us=float(params.get("weighted_sum_us", 0.0)),
                        fold_us=float(params.get("fold_us", 0.0)),
                        stovrf_overlaps_gather=bool(params.get("stovrf_overlaps_gather", False)),
                    ),
                    field,
                )
            ),
        )
    if law == "zero_repack_moe_span":
        field = str(params.get("metric", "f_split_penalty_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    mrlaws.zero_repack_moe_and_sync_us(
                        x,
                        routed_layers=int(params.get("routed_layers", 40)),
                        decode_rows=int(params.get("decode_rows", 1280)),
                        k256_waves=int(params.get("k256_waves", 1)),
                        group_mode=params.get("group_mode", "group8_full"),
                        hoist_widen_past_k256=bool(params.get("hoist_widen_past_k256", False)),
                        interleave_gu=bool(params.get("interleave_gu", True)),
                        split_wa_broadcast=bool(params.get("split_wa_broadcast", False)),
                        if_guarded_peer_tail=bool(params.get("if_guarded_peer_tail", False)),
                        hoist_peer_index=bool(params.get("hoist_peer_index", False)),
                        hash_layers=int(params.get("hash_layers", 0)),
                        single_slice_hash_prefix=bool(
                            params.get("single_slice_hash_prefix", False)
                        ),
                        route_hidden_packed=bool(params.get("route_hidden_packed", False)),
                        packed_reload_saving_us_per_layer=float(
                            params.get("packed_reload_saving_us_per_layer", 21.333)
                        ),
                    ),
                    field,
                )
            ),
        )
    if law == "pcie_prologue_compressor_span":
        field = str(params.get("metric", "live_gap_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    mrlaws.pcie_prologue_and_compressor_wave_us(
                        x,
                        hash_layers=int(params.get("hash_layers", 3)),
                        decouple_paired_pcie=bool(params.get("decouple_paired_pcie", False)),
                        has_pcie_wait=bool(params.get("has_pcie_wait", False)),
                        early_shared_in_prologue=bool(
                            params.get("early_shared_in_prologue", False)
                        ),
                        use_ctx_net_delta=bool(params.get("use_ctx_net_delta", False)),
                        hoist_prompt_relay_before_fold=bool(
                            params.get("hoist_prompt_relay_before_fold", False)
                        ),
                        wide_comp_wave1_layers=int(params.get("wide_comp_wave1_layers", 0)),
                        narrow_comp_layers=int(params.get("narrow_comp_layers", 0)),
                        skip_swa_wave1_and_prewiden=bool(
                            params.get("skip_swa_wave1_and_prewiden", False)
                        ),
                    ),
                    field,
                )
            ),
        )
    if law == "switch_ring_bcast":
        field = str(params.get("metric", "selected_group_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    pflaws.switch_ring_broadcast_vs_stos_us(
                        x,
                        int(params.get("payload_bytes", 524_288)),
                        ring_size=int(params.get("ring_size", 256)),
                        packets=int(params.get("packets", 128)),
                        use_custom_broadcast=bool(params.get("use_custom_broadcast", True)),
                        groups_per_layer=float(params.get("groups_per_layer", 1.0)),
                        layers=int(params.get("layers", 1)),
                        base_us=float(params.get("base_us", 0.0)),
                    ),
                    field,
                )
            ),
        )
    if law == "hidden_contraction_gather":
        field = str(params.get("metric", "total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    pflaws.hidden_contraction_and_subburst_gather_us(
                        x,
                        weight_bytes=int(params.get("weight_bytes", 8_388_608)),
                        contraction_us=float(params.get("contraction_us", 4.81)),
                        gather_rows=int(params.get("gather_rows", 64)),
                        row_bytes=int(params.get("row_bytes", 2_048)),
                        prequant_dm_copy_us=float(params.get("prequant_dm_copy_us", 0.0)),
                        scale_gather_rows=int(params.get("scale_gather_rows", 0)),
                        scale_row_bytes=int(params.get("scale_row_bytes", 32)),
                        groups_per_layer=float(params.get("groups_per_layer", 1.0)),
                        base_us=float(params.get("base_us", 0.0)),
                    ),
                    field,
                )
            ),
        )
    if law == "pdma_shared_fifo":
        field = str(params.get("metric", "pdma_half_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    pflaws.pdma_shared_tdma_fifo_us(
                        x,
                        pdma_bytes_per_dir=int(params.get("pdma_bytes_per_dir", 524_288)),
                        preloaded_main_us=float(params.get("preloaded_main_us", 11.22)),
                        post_pdma_tdma_us=float(params.get("post_pdma_tdma_us", 9.82)),
                        half_streamed=bool(params.get("half_streamed", True)),
                        preload_before_pdma=bool(params.get("preload_before_pdma", True)),
                        layers=int(params.get("layers", 1)),
                        base_us=float(params.get("base_us", 0.0)),
                    ),
                    field,
                )
            ),
        )
    if law == "shared_hbm_bcast_tile":
        field = str(params.get("metric", "total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    pflaws.shared_hbm_bcast_and_burst_tile_us(
                        x,
                        metadata_clusters=int(params.get("metadata_clusters", 1)),
                        kept_cols=int(params.get("kept_cols", 128)),
                        dtype_bytes=int(params.get("dtype_bytes", 2)),
                        pass_halves=int(params.get("pass_halves", 4)),
                        quantized_gate_mul=bool(params.get("quantized_gate_mul", False)),
                        base_us=float(params.get("base_us", 0.0)),
                    ),
                    field,
                )
            ),
        )
    if law == "packed_down_slice_merge":
        field = str(params.get("metric", "total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    mblaws.packed_down_and_slice_merge_us(
                        x,
                        dst_dm_bytes_per_cluster=int(
                            params.get("dst_dm_bytes_per_cluster", 8_388_608)
                        ),
                        packed_down=bool(params.get("packed_down", True)),
                        src_parts=int(params.get("src_parts", 32)),
                        dst_parts=int(params.get("dst_parts", 16)),
                        merge_bytes_per_cluster=int(params.get("merge_bytes_per_cluster", 262_144)),
                        inner_bytes=int(params.get("inner_bytes", 256)),
                        rows=int(params.get("rows", 256)),
                        read_parts=int(params.get("read_parts", 32)),
                        base_us=float(params.get("base_us", 0.0)),
                    ),
                    field,
                )
            ),
        )
    if law == "tdma_replica_bcast":
        field = str(params.get("metric", "bcast_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    mblaws.tdma_slice_bcast_replica_us(
                        x,
                        src_hbm_bytes=int(params["src_hbm_bytes"]),
                        dst_dm_bytes_per_cluster=int(params["dst_dm_bytes_per_cluster"]),
                        broadcast_replicas=int(params["broadcast_replicas"]),
                        burst_bytes=int(params.get("burst_bytes", 32_768)),
                    ),
                    field,
                )
            ),
        )
    if law == "index_select_tradeoff":
        field = str(params.get("metric", "wave_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    mblaws.index_select_slice_tradeoff_us(
                        x,
                        active_slices=int(params.get("active_slices", 8)),
                        tokens_per_slice=int(params.get("tokens_per_slice", 512)),
                        rows_per_cluster=int(params.get("rows_per_cluster", 32)),
                        heads=int(params.get("heads", 4)),
                        head_dim=int(params.get("head_dim", 128)),
                        q_src_bytes=int(params.get("q_src_bytes", 32_768)),
                        w_src_bytes=int(params.get("w_src_bytes", 1_024)),
                        waves=int(params.get("waves", 1)),
                    ),
                    field,
                )
            ),
        )
    if law == "supergroup_hybrid_step":
        field = str(params.get("metric", "total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    mblaws.cluster_parallel_supergroup_and_hybrid_step_us(
                        x,
                        block_kind=params.get("block_kind", "rolled_hybrid_step"),
                        rows=int(params.get("rows", 256)),
                        live_rows=int(params["live_rows"]) if "live_rows" in params else None,
                        min_waves=int(params.get("min_waves", 1)),
                        max_waves=int(params.get("max_waves", 1)),
                        active_experts=int(params.get("active_experts", 256)),
                        pair_groups=int(params.get("pair_groups", 16)),
                        monotone_supergroup_guard=bool(
                            params.get("monotone_supergroup_guard", True)
                        ),
                        padding_keys_masked=bool(params.get("padding_keys_masked", True)),
                        balanced_routing=bool(params.get("balanced_routing", True)),
                        recurrence_layers=int(params.get("recurrence_layers", 30)),
                        sparse_attn_layers=int(params.get("sparse_attn_layers", 10)),
                        rolled_step=bool(params.get("rolled_step", True)),
                    ),
                    field,
                )
            ),
        )
    if law == "fp8_dpe_trf":
        field = str(params.get("metric", "total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    drlaws.fp8_dpe_rate_and_trf_bank_us(
                        x,
                        k_slice=int(params.get("k_slice", 64)),
                        rows=int(params.get("rows", 192)),
                        trf_reuse=int(params.get("trf_reuse", 4)),
                        trf_a_kib=float(params.get("trf_a_kib", 24.0)),
                        trf_b_kib=float(params.get("trf_b_kib", 24.0)),
                        land_burst_bytes=int(params.get("land_burst_bytes", 256)),
                        is_down_proj=bool(params.get("is_down_proj", False)),
                        use_pipe_state=bool(params.get("use_pipe_state", True)),
                        groups_per_layer=int(params.get("groups_per_layer", 4)),
                        layers=int(params.get("layers", 40)),
                    ),
                    field,
                )
            ),
        )
    if law == "switch_slice0_hop":
        field = str(params.get("metric", "switch_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    drlaws.switch_slice0_ring_hop_us(
                        x,
                        int(params["payload_bytes"]),
                        slice0=int(params.get("slice0", 1)),
                        groups_per_layer=int(params.get("groups_per_layer", 4)),
                        layers=int(params.get("layers", 1)),
                        base_us=float(params.get("base_us", 0.0)),
                    ),
                    field,
                )
            ),
        )
    if law == "stos_fanout_multicast":
        field = str(params.get("metric", "selected_expert_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    drlaws.stos_fanout_vs_hbm_multicast_us(
                        x,
                        fanout=int(params.get("fanout", 32)),
                        src_slices=int(params.get("src_slices", 32)),
                        live_rows=int(params.get("live_rows", 16)),
                        active_experts=int(params.get("active_experts", 38)),
                        use_hbm_multicast=bool(params.get("use_hbm_multicast", True)),
                        layers=int(params.get("layers", 48)),
                    ),
                    field,
                )
            ),
        )
    if law == "row_group_dup":
        field = str(params.get("metric", "site_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    edlaws.row_group_weight_duplication_us(
                        x,
                        read_row_groups=int(params.get("read_row_groups", 2)),
                        live_rows=int(params.get("live_rows", 1)),
                        layers=int(params.get("layers", 48)),
                        sites_per_layer=int(params.get("sites_per_layer", 2)),
                    ),
                    field,
                )
            ),
        )
    if law == "expert_dispatch_sg":
        field = str(params.get("metric", "per_expert_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    edlaws.single_expert_dispatch_vs_supergroup_us(
                        x,
                        mode=params.get("mode", "single_expert_kept_dm"),
                        active_experts=int(params.get("active_experts", 119)),
                        live_rows=int(params.get("live_rows", 128)),
                        shared_trf_qsa=bool(params.get("shared_trf_qsa", True)),
                        layers=int(params.get("layers", 48)),
                    ),
                    field,
                )
            ),
        )
    if law == "prefix_tier_ep4_skew":
        field = str(params.get("metric", "total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    edlaws.prefix_tier_and_ep4_skew_us(
                        x,
                        sharding=params.get("sharding", "tp4_e8"),
                        regime=params.get("regime", "decode_4d"),
                        ep_placement=params.get("ep_placement", "strided"),
                        e_global=int(params.get("e_global", 64)),
                        standalone_1l_serving=bool(params.get("standalone_1l_serving", True)),
                        dual_switch_pcie=bool(params.get("dual_switch_pcie", True)),
                        layers=int(params.get("layers", 40)),
                    ),
                    field,
                )
            ),
        )
    if law == "tp2_decode_items":
        field = str(params.get("metric", "total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    dslaws.tp2_small_batch_collective_and_items_us(
                        x,
                        workload=params.get("workload", "decode"),
                        live_rows=int(params.get("live_rows", 1)),
                        context_len=int(params.get("context_len", 1_536)),
                        use_1hop_bf16_reduce=bool(params.get("use_1hop_bf16_reduce", True)),
                        use_fused_ar_norm=bool(params.get("use_fused_ar_norm", True)),
                        use_small_rms_norm=bool(params.get("use_small_rms_norm", True)),
                        use_paged_items_lut=bool(params.get("use_paged_items_lut", True)),
                        use_c0_dp_small=bool(params.get("use_c0_dp_small", True)),
                        layers=int(params.get("layers", 40)),
                    ),
                    field,
                )
            ),
        )
    if law == "gather_drain_splitk":
        field = str(params.get("metric", "lse_total_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    dslaws.fixed_schedule_gather_drain_and_splitk_us(
                        x,
                        gather_plus_bias_us=float(params.get("gather_plus_bias_us", 61.41)),
                        qk_softmax_prefix_us=float(params.get("qk_softmax_prefix_us", 20.30)),
                        weighted_sum_us=float(params.get("weighted_sum_us", 12.0)),
                        fold_us=float(params.get("fold_us", 2.0)),
                        sub_stovrf_present=bool(params.get("sub_stovrf_present", False)),
                        defer_load_packed=bool(params.get("defer_load_packed", False)),
                        order_source_graph=bool(params.get("order_source_graph", True)),
                        live_rows=int(params.get("live_rows", 128)),
                        rest_windows=int(params.get("rest_windows", 7)),
                        win_slot=int(params.get("win_slot", 1)),
                        layers=int(params.get("layers", 64)),
                    ),
                    field,
                )
            ),
        )
    if law == "stos_8x_passes2":
        field = str(params.get("metric", "in_dm_linear_us"))
        return eval_interval(
            m,
            lambda x: float(
                getattr(
                    dslaws.broadcast_stos_8x_and_passes2_invariance_us(
                        x,
                        in_dm_mode=params.get("in_dm_mode", "direct_p32"),
                        swiglu_slice_bytes=int(params.get("swiglu_slice_bytes", 4_352)),
                        use_1hop_ar_norm=bool(params.get("use_1hop_ar_norm", True)),
                        passes=int(params.get("passes", 2)),
                        reorder_store_half_before_slab1=bool(
                            params.get("reorder_store_half_before_slab1", False)
                        ),
                        live_rows=int(params.get("live_rows", 1)),
                        layers=int(params.get("layers", 64)),
                    ),
                    field,
                )
            ),
        )
    if law == "pcie_prefix_bcast4":
        return eval_interval(
            m,
            lambda x: pflaws.pcie_prefix_bcast4_us(
                x,
                int(params["payload_bytes"]),
                live_rows=int(params["live_rows"]),
                concurrent_ic_tdma_us=float(params.get("concurrent_ic_tdma_us", 0.0)),
            ),
        )
    if law == "sram_pe_bcast":
        return eval_interval(
            m,
            lambda x: pflaws.sram_pe_bcast_us(
                x, int(params["nbytes"]), src_pes=int(params.get("src_pes", 1))
            ),
        )
    if law == "mcast_ov_dm":
        return eval_interval(
            m,
            lambda x: (
                (int(params["window_bytes"]) * int(params["mcast"]))
                / (attend_shared.MCAST_OV_DM_TBPS * (x.stream_tbps / 1.40) * 1e6)
            ),
        )
    if law == "flash_fixed_base":
        return eval_interval(m, lambda x: eval_fixed_base(x, params))
    if law == "slot_combine_dispatch":
        hb, blks = int(params["hbm_bytes"]), int(params["blocks"])
        st = (
            TimelineStep(
                "slot_combine",
                Engine.DMA,
                0.0,
                (),
                0,
                hb,
                dispatch=DispatchSpec(DispatchKind.SLOT_COMBINE, blocks=blks),
            ),
        )
        return eval_interval(m, lambda x: simulate_timeline(st, x).makespan_us)
    if law == "plan_onesl_dispatch":
        bw = float(params["base_work_us"])
        disp, act = int(params["dispatches"]), int(params["active_slices"])
        hb = int(params.get("hbm_bytes", 0))
        st = (
            TimelineStep(
                "plan_onesl",
                Engine.MAIN,
                0.0,
                (),
                0,
                hb,
                dispatch=DispatchSpec(
                    DispatchKind.PLAN_ONESL,
                    dispatches=disp,
                    active_slices=act,
                    base_work_us=bw,
                ),
            ),
        )
        return eval_interval(m, lambda x: simulate_timeline(st, x).makespan_us)
    if law == "index_select_dispatch":
        w, it, calls = int(params["waves"]), int(params["iters"]), int(params.get("calls", 1))
        st = (
            TimelineStep(
                "index_select",
                Engine.DMA,
                0.0,
                (),
                dispatch=DispatchSpec(DispatchKind.INDEX_SELECT, waves=w, iters=it, calls=calls),
            ),
        )
        return eval_interval(m, lambda x: simulate_timeline(st, x).makespan_us)
    raise AssertionError(f"unknown span law: {law}")


def eval_fixed_base(m: Machine, params: Mapping[str, Any]) -> float:
    """Solve 1-chip non-causal flash attention through the active attend engine."""
    rows, ctx = int(params["rows"]), int(params["ctx"])
    heads, hd = int(params["heads"]), int(params["head_dim"])
    qd = heads * hd
    allow_fb = str(params.get("mode", "fixed_base")) == "fixed_base"
    ts = {
        0: TensorSpec(
            0,
            "q",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": rows, "Heads": heads, "Head": hd}),
            rows * qd * 2,
        ),
        1: TensorSpec(
            1,
            "k",
            Space.HBM,
            "bf16",
            FrozenMapping({"Keys": ctx, "Heads": heads, "Head": hd}),
            ctx * qd * 2,
        ),
        2: TensorSpec(
            2,
            "v",
            Space.HBM,
            "bf16",
            FrozenMapping({"Keys": ctx, "Heads": heads, "Head": hd}),
            ctx * qd * 2,
        ),
        3: TensorSpec(
            3,
            "o",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": rows, "Heads": heads, "Head": hd}),
            rows * qd * 2,
            macs=2 * rows * qd * ctx,
        ),
    }
    op = Op(
        "attend",
        "attend",
        OpRole.ATTEND,
        (0, 1, 2),
        (3,),
        attrs=FrozenMapping(
            {"ctx": ctx, "kv_heads": heads, "head_dim": hd, "allow_fixed_base": allow_fb}
        ),
    )
    prog = Program("flash_1c", (0, 1, 2), (3,), (op,), FrozenMapping(ts), chips_hint=1)
    return solve(prog, SearchSpec(machine=m, chips=1)).lower_bound_us


def eval_window(m: Machine, law: str, params: Mapping[str, Any]) -> Interval:
    if law == "compact_grouped":
        return eval_interval(
            m,
            lambda x: (
                kl.moe_dynamic_routing_us(
                    x,
                    int(params["rows"]),
                    int(params["groups"]),
                    int(params["out_dim"]),
                    per_slice_scatter_bytes=int(params["scatter_bytes"]),
                    tile_k_bytes=int(params["tile_k"]),
                    expert_inner_dim=int(params["inner_dim"]),
                ).total_us
                + kl.grouped_weight_us(
                    x,
                    int(params["wdb0"]),
                    groups=int(params["groups"]),
                    kc=int(params["kc"]),
                    nc=int(params["nc"]),
                    web=float(params["web"]),
                )
            ),
        )
    if law == "attend_p256":
        rows, q_dim, ctx, kv_dim = (
            int(params["rows"]),
            int(params["q_dim"]),
            int(params["ctx"]),
            int(params["kv_dim"]),
        )
        ts = {
            0: TensorSpec(
                0,
                "q",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "Q": q_dim}),
                rows * q_dim * 2,
            ),
            1: TensorSpec(
                1,
                "kv",
                Space.HBM,
                "bf16",
                FrozenMapping({"Rows": rows, "Ctx": ctx, "KV": kv_dim}),
                int(params["kv_bytes"]),
            ),
            2: TensorSpec(
                2,
                "o",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "O": q_dim}),
                rows * q_dim * 2,
            ),
        }
        prog = Program(
            "attend_p256",
            (0, 1),
            (2,),
            (Op("attn", "attend", OpRole.ATTEND, (0, 1), (2,)),),
            FrozenMapping(ts),
        )
        sol = solve(prog, SearchSpec(machine=m))
        ib = prove_interval_bounds(prog, sol, m)
        return Interval(ib.l_phys_us, ib.u_phys_us)
    if law == "recurrent_decode":
        b, v, k, d = (
            int(params["batch"]),
            int(params["v_heads"]),
            int(params["k_dim"]),
            int(params["d_dim"]),
        )
        ts = {
            0: TensorSpec(
                0, "q", Space.DM, "bf16", FrozenMapping({"Rows": b, "H": 1024}), b * 1024 * 2
            ),
            1: TensorSpec(
                1,
                "state",
                Space.HBM,
                "bf16",
                FrozenMapping({"B": b, "V": v, "K": k, "D": d}),
                b * v * k * d * 2,
            ),
            2: TensorSpec(
                2, "o", Space.DM, "bf16", FrozenMapping({"Rows": b, "H": 1024}), b * 1024 * 2
            ),
        }
        prog = Program(
            f"recurrent_b{b}",
            (0, 1),
            (2,),
            (Op("rec", "gdn_decode", OpRole.WY, (0, 1), (2,)),),
            FrozenMapping(ts),
        )
        sol = solve(prog, SearchSpec(machine=m))
        ib = prove_interval_bounds(prog, sol, m)
        return Interval(ib.l_phys_us, ib.u_phys_us)
    if law == "wy_chunk":
        return eval_interval(
            m,
            lambda x: laws.wy_chunk_recurrence(
                x,
                int(params["seq_len"]),
                int(params["heads"]),
                head_dim=int(params["head_dim"]),
                chunk_size=int(params["chunk_size"]),
            ),
        )
    if law == "fp8_mlp":
        return eval_interval(
            m,
            lambda x: kl.fp8_mlp_us(
                x,
                int(params["rows"]),
                int(params["hidden"]),
                int(params["inter"]),
                gu_bytes=int(params["gu_bytes"]),
                dn_bytes=int(params["dn_bytes"]),
                gu_panels=int(params["gu_panels"]),
                dn_panels=int(params["dn_panels"]),
            ),
        )
    if law == "indirect_dma":
        return eval_interval(
            m,
            lambda x: (
                laws.indirect_dma_floor_overhead(
                    x,
                    int(params["gather_bytes"]),
                    int(params["scatter_bytes"]),
                    gather_repl=int(params["gather_repl"]),
                    random_512b_paged=bool(params.get("random_512b_paged", False)),
                ).indirect_us
            ),
        )
    if law == "small_moe":
        return eval_interval(m, lambda x: eval_moe(x, params).total_us)
    if law == "row_tile_floor":
        rf = tl.RowTileFloor(
            rows=int(params["rows"]),
            chips=int(params.get("chips", 4)),
            tile_rows=int(params.get("tile_rows", 64)),
            base_tiles_per_chip=int(params.get("base_tiles_per_chip", 5)),
            base_us=float(params.get("base_us", 81_550.0)),
            half_tile_us=float(params.get("half_tile_us", 6_710.0)),
            full_tile_us=float(params.get("full_tile_us", 10_240.0)),
            pass_threshold_rows=int(params.get("pass_threshold_rows", 384)),
            extra_pass_us=float(params.get("extra_pass_us", 0.0)),
            cliff_penalty_us=float(params.get("cliff_penalty_us", 0.0)),
        )
        return eval_interval(m, rf.cost)
    if law == "paged_decode_window":
        return eval_interval(
            m,
            lambda x: (
                float(params["other_us"]) * (1.005 / x.gather_tbps)
                + int(params["attn_layers"])
                * laws.paged_kv_gather(
                    x,
                    int(params["kv_bytes"]),
                    int(params["kv_pages"]),
                    block_paged=bool(params.get("block_paged", True)),
                )
            ),
        )
    if law == "microbatch_branch_barrier":
        return eval_interval(
            m,
            lambda x: (
                stlaws.microbatch_branch_barrier_cost(
                    x,
                    float(params.get("in_flight_pdma_us", 0.0)),
                    order_mode="source"
                    if str(params.get("order_mode", "source")) == "source"
                    else "dag",
                    runtime_branch_guarded=bool(params.get("runtime_branch_guarded", True)),
                    microbatch_factor=int(params.get("microbatch_factor", 1)),
                    extra_weight_reload_us=float(params.get("extra_weight_reload_us", 0.0)),
                    bounce_ops=int(params.get("bounce_ops", 0)),
                    branch_guard_pairs=int(params.get("branch_guard_pairs", 0)),
                    overlap_work_us=float(params.get("overlap_work_us", 0.0)),
                    prefix_credit_us=float(params.get("prefix_credit_us", 0.0)),
                    layers=int(params.get("layers", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "rolled_chunk_prefix":
        return eval_interval(
            m,
            lambda x: (
                stlaws.rolled_chunk_prefix_cost(
                    x,
                    int(params["live_rows"]),
                    compute_tiles=int(params.get("compute_tiles", 1)),
                    tdma_iters=int(params.get("tdma_iters", 1)),
                    static_tdma_iters=int(params.get("static_tdma_iters", 1)),
                    rolled_prefix_ops=int(params.get("rolled_prefix_ops", 0)),
                    dm_store_barrier=bool(params.get("dm_store_barrier", False)),
                    layers=int(params.get("layers", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "dm_cast_pass":
        return eval_interval(
            m,
            lambda x: (
                laws.dm_cast_pass_us(
                    x,
                    int(params["rows"]),
                    int(params["cols"]),
                    fused_epilogue=bool(params.get("fused_epilogue", False)),
                    min_prefix_rows=int(params.get("min_prefix_rows", 128)),
                    sites=int(params.get("sites", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "hbm_leaf_chain_source_order":
        return eval_interval(
            m,
            lambda x: laws.hbm_leaf_chain(
                x,
                int(params["rows"]),
                int(params["width"]),
                params["linears"],
                norms=int(params.get("norms", 0)),
                gated=int(params.get("gated_pointwise", 0)),
            ),
        )
    if law == "rlir_static_loop_and_strided_store":
        passes = sum(int(t) for t in params["static_loop_trips"])
        b_pass = int(params["strided_store_bytes_per_pass"])
        burst_b = int(params["strided_store_burst_bytes"])
        chips = int(params.get("chips", 4))
        rows, width = int(params["rows"]), int(params["width"])
        lins = ((width, 6144), (6144, width), (width, width // 2), (width // 4, width))

        def block_fn(x: Machine) -> float:
            comp = laws.hbm_leaf_chain(x, rows, width, lins, norms=1, gated=1)
            st = passes * laws.strided_sram_to_dram_store(x, b_pass, burst_b, 128)
            coll = passes * (
                laws.gather(x, b_pass)
                + 2.0 * x.multi_chip_sync_us
                + x.multi_chip_once_us
                + x.slice_tile_copy_us
            )
            cross = laws.pcie_pair(x, b_pass * chips) + x.multi_chip_once_us
            return comp + st + coll + cross

        return eval_interval(m, block_fn)
    if law == "hbm_leaf_chain_plus_wide_collectives":
        return eval_interval(m, lambda x: _eval_wide_collective_block(x, params))
    if law == "rolled_loop_parity_penalty":
        return eval_interval(
            m,
            lambda x: stlaws.rolled_loop_parity_penalty_us(
                x,
                int(params["rolled_trips"]),
                int(params["unroll_factor"]),
                float(params["tail_dma_collision_us"]),
                units=int(params.get("units", 1)),
                extra_unit_stall_us=float(params.get("extra_unit_stall_us", 0.0)),
                base_us=float(params.get("base_us", 0.0)),
            ),
        )
    if law == "slab_prefetch_hol_stall":
        return eval_interval(
            m,
            lambda x: fl.slab_prefetch_hol_stall_us(
                x,
                float(params["prefetch_dma_us"]),
                int(params["chunks"]),
                float(params["block_input_dma_us"]),
                float(params["block_store_dma_us"]),
                float(params["contraction_us"]),
                int(params["interior_passes"]),
                base_us=float(params.get("base_us", 0.0)),
            ),
        )
    if law == "decoder_contraction_block":
        return eval_interval(m, lambda x: _eval_decoder_contraction_block(x, params))
    if law == "contiguous_dma_ve_chain":
        return eval_interval(m, lambda x: _eval_contiguous_dma_ve_chain(x, params))
    if law == "fp8_packets_burstdm_overlap_block":
        return eval_interval(m, lambda x: _eval_fp8_packets_overlap_block(x, params))
    if law == "cluster_prefix_lockstep":
        return eval_interval(m, lambda x: _eval_cluster_prefix_lockstep(x, params))
    if law == "grouped_bcast2c_layer_window":
        return eval_interval(m, lambda x: _eval_grouped_bcast2c_layer_window(x, params))
    if law == "hybrid_dynamic_dispatch_window":
        return eval_interval(m, lambda x: _eval_hybrid_dynamic_dispatch_window(x, params))
    if law == "attn_tiled_gather_drain_window":
        return eval_interval(m, lambda x: _eval_attn_tiled_gather_drain_window(x, params))
    if law == "tp2_skeleton_burstdm_rs_ag":
        return eval_interval(m, lambda x: _eval_tp2_skeleton_burstdm_rs_ag(x, params))
    if law == "stacked_moe_active_window":
        return eval_interval(m, lambda x: _eval_stacked_moe_active_window(x, params))
    if law == "w8a8_rowtile_9op_block":
        return eval_interval(m, lambda x: _eval_w8a8_rowtile_9op_block(x, params))
    if law == "inline_prefix_gather":
        return eval_interval(
            m,
            lambda x: (
                slaws.inline_prefix_gather_us(
                    x,
                    listed_gathers=int(params.get("listed_gathers", 0)),
                    inline_gathers=int(params.get("inline_gathers", 0)),
                    entries_per_pe=int(params.get("entries_per_pe", 32)),
                    critical_path_us=float(params.get("critical_path_us", 0.0)),
                    aux_base_us=float(params.get("aux_base_us", 0.0)),
                ).wall_us
            ),
        )
    if law == "sparse_loop_hybrid_window":
        return eval_interval(m, lambda x: _eval_sparse_loop_hybrid_window(x, params))
    if law == "w8a8_core_burstdm_vs_slicedm_block":
        return eval_interval(m, lambda x: _eval_w8a8_core_burstdm_vs_slicedm_block(x, params))
    if law == "chunk_wy_recurrence_layer":
        return eval_interval(
            m,
            lambda x: (
                claws.chunk_wy_recurrence_us(
                    x,
                    int(params["chunks"]),
                    int(params.get("chunk_len", 32)),
                    k_heads=int(params.get("k_heads", 8)),
                    groups=int(params.get("groups", 3)),
                    dk=int(params.get("dk", 128)),
                    dv=int(params.get("dv", 128)),
                    hbm_multicast=bool(params.get("hbm_multicast", True)),
                    layer_base_us=float(params.get("layer_base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "windowed_gqa_layer":
        return eval_interval(
            m,
            lambda x: (
                claws.windowed_gqa_head_slice_us(
                    x,
                    int(params["kv_heads"]),
                    int(params["groups"]),
                    int(params["head_dim"]),
                    int(params["passes"]),
                    live_windows=int(params.get("live_windows", 1)),
                    static_windows=int(params.get("static_windows", 4)),
                    layer_base_us=float(params.get("layer_base_us", 0.0)),
                ).live_total_us
            ),
        )
    if law == "wave_offsets_moe_window":
        return eval_interval(
            m,
            lambda x: (
                slaws.wave_offsets_extract_us(
                    x,
                    int(params["waves"]),
                    active_experts=int(params.get("active_experts", 256)),
                    per_expert_us=float(params.get("per_expert_us", 5.15)),
                    wave_compaction_us=float(params.get("wave_compaction_us", 66.3)),
                    fixed_base_us=float(params.get("fixed_base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "gqa_packed_head_slots_window":
        return eval_interval(
            m,
            lambda x: (
                swlaws.gqa_packed_head_slots_us(
                    x,
                    int(params["kv_heads"]),
                    int(params["groups"]),
                    int(params["head_dim"]),
                    int(params["unpacked_passes"]),
                    pack_factor=int(params.get("pack_factor", 1)),
                    double_buffer=bool(params.get("double_buffer", False)),
                    layer_base_us=float(params.get("layer_base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "intertranspose_window":
        mode = str(params.get("mode", "inter"))
        fused = "bf16_cast" if params.get("fused_op") == "bf16_cast" else "silu"
        return eval_interval(
            m,
            lambda x: (
                swlaws.intertranspose_vs_tdma_us(
                    x,
                    int(params["slice_bytes"]),
                    int(params.get("slice1", 16)),
                    fused_op=fused,
                    occurrences=int(params.get("occurrences", 9)),
                    base_us=float(params.get("base_us", 0.0)),
                ).tdma_total_us
                if mode == "tdma"
                else swlaws.intertranspose_vs_tdma_us(
                    x,
                    int(params["slice_bytes"]),
                    int(params.get("slice1", 16)),
                    fused_op=fused,
                    occurrences=int(params.get("occurrences", 9)),
                    base_us=float(params.get("base_us", 0.0)),
                ).inter_total_us
            ),
        )
    if law == "per_cluster_prefix_window":
        return eval_interval(
            m,
            lambda x: (
                slaws.per_cluster_prefix_ceiling_us(
                    x,
                    total_lockstep_us=float(params["total_lockstep_us"]),
                    main_bound_inter_skew_us=float(params["main_bound_inter_skew_us"]),
                    dram_reuse_scatter_barriers=int(params.get("dram_reuse_scatter_barriers", 8)),
                    per_cluster_enabled=bool(params.get("per_cluster_enabled", True)),
                    prologue_drain_us=float(params.get("prologue_drain_us", 0.0)),
                    layers=int(params.get("layers", 40)),
                    baseline_total_us=float(params.get("baseline_total_us", 0.0)),
                ).total_us
            ),
        )
    if law == "hybrid_batch_layer":
        return eval_interval(
            m,
            lambda x: (
                hlaws.hybrid_batch_layer_us(
                    x,
                    int(params["live_rows"]),
                    w8a8=bool(params.get("w8a8", True)),
                    k_grouped=bool(params.get("k_grouped", True)),
                    burst_parts=int(params.get("burst_parts", 4)),
                    prefix_sliced=bool(params.get("prefix_sliced", True)),
                ).total_us
            ),
        )
    if law == "pipelined_set_widening":
        return eval_interval(
            m,
            lambda x: (
                swlaws.pipelined_set_widening_us(
                    x,
                    params["mode"],
                    layers=int(params.get("layers", 22)),
                    sets_executed=int(params.get("sets_executed", 3)),
                    straggler_tail_tiles=int(params.get("straggler_tail_tiles", 0)),
                    hoist_branch_syncs=bool(params.get("hoist_branch_syncs", False)),
                    base_step_us=float(params.get("base_step_us", 144_031.0)),
                ).total_us
            ),
        )
    if law == "dm_noc_timeout_total":
        return eval_interval(
            m,
            lambda x: (
                plaws.dm_noc_timeout_us(
                    x,
                    int(params["main_dmn_util_pct"]),
                    int(params["sub_dmn_util_pct"]),
                    float(params.get("sub_us", 0.70)),
                    sram_dma_in_flight=bool(params.get("sram_dma_in_flight", True)),
                    inner_stride_bytes=int(params.get("inner_stride_bytes", 0)),
                    trips=int(params.get("trips", 105)),
                    base_total_us=float(params.get("base_total_us", 4637.0)),
                    step0_after_branch=bool(params.get("step0_after_branch", False)),
                ).total_us
            ),
        )
    if law == "slab_quarter_pacing":
        return eval_interval(
            m,
            lambda x: (
                plaws.slab_quarter_pacing_us(
                    x,
                    int(params["passes"]),
                    int(params["slab_kib"]),
                    float(params["contraction_us"]),
                    quarter0_on_block0=bool(params.get("quarter0_on_block0", False)),
                ).total_us
            ),
        )
    if law == "ve_epilogue_order":
        return eval_interval(
            m,
            lambda x: (
                plaws.ve_epilogue_order_us(
                    x,
                    int(params["blocks"]),
                    float(params["contraction_us"]),
                    float(params["ve_sink_us"]),
                    fused=bool(params.get("fused", True)),
                    sink_before_fill=bool(params.get("sink_before_fill", False)),
                    prefetch_blocks=int(params.get("prefetch_blocks", 24)),
                ).total_us
            ),
        )
    if law == "pdma_split_pipeline":
        return eval_interval(
            m,
            lambda x: (
                plaws.pdma_split_pipeline_us(
                    x,
                    int(params["pdma_transfers"]),
                    baseline_transfers=int(params.get("baseline_transfers", 1)),
                    extra_multichip_buffers=int(params.get("extra_multichip_buffers", 0)),
                    cross_branch_pdma=bool(params.get("cross_branch_pdma", False)),
                    pdma_tdma_shared_buffer=bool(params.get("pdma_tdma_shared_buffer", False)),
                    layers=int(params.get("layers", 43)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "single_cluster_prefix_load":
        return eval_interval(
            m,
            lambda x: (
                plaws.single_cluster_prefix_load_us(
                    x,
                    int(params["total_bytes"]),
                    single_cluster=bool(params.get("single_cluster", False)),
                    layers=int(params.get("layers", 43)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "ring_tail_prefix":
        return eval_interval(
            m,
            lambda x: (
                plaws.ring_tail_prefix_us(
                    x,
                    params["mode"],
                    ring_depth=int(params.get("ring_depth", 3)),
                    layers=int(params.get("layers", 43)),
                    base_step_us=float(params.get("base_step_us", 99_545.0)),
                ).total_us
            ),
        )
    if law == "rowdm_indm_shuffle":
        return eval_interval(
            m,
            lambda x: (
                alaws.rowdm_indm_shuffle_us(
                    x,
                    int(params["width"]),
                    int(params.get("rows", 256)),
                    source=params.get("source", "hbm_tensor"),
                    chunk_bytes=(int(params["chunk_bytes"]) if "chunk_bytes" in params else None),
                    passes=int(params.get("passes", 1)),
                    projections=int(params.get("projections", 1)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "butterfly_compaction":
        return eval_interval(
            m,
            lambda x: (
                alaws.butterfly_compaction_us(
                    x,
                    int(params["rows"]),
                    int(params.get("waves", 1)),
                    mode=params.get("mode", "butterfly"),
                    wave_group=int(params.get("wave_group", 8)),
                    compute_base_us=float(params.get("compute_base_us", 0.0)),
                    fixed_overhead_us=float(params.get("fixed_overhead_us", 0.0)),
                ).total_us
            ),
        )
    if law == "w8a8_small_k_crossover":
        return eval_interval(
            m,
            lambda x: (
                alaws.w8a8_small_k_crossover_us(
                    x,
                    int(params["k"]),
                    int(params["n"]),
                    wave=int(params.get("wave", 8)),
                    use_w8a8=bool(params.get("use_w8a8", True)),
                    quant_spread_per_grp_us=float(
                        params.get("quant_spread_per_grp_us", alaws.MID_QUANT_SPREAD_GRP_US)
                    ),
                    quant_overlap_us=float(params.get("quant_overlap_us", 0.0)),
                    groups=int(params.get("groups", 32)),
                    active_slices=int(params.get("active_slices", 512)),
                    base_window_us=float(params.get("base_window_us", 0.0)),
                ).total_us
            ),
        )
    if law == "split_phase_cluster_sync":
        return eval_interval(
            m,
            lambda x: (
                alaws.split_phase_cluster_sync_us(
                    x,
                    float(params["skew_cluster_us"]),
                    float(params["separation_work_us"]),
                    barriers_per_layer=int(params.get("barriers_per_layer", 8)),
                    sync_present=bool(params.get("sync_present", True)),
                    tail_stall_per_layer_us=float(params.get("tail_stall_per_layer_us", 0.0)),
                    layers=int(params.get("layers", 40)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "hbm_kblocked_alignment":
        return eval_interval(
            m,
            lambda x: (
                allaws.hbm_kblocked_64kib_alignment_us(
                    x,
                    int(params["payload_bytes"]),
                    int(params.get("chunk_stride_bytes", 655_360)),
                    layout=params.get("layout", "kblocked_fp8"),
                    linear_loads=int(params.get("linear_loads", 1)),
                    scale_loads=int(params.get("scale_loads", 0)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "dm_cross_pe_tx_wall":
        return eval_interval(
            m,
            lambda x: (
                allaws.dm_cross_pe_tx_wall_us(
                    x,
                    int(params["transfers_per_cluster"]),
                    int(params["bytes_per_transfer"]),
                    direct_bypass=bool(params.get("direct_bypass", False)),
                    quant_overhead_us=float(params.get("quant_overhead_us", 0.0)),
                    tiles=int(params.get("tiles", 1)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "rolled_trf_db_w8a8":
        return eval_interval(
            m,
            lambda x: (
                allaws.rolled_trf_db_w8a8_us(
                    x,
                    int(params["passes"]),
                    int(params["blocks"]),
                    unrolled_trf_db=bool(params.get("unrolled_trf_db", True)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "sub_128b_scatter_cliff":
        return eval_interval(
            m,
            lambda x: (
                allaws.sub_128b_scatter_cliff_us(
                    x,
                    int(params["record_bytes"]),
                    base_scatter_cy=float(
                        params.get("base_scatter_cy", allaws.SCATTER_128B_BASE_CY)
                    ),
                    exposed_gather_save_us=float(params.get("exposed_gather_save_us", 0.0)),
                    scatters_per_layer=int(params.get("scatters_per_layer", 1)),
                    layers=int(params.get("layers", 1)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "weight_gather_dequant_crossover":
        return eval_interval(
            m,
            lambda x: (
                ptlaws.weight_gather_dequant_crossover_us(
                    x,
                    int(params["expanded_projs"]),
                    groups=int(params.get("groups", 1)),
                    gather_bw_gbps=float(
                        params.get("gather_bw_gbps", ptlaws.DEFAULT_GATHER_BW_GBPS)
                    ),
                    restore_us_per_proj=float(
                        params.get("restore_us_per_proj", ptlaws.RESTORE_OUTPACKET8_US)
                    ),
                    placement=params.get("placement", "loop_top"),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "chunk_wy_recurrence":
        return eval_interval(
            m,
            lambda x: (
                ptlaws.chunk_wy_recurrence_us(
                    x,
                    int(params["live_rows"]),
                    include_chunk_wy=bool(params.get("include_chunk_wy", True)),
                    chunks=int(params.get("chunks", 1)),
                    chunk_len=int(params.get("chunk_len", 128)),
                    batched_coeff=bool(params.get("batched_coeff", True)),
                    dual_cluster_w8a8=bool(params.get("dual_cluster_w8a8", True)),
                    dm_live_prefix=bool(params.get("dm_live_prefix", True)),
                    indirect_entry_bytes=int(params.get("indirect_entry_bytes", 0)),
                    indirect_entries=int(params.get("indirect_entries", 0)),
                    aux_sparse_us=float(params.get("aux_sparse_us", 0.0)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "indirect_token_gather_cliff":
        return eval_interval(
            m,
            lambda x: (
                ptlaws.indirect_token_gather_cliff_us(
                    x,
                    int(params["entry_bytes"]),
                    int(params["entries"]),
                    concurrent_rows=int(params.get("concurrent_rows", 1)),
                    contiguous_block_pool=bool(params.get("contiguous_block_pool", False)),
                    aux_sparse_us=float(params.get("aux_sparse_us", 0.0)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "batched_tu_contraction":
        return eval_interval(
            m,
            lambda x: (
                btlaws.batched_tu_contraction_us(
                    x,
                    params["mode"],
                    op_kind=params.get("op_kind", "down_w8a16"),
                    calls=int(params.get("calls", 8)),
                    groups=int(params.get("groups", 1)),
                    epilogue_slices=int(params.get("epilogue_slices", 64)),
                    quantize_overlapped=bool(params.get("quantize_overlapped", True)),
                    per_group_us=float(params.get("per_group_us", 0.0)),
                    rows=int(params.get("rows", 256)),
                    expert_switches=int(params.get("expert_switches", 0)),
                    include_gather_scatter=bool(params.get("include_gather_scatter", False)),
                    base_prefix_us=float(params.get("base_prefix_us", 0.0)),
                ).total_us
            ),
        )
    if law == "inner_pad_burst":
        return eval_interval(
            m,
            lambda x: (
                btlaws.inner_pad_burst_cliff_us(
                    x,
                    params["mode"],
                    slices=int(params.get("slices", 128)),
                    bytes_per_slice=int(params.get("bytes_per_slice", 256)),
                    tensors=int(params.get("tensors", 1)),
                    blocks=int(params.get("blocks", 1)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "feature_gate_codesize":
        return eval_interval(
            m,
            lambda x: (
                btlaws.feature_gate_and_macro_codesize_us(
                    x,
                    float(params["base_step_us"]),
                    cfg_gate_enabled=bool(params.get("cfg_gate_enabled", True)),
                    profile_overhead_us=float(params.get("profile_overhead_us", 0.0)),
                    gated_opt_savings_us=float(params.get("gated_opt_savings_us", 0.0)),
                ).effective_step_us
            ),
        )
    if law == "block_paged_gather_bw":
        return eval_interval(
            m,
            lambda x: (
                sblaws.block_paged_gather_bw_us(
                    x,
                    int(params["block_bytes"]),
                    int(params["blocks"]),
                    blocks_per_slice=int(params.get("blocks_per_slice", 1)),
                    active_slices=int(params.get("active_slices", 512)),
                    concurrent_rows=int(params.get("concurrent_rows", 64)),
                    aux_compute_us=float(params.get("aux_compute_us", 0.0)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "vau_vs_tu_contraction":
        return eval_interval(
            m,
            lambda x: (
                sblaws.vau_vs_tu_contraction_us(
                    x,
                    use_tu_contract=bool(params.get("use_tu_contract", True)),
                    vau_fmas=int(params.get("vau_fmas", 51_200)),
                    transpose_chunks=int(params.get("transpose_chunks", 16_384)),
                    sites=int(params.get("sites", 1)),
                    store_slices=int(params.get("store_slices", 0)),
                    store_bytes_per_slice=int(params.get("store_bytes_per_slice", 8)),
                    staged_1slice_store=bool(params.get("staged_1slice_store", True)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "trf_small_operand_attend":
        return eval_interval(
            m,
            lambda x: (
                sblaws.trf_small_operand_attend_us(
                    x,
                    int(params["steps"]),
                    small_operand_in_trf=bool(params.get("small_operand_in_trf", True)),
                    kv_gather_bytes=int(params.get("kv_gather_bytes", 0)),
                    kv_gather_blocks=int(params.get("kv_gather_blocks", 0)),
                    active_slices=int(params.get("active_slices", 512)),
                    packed_gqa_tiles=int(params.get("packed_gqa_tiles", 0)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "fused_shard_reduce_crossover":
        return eval_interval(
            m,
            lambda x: (
                sblaws.fused_shard_reduce_crossover_us(
                    x,
                    fused_shard_reduce=bool(params.get("fused_shard_reduce", True)),
                    passes=int(params.get("passes", 1)),
                    chunk_elems=int(params.get("chunk_elems", 128)),
                    calls=int(params.get("calls", 2)),
                    layers=int(params.get("layers", 1)),
                    continuous_streams=bool(params.get("continuous_streams", False)),
                    live_rows=int(params.get("live_rows", 1)),
                    aux_saved_us=float(params.get("aux_saved_us", 0.0)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "tdma_replicated_fanout":
        return eval_interval(
            m,
            lambda x: (
                wslaws.tdma_replicated_fanout_us(
                    x,
                    int(params["input_dim"]),
                    int(params["chunk"]),
                    float(params.get("fanout_mib", 0.0)),
                    routing=params.get("routing", "replicated"),
                    fanout_ops=int(params.get("fanout_ops", 1)),
                    passes=int(params.get("passes", 1)),
                    bands=int(params.get("bands", 1)),
                    slab_outer=bool(params.get("slab_outer", False)),
                    xpe_stage_us=float(params.get("xpe_stage_us", 0.0)),
                    conditioning_sites=int(params.get("conditioning_sites", 0)),
                    base_block_us=float(params.get("base_block_us", 0.0)),
                ).total_us
            ),
        )
    if law == "window_sweep":
        return eval_interval(
            m,
            lambda x: (
                wslaws.windowed_prefix_and_narrow_sweep_us(
                    x,
                    params["mode"],
                    int(params["prefix_windows"]),
                    chunk_rows=int(params.get("chunk_rows", 1)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "shard_c0_envelope":
        return eval_interval(
            m,
            lambda x: (
                wslaws.shard_reduce_and_c0_envelope_us(
                    x,
                    passes=int(params.get("passes", 1)),
                    shard_elems=int(params.get("shard_elems", 5_120)),
                    elem_bytes=int(params.get("elem_bytes", 2)),
                    fused_shard_reduce=bool(params.get("fused_shard_reduce", True)),
                    calls=int(params.get("calls", 2)),
                    c0_rows=int(params.get("c0_rows", 8)),
                    chunked_k=int(params.get("chunked_k", 192)),
                    epilogue_old_us=float(params.get("epilogue_old_us", 7.65)),
                    epilogue_new_us=float(params.get("epilogue_new_us", 0.78)),
                    shadow_us=float(params.get("shadow_us", 6.7)),
                    epilogue_iters=int(params.get("epilogue_iters", 0)),
                    eliminated_hbm_bytes=int(params.get("eliminated_hbm_bytes", 0)),
                    adaptive_c0=bool(params.get("adaptive_c0", True)),
                    layers=int(params.get("layers", 1)),
                    live_rows=int(params.get("live_rows", 1)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "branch_exclusive_kv":
        return eval_interval(
            m,
            lambda x: (
                bslaws.branch_exclusive_and_shared_kv_us(
                    x,
                    float(params["taken_arm_us"]),
                    float(params.get("untaken_arm_us", 0.0)),
                    policy=params.get("policy", "taken_only"),
                    rows=int(params.get("rows", 256)),
                    owned_to_dm=bool(params.get("owned_to_dm", True)),
                    base_layer_us=float(params.get("base_layer_us", 0.0)),
                ).total_us
            ),
        )
    if law == "linear_scatter_seam":
        return eval_interval(
            m,
            lambda x: (
                bslaws.linear_scatter_overlap_seam_us(
                    x,
                    float(params["main_half0_us"]),
                    float(params["main_half1_us"]),
                    float(params["rs_half0_us"]),
                    float(params["rs_half1_us"]),
                    rendezvous_us=float(params.get("rendezvous_us", 1.5)),
                    split_2half=bool(params.get("split_2half", True)),
                    preloaded_half1_slabs=bool(params.get("preloaded_half1_slabs", True)),
                    post_send_slabs=int(params.get("post_send_slabs", 0)),
                    layers=int(params.get("layers", 1)),
                    rows=int(params.get("rows", 256)),
                    fused_interlayer_seam=bool(params.get("fused_interlayer_seam", False)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "control_drain_scatter":
        return eval_interval(
            m,
            lambda x: (
                bslaws.control_drain_contention_scatter_us(
                    x,
                    main_before_dma_if=bool(params.get("main_before_dma_if", False)),
                    main_op_us=float(params.get("main_op_us", 0.0)),
                    if_dma_us=float(params.get("if_dma_us", 33.0)),
                    if_main_us=float(params.get("if_main_us", 0.0)),
                    inflight_before_cf_entry=bool(params.get("inflight_before_cf_entry", False)),
                    inflight_drain_us=float(params.get("inflight_drain_us", 0.0)),
                    pdma_uncontested_us=float(params.get("pdma_uncontested_us", 0.0)),
                    pdma_overlaps_tdma=bool(params.get("pdma_overlaps_tdma", False)),
                    bcast_op_us=float(params.get("bcast_op_us", 0.0)),
                    concurrent_dma_us=float(params.get("concurrent_dma_us", 0.0)),
                    scatter_entries=int(params.get("scatter_entries", 0)),
                    scatter_coalesced_128b=bool(params.get("scatter_coalesced_128b", True)),
                    layers=int(params.get("layers", 1)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ).total_us
            ),
        )
    if law == "switch_ring_narrow":
        return eval_interval(
            m,
            lambda x: (
                bslaws.switch_ring_narrow_gather_us(
                    x,
                    params["mode"],
                    flits=int(params.get("flits", 64)),
                    ring_size=int(params.get("ring_size", 256)),
                    slice1=int(params.get("slice1", 2)),
                    slice0=int(params.get("slice0", 1)),
                    bytes_per_slice=int(params.get("bytes_per_slice", 256)),
                    calls=int(params.get("calls", 1)),
                    bytes_per_cluster=int(params.get("bytes_per_cluster", 524_288)),
                    transpose_in_slice=bool(params.get("transpose_in_slice", False)),
                    entries=int(params.get("entries", 2_048)),
                    burst_bytes=int(params.get("burst_bytes", 32)),
                    groups=int(params.get("groups", 1)),
                    use_dynamic_fp8=bool(params.get("use_dynamic_fp8", False)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "band_outer_shared_kv":
        return eval_interval(
            m,
            lambda x: (
                fulaws.band_outer_and_shared_kv_window_us(
                    x,
                    projections=int(params.get("projections", 0)),
                    bands=int(params.get("bands", 4)),
                    passes=int(params.get("passes", 3)),
                    slab_outer=bool(params.get("slab_outer", False)),
                    stage_via_hbm=bool(params.get("stage_via_hbm", False)),
                    bcast_scale=float(params.get("bcast_scale", 1.0)),
                    kv_mode=params.get("kv_mode", "shared_kv_2phase_trf"),
                    prefix_windows=int(params.get("prefix_windows", 0)),
                    window_scale=float(params.get("window_scale", 1.0)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "rotary_strip_widening":
        return eval_interval(
            m,
            lambda x: (
                fulaws.rotary_strip_widening_us(
                    x,
                    int(params["direct_strips"]),
                    depth_rows=int(params.get("depth_rows", 4)),
                    head_dim=int(params.get("head_dim", 128)),
                    zero_all_spans=bool(params.get("zero_all_spans", True)),
                    inward_short_copy=bool(params.get("inward_short_copy", True)),
                    store_between_rotates=bool(params.get("store_between_rotates", False)),
                    operand_before_norm=bool(params.get("operand_before_norm", False)),
                    base_compute_us=float(params.get("base_compute_us", 0.0)),
                ).total_us
            ),
        )
    if law == "sink_fusion_task":
        return eval_interval(
            m,
            lambda x: (
                fulaws.sink_fusion_and_task_split_us(
                    x,
                    blocks=int(params.get("blocks", 148)),
                    contraction_us=float(params.get("contraction_us", 57.64)),
                    total_tdma_us=float(params.get("total_tdma_us", 8.0)),
                    fused_packed_sink=bool(params.get("fused_packed_sink", True)),
                    standalone_pack_us=float(params.get("standalone_pack_us", 232.7)),
                    task_count=int(params.get("task_count", 1)),
                    dead_branch_retained=bool(params.get("dead_branch_retained", False)),
                    isolated_boundary_task=bool(params.get("isolated_boundary_task", False)),
                    base_block_us=float(params.get("base_block_us", 0.0)),
                ).total_us
            ),
        )
    if law == "ve_stovrf_barrier":
        return eval_interval(
            m,
            lambda x: (
                fulaws.ve_stovrf_and_cf_barrier_us(
                    x,
                    int(params.get("blocks", 259)),
                    use_sub_stovrf=bool(params.get("use_sub_stovrf", True)),
                    runtime_if_after_block0=bool(params.get("runtime_if_after_block0", False)),
                    cross_op_mutable_slab=bool(params.get("cross_op_mutable_slab", False)),
                    slab_kib=float(params.get("slab_kib", 196.0)),
                    base_mlp_us=float(params.get("base_mlp_us", 0.0)),
                ).total_us
            ),
        )
    if law == "unaligned_store_rmw":
        return eval_interval(
            m,
            lambda x: (
                brlaws.unaligned_hbm_store_rmw_us(
                    x,
                    int(params.get("store_bytes", 0)),
                    int(params.get("slice_run_bytes", 256)),
                    residual_mode=params.get("residual_mode", "none"),
                    use_fp8_weight_lookup=bool(params.get("use_fp8_weight_lookup", True)),
                    weight_bytes=int(params.get("weight_bytes", 0)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "burst_stos_gather_contention":
        return eval_interval(
            m,
            lambda x: (
                brlaws.burst_stos_and_gather_contention_us(
                    x,
                    remaining_dram_to_s_us=float(params.get("remaining_dram_to_s_us", 0.0)),
                    store_needs_burst=bool(params.get("store_needs_burst", False)),
                    burst_overlaps_slab=bool(params.get("burst_overlaps_slab", False)),
                    slab_count=int(params.get("slab_count", 1)),
                    gather_dma_us=float(params.get("gather_dma_us", 0.0)),
                    uncontended_stovrf_us=float(params.get("uncontended_stovrf_us", 0.0)),
                    weighted_sum_us=float(params.get("weighted_sum_us", 0.0)),
                    fold_us=float(params.get("fold_us", 0.0)),
                    stovrf_overlaps_gather=bool(params.get("stovrf_overlaps_gather", False)),
                    windows=int(params.get("windows", 1)),
                    active_tiles=int(params.get("active_tiles", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "dp_pair_hybrid_layer":
        return eval_interval(
            m,
            lambda x: (
                brlaws.dp_pair_and_hybrid_layer_us(
                    x,
                    live_rows=int(params.get("live_rows", 8)),
                    passes=int(params.get("passes", 4)),
                    clusters=int(params.get("clusters", 2)),
                    weight_bytes_per_layer=int(params.get("weight_bytes_per_layer", 0)),
                    sharding=params.get("sharding", "dp_pair"),
                    layers=int(params.get("layers", 1)),
                    extra_envelope_chunks=int(params.get("extra_envelope_chunks", 0)),
                    layer_kind=params.get("layer_kind", "none"),
                    rows=int(params.get("rows", 256)),
                    memset_removed=bool(params.get("memset_removed", True)),
                    memset_waves=int(params.get("memset_waves", 0)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "zero_repack_moe":
        return eval_interval(
            m,
            lambda x: (
                mrlaws.zero_repack_moe_and_sync_us(
                    x,
                    routed_layers=int(params.get("routed_layers", 40)),
                    decode_rows=int(params.get("decode_rows", 1280)),
                    k256_waves=int(params.get("k256_waves", 1)),
                    group_mode=params.get("group_mode", "group8_full"),
                    hoist_widen_past_k256=bool(params.get("hoist_widen_past_k256", False)),
                    interleave_gu=bool(params.get("interleave_gu", True)),
                    split_wa_broadcast=bool(params.get("split_wa_broadcast", False)),
                    if_guarded_peer_tail=bool(params.get("if_guarded_peer_tail", False)),
                    hoist_peer_index=bool(params.get("hoist_peer_index", False)),
                    hash_layers=int(params.get("hash_layers", 0)),
                    single_slice_hash_prefix=bool(params.get("single_slice_hash_prefix", False)),
                    route_hidden_packed=bool(params.get("route_hidden_packed", False)),
                    packed_reload_saving_us_per_layer=float(
                        params.get("packed_reload_saving_us_per_layer", 21.333)
                    ),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "moe_supergroup_cliff":
        return eval_interval(
            m,
            lambda x: (
                mrlaws.moe_supergroup_cliff_us(
                    x,
                    min_waves=int(params["min_waves"]),
                    max_waves=int(params["max_waves"]),
                    active_experts=int(params["active_experts"]),
                    live_rows=int(params["live_rows"]),
                    layers=int(params.get("layers", 40)),
                    balanced_routing=bool(params.get("balanced_routing", True)),
                    base_step_us=float(params.get("base_step_us", 72_882.35)),
                ).total_us
            ),
        )
    if law == "pcie_prologue_compressor":
        return eval_interval(
            m,
            lambda x: (
                mrlaws.pcie_prologue_and_compressor_wave_us(
                    x,
                    hash_layers=int(params.get("hash_layers", 3)),
                    decouple_paired_pcie=bool(params.get("decouple_paired_pcie", False)),
                    has_pcie_wait=bool(params.get("has_pcie_wait", False)),
                    early_shared_in_prologue=bool(params.get("early_shared_in_prologue", False)),
                    use_ctx_net_delta=bool(params.get("use_ctx_net_delta", False)),
                    hoist_prompt_relay_before_fold=bool(
                        params.get("hoist_prompt_relay_before_fold", False)
                    ),
                    wide_comp_wave1_layers=int(params.get("wide_comp_wave1_layers", 0)),
                    narrow_comp_layers=int(params.get("narrow_comp_layers", 0)),
                    skip_swa_wave1_and_prewiden=bool(
                        params.get("skip_swa_wave1_and_prewiden", False)
                    ),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "pdma_shared_fifo":
        return eval_interval(
            m,
            lambda x: (
                pflaws.pdma_shared_tdma_fifo_us(
                    x,
                    pdma_bytes_per_dir=int(params.get("pdma_bytes_per_dir", 524_288)),
                    preloaded_main_us=float(params.get("preloaded_main_us", 11.22)),
                    post_pdma_tdma_us=float(params.get("post_pdma_tdma_us", 9.82)),
                    half_streamed=bool(params.get("half_streamed", True)),
                    preload_before_pdma=bool(params.get("preload_before_pdma", True)),
                    layers=int(params.get("layers", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "shared_hbm_bcast_tile":
        return eval_interval(
            m,
            lambda x: (
                pflaws.shared_hbm_bcast_and_burst_tile_us(
                    x,
                    metadata_clusters=int(params.get("metadata_clusters", 1)),
                    kept_cols=int(params.get("kept_cols", 128)),
                    dtype_bytes=int(params.get("dtype_bytes", 2)),
                    pass_halves=int(params.get("pass_halves", 4)),
                    quantized_gate_mul=bool(params.get("quantized_gate_mul", False)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "hidden_contraction_gather":
        return eval_interval(
            m,
            lambda x: (
                pflaws.hidden_contraction_and_subburst_gather_us(
                    x,
                    weight_bytes=int(params.get("weight_bytes", 8_388_608)),
                    contraction_us=float(params.get("contraction_us", 4.81)),
                    gather_rows=int(params.get("gather_rows", 64)),
                    row_bytes=int(params.get("row_bytes", 2_048)),
                    prequant_dm_copy_us=float(params.get("prequant_dm_copy_us", 0.0)),
                    scale_gather_rows=int(params.get("scale_gather_rows", 0)),
                    scale_row_bytes=int(params.get("scale_row_bytes", 32)),
                    groups_per_layer=float(params.get("groups_per_layer", 1.0)),
                    base_us=float(params.get("base_us", 0.0)),
                ).total_us
            ),
        )
    if law == "four_chip_routed_scaling":
        return eval_interval(
            m,
            lambda x: (
                pflaws.four_chip_routed_layer_scaling_us(
                    x,
                    live_groups_per_chip=int(params.get("live_groups_per_chip", 16)),
                    router_mode=params.get("router_mode", "sparse_index"),
                    total_layers=int(params.get("total_layers", 1)),
                    dense_history_layers=int(params.get("dense_history_layers", 0)),
                    window_table_layers=int(params.get("window_table_layers", 0)),
                    rolled_step=bool(params.get("rolled_step", False)),
                ).total_us
            ),
        )
    if law == "supergroup_hybrid_step":
        return eval_interval(
            m,
            lambda x: (
                mblaws.cluster_parallel_supergroup_and_hybrid_step_us(
                    x,
                    block_kind=params.get("block_kind", "rolled_hybrid_step"),
                    rows=int(params.get("rows", 256)),
                    live_rows=int(params["live_rows"]) if "live_rows" in params else None,
                    min_waves=int(params.get("min_waves", 1)),
                    max_waves=int(params.get("max_waves", 1)),
                    active_experts=int(params.get("active_experts", 256)),
                    pair_groups=int(params.get("pair_groups", 16)),
                    monotone_supergroup_guard=bool(params.get("monotone_supergroup_guard", True)),
                    padding_keys_masked=bool(params.get("padding_keys_masked", True)),
                    balanced_routing=bool(params.get("balanced_routing", True)),
                    recurrence_layers=int(params.get("recurrence_layers", 30)),
                    sparse_attn_layers=int(params.get("sparse_attn_layers", 10)),
                    rolled_step=bool(params.get("rolled_step", True)),
                ).total_us
            ),
        )
    if law == "fp8_dpe_trf":
        return eval_interval(
            m,
            lambda x: (
                drlaws.fp8_dpe_rate_and_trf_bank_us(
                    x,
                    k_slice=int(params.get("k_slice", 64)),
                    rows=int(params.get("rows", 192)),
                    trf_reuse=int(params.get("trf_reuse", 4)),
                    trf_a_kib=float(params.get("trf_a_kib", 24.0)),
                    trf_b_kib=float(params.get("trf_b_kib", 24.0)),
                    land_burst_bytes=int(params.get("land_burst_bytes", 256)),
                    is_down_proj=bool(params.get("is_down_proj", False)),
                    use_pipe_state=bool(params.get("use_pipe_state", True)),
                    groups_per_layer=int(params.get("groups_per_layer", 4)),
                    layers=int(params.get("layers", 40)),
                ).total_us
            ),
        )
    if law == "stos_fanout_multicast":
        return eval_interval(
            m,
            lambda x: (
                drlaws.stos_fanout_vs_hbm_multicast_us(
                    x,
                    fanout=int(params.get("fanout", 32)),
                    src_slices=int(params.get("src_slices", 32)),
                    live_rows=int(params.get("live_rows", 16)),
                    active_experts=int(params.get("active_experts", 38)),
                    use_hbm_multicast=bool(params.get("use_hbm_multicast", True)),
                    layers=int(params.get("layers", 48)),
                ).total_us
            ),
        )
    if law == "expert_dispatch_sg":
        return eval_interval(
            m,
            lambda x: (
                edlaws.single_expert_dispatch_vs_supergroup_us(
                    x,
                    mode=params.get("mode", "single_expert_kept_dm"),
                    active_experts=int(params.get("active_experts", 119)),
                    live_rows=int(params.get("live_rows", 128)),
                    shared_trf_qsa=bool(params.get("shared_trf_qsa", True)),
                    layers=int(params.get("layers", 48)),
                ).total_us
            ),
        )
    if law == "prefix_tier_ep4_skew":
        return eval_interval(
            m,
            lambda x: (
                edlaws.prefix_tier_and_ep4_skew_us(
                    x,
                    sharding=params.get("sharding", "tp4_e8"),
                    regime=params.get("regime", "decode_4d"),
                    ep_placement=params.get("ep_placement", "strided"),
                    e_global=int(params.get("e_global", 64)),
                    standalone_1l_serving=bool(params.get("standalone_1l_serving", True)),
                    dual_switch_pcie=bool(params.get("dual_switch_pcie", True)),
                    layers=int(params.get("layers", 40)),
                ).total_us
            ),
        )
    if law == "tp2_decode_items":
        return eval_interval(
            m,
            lambda x: (
                dslaws.tp2_small_batch_collective_and_items_us(
                    x,
                    workload=params.get("workload", "decode"),
                    live_rows=int(params.get("live_rows", 1)),
                    context_len=int(params.get("context_len", 1_536)),
                    use_1hop_bf16_reduce=bool(params.get("use_1hop_bf16_reduce", True)),
                    use_fused_ar_norm=bool(params.get("use_fused_ar_norm", True)),
                    use_small_rms_norm=bool(params.get("use_small_rms_norm", True)),
                    use_paged_items_lut=bool(params.get("use_paged_items_lut", True)),
                    use_c0_dp_small=bool(params.get("use_c0_dp_small", True)),
                    layers=int(params.get("layers", 40)),
                ).total_us
            ),
        )
    if law == "gather_drain_splitk":
        return eval_interval(
            m,
            lambda x: (
                dslaws.fixed_schedule_gather_drain_and_splitk_us(
                    x,
                    gather_plus_bias_us=float(params.get("gather_plus_bias_us", 61.41)),
                    qk_softmax_prefix_us=float(params.get("qk_softmax_prefix_us", 20.30)),
                    weighted_sum_us=float(params.get("weighted_sum_us", 12.0)),
                    fold_us=float(params.get("fold_us", 2.0)),
                    sub_stovrf_present=bool(params.get("sub_stovrf_present", False)),
                    defer_load_packed=bool(params.get("defer_load_packed", False)),
                    order_source_graph=bool(params.get("order_source_graph", True)),
                    live_rows=int(params.get("live_rows", 128)),
                    rest_windows=int(params.get("rest_windows", 7)),
                    win_slot=int(params.get("win_slot", 1)),
                    layers=int(params.get("layers", 64)),
                ).total_us
            ),
        )
    if law == "stos_8x_passes2":
        return eval_interval(
            m,
            lambda x: (
                dslaws.broadcast_stos_8x_and_passes2_invariance_us(
                    x,
                    in_dm_mode=params.get("in_dm_mode", "direct_p32"),
                    swiglu_slice_bytes=int(params.get("swiglu_slice_bytes", 4_352)),
                    use_1hop_ar_norm=bool(params.get("use_1hop_ar_norm", True)),
                    passes=int(params.get("passes", 2)),
                    reorder_store_half_before_slab1=bool(
                        params.get("reorder_store_half_before_slab1", False)
                    ),
                    live_rows=int(params.get("live_rows", 1)),
                    layers=int(params.get("layers", 64)),
                ).step_64l_us
            ),
        )
    raise AssertionError(f"unknown window law: {law}")


def _eval_attn_tiled_gather_drain_window(x: Machine, params: Mapping[str, Any]) -> float:
    d_sc = 1.005 / x.gather_tbps
    mode = str(params["mode"])
    layers = int(params.get("layers", 20))
    base_us = float(params["base_us"])
    if mode == "sram2sram":
        t_sram = xdlaws.dm_cross_pe_redistribute_us(x, 4_194_304, 1, 64, 128).latency_us
        ct = xdlaws.sram_to_sram_main_contention_us(x, 4.42, t_sram, slice_tile_offset=1)
        hbm = xdlaws.hbm_multicast_load_us(x, 4_194_304, 1)
        per_l = (
            6.0 * (ct.wall_us - hbm) + float(params.get("ctrl_overhead_per_layer_us", 71.5)) * d_sc
        )
        return base_us * d_sc + layers * per_l
    if mode == "reordered":
        return xdlaws.listed_gather_backpressure_us(
            x, 12.0, 0.0, tiles=1, layers=layers, base_us=base_us
        ).total_us
    return xdlaws.listed_gather_backpressure_us(
        x,
        12.0,
        float(params.get("queued_tdma_ahead_us", 3.83)),
        branch_exit_store_drain_us=float(params.get("branch_exit_store_drain_us", 20.5)),
        hoisted_dm_alloc_loss_us=float(params.get("hoisted_dm_alloc_loss_us", 35.7)),
        tiles=int(params.get("tiles", 4)),
        layers=layers,
        base_us=base_us - 36.0 * layers,
    ).total_us


def _eval_tp2_skeleton_burstdm_rs_ag(x: Machine, params: Mapping[str, Any]) -> float:
    d_sc = 1.005 / x.gather_tbps
    base = float(params.get("base_us", 180.95)) * d_sc
    if bool(params.get("burstdm_rs_ag", True)):
        ar = fl.pcie_allreduce_algorithm_us(x, 1_048_576, algorithm="rs_ag", chips=2)
        st = rlaws.burstdm_hbm_store_us(x, 262_144, 256, dm_stage_us=1.74)
        return base + ar + st
    ar = fl.pcie_allreduce_algorithm_us(x, 2_097_152, algorithm="recursive_doubling", chips=2)
    st = laws.strided_sram_to_dram_store(x, 262_144, 64, active_slices=256)
    return base + ar + st


def _eval_stacked_moe_active_window(x: Machine, params: Mapping[str, Any]) -> float:
    r_us = xdlaws.softmax_topk_router_us(
        x,
        int(params.get("rows", 256)),
        int(params.get("experts", 256)),
        int(params.get("top_k", 8)),
        hidden=int(params.get("hidden", 2048)),
        chips=int(params.get("chips", 2)),
    )
    return xdlaws.stacked_moe_active_window_us(
        x,
        int(params["active_experts"]),
        int(params["waves"]),
        float(params["per_expert_us"]),
        router_us=r_us,
        compaction_per_wave_us=float(params.get("compaction_per_wave_us", 409.30)),
        aux_us=float(params.get("aux_us", 0.0)),
    ).total_us


def _eval_sparse_loop_hybrid_window(x: Machine, params: Mapping[str, Any]) -> float:
    if bool(params.get("unpacked_tospm", False)):
        rd = dlaws.route_dispatch_coalesced_us(
            x,
            int(params.get("experts", 128)),
            coalesced_lane2=False,
            dm_vrf_dispatch=False,
            cp_outer_trips=int(params.get("cp_outer_trips", 128)),
            cp_inner_trips=int(params.get("cp_inner_trips", 128)),
        ).total_us
        ex = dlaws.unpacked_fp8_block_expert_us(
            x,
            int(params.get("hidden", 2560)),
            int(params.get("inter", 768)),
            active_experts=int(params.get("active_experts", 312)),
        ).total_us
        return rd + ex + float(params.get("envelope_us", 1039.0)) * (x.sync_us / 0.75)
    sp = dlaws.sparse_loop_expected_us(
        x,
        int(params["static_limit"]),
        int(params["expected_trips"]),
        float(params["body_us"]),
        fixed_base_us=float(params.get("fixed_base_us", 0.0)),
    ).expected_total_us
    rd = dlaws.route_dispatch_coalesced_us(
        x,
        int(params.get("experts", 128)),
        coalesced_lane2=bool(params.get("coalesced_lane2", True)),
        dm_vrf_dispatch=bool(params.get("dm_vrf_dispatch", True)),
    ).total_us
    return sp + rd


def _eval_w8a8_core_burstdm_vs_slicedm_block(x: Machine, params: Mapping[str, Any]) -> float:
    mode = str(params["mode"])
    if mode == "w8a8_keptdm":
        return _eval_w8a8_rowtile_9op_block(x, {"mode": "w8a8_keptdm"})
    d_sc = 1.005 / x.gather_tbps
    s_sc = 1.40 / x.stream_tbps
    qo_main = (
        rlaws.w8a8_main_tdma_stretch_us(x, 8.89, concurrent_wt_dma=True).stretched_main_us
        + rlaws.w8a8_main_tdma_stretch_us(x, 8.60, concurrent_wt_dma=True).stretched_main_us
    )
    dn_main = (
        rlaws.w8a8_main_tdma_stretch_us(x, 12.09, concurrent_wt_dma=True).stretched_main_us
        + 2.0
        * rlaws.w8a8_main_tdma_stretch_us(
            x, 12.09, concurrent_wt_dma=True, concurrent_store_dma=True
        ).stretched_main_us
        + rlaws.w8a8_main_tdma_stretch_us(x, 12.09).stretched_main_us
    )
    if mode == "slicedm_4x_bcast":
        act_path = xdlaws.dm_cross_pe_redistribute_us(
            x, 2_228_224, 4, 64, 8704, static_us=19.15
        ).latency_us + 1.65 * (x.sync_us / 0.75)
    else:
        act_path = 9.64 * s_sc + claws.hbm_strided_row_read_us(x, 128, 256, 272).latency_us
    return qo_main + dn_main + act_path + 515.0 * d_sc


def _eval_w8a8_rowtile_9op_block(x: Machine, params: Mapping[str, Any]) -> float:
    mode = str(params["mode"])
    if mode == "w8a16_halfburst":
        return _eval_fp8_packets_overlap_block(x, {"overlapped": True, "aux_us": 157.0})
    m_sc = (16_000_000.0 / 0.97) / x.macs_per_pe_us
    d_sc = 1.005 / x.gather_tbps
    q_m = xdlaws.w8a8_fp8_rowtile_main_us(x, 256, 5120, 3072).total_us
    o_m = xdlaws.w8a8_fp8_rowtile_main_us(x, 256, 3072, 5120).total_us
    gu_m = xdlaws.w8a8_fp8_rowtile_main_us(x, 256, 5120, 2176).total_us
    q_wt = rlaws.packets_fp8_hbm_read_us(x, 15_728_640, 2560, aligned_256b=True)
    gu_wt = rlaws.packets_fp8_hbm_read_us(x, 11_141_120, 2560, aligned_256b=True)
    dn_wt = rlaws.packets_fp8_hbm_read_us(x, 11_141_120, 4352, aligned_256b=True)
    if mode == "crosspe_dm_alltoall":
        act = (
            xdlaws.dm_cross_pe_redistribute_us(x, 2_621_440, 4, 64, 160).latency_us
            + xdlaws.dm_cross_pe_redistribute_us(x, 1_572_864, 8, 32, 192).latency_us
            + xdlaws.dm_cross_pe_redistribute_us(x, 4_456_448, 2, 128, 136).latency_us
        )
    else:
        act = (
            xdlaws.hbm_multicast_load_us(x, 2_621_440, 4)
            + xdlaws.hbm_multicast_load_us(x, 1_572_864, 8)
            + xdlaws.hbm_multicast_load_us(x, 4_456_448, 2)
        )
    kept_redist = xdlaws.dm_cross_pe_redistribute_us(x, 4_456_448, 1, 16, 272).latency_us
    gu_commit = xdlaws.kept_dm_commit_us(
        x,
        8,
        4.30,
        kept_dm=(mode == "w8a8_keptdm"),
        consumer_redist_us=kept_redist,
        peeled_norm_save_us=7.4,
    ).total_us
    ar = (
        2.0 * rlaws.pcie_hbm_broadcast_us(x, 1_310_720, chips=2)
        + x.multi_chip_sync_us
        + x.multi_chip_once_us
    )
    rs = rlaws.pcie_hbm_broadcast_us(x, 1_310_720, chips=2) + x.multi_chip_sync_us
    body = (q_wt + q_m) + (q_wt + o_m) + (8.0 * gu_wt + gu_m) + (4.0 * dn_wt + 23.57 * m_sc)
    return body + act + gu_commit + ar + rs + 133.1 * d_sc


def _eval_cluster_prefix_lockstep(x: Machine, params: Mapping[str, Any]) -> float:
    return dlaws.cluster_prefix_lockstep_us(
        x,
        [float(v) for v in params["group_live_us"]],
        per_cluster_prefix=bool(params.get("per_cluster_prefix", False)),
        repacked_groups=bool(params.get("repacked_groups", False)),
        fixed_main_us=float(params.get("fixed_main_us", 0.0)),
        idle_us=float(params.get("idle_us", 0.0)),
        layers=int(params.get("layers", 1)),
    ).total_us


def _eval_grouped_bcast2c_layer_window(x: Machine, params: Mapping[str, Any]) -> float:
    aligned = bool(params.get("aligned_256b", True))
    wt = sum(
        dlaws.cluster_broadcast_hbm_read_us(x, int(b), 2, aligned_256b=aligned)
        for b in params["wt_bytes"]
    )
    aux = float(params["compute_and_aux_us"]) * ((16_000_000.0 / 0.97) / x.macs_per_pe_us)
    return wt + aux


def _eval_hybrid_dynamic_dispatch_window(x: Machine, params: Mapping[str, Any]) -> float:
    env = float(params["envelope_us"]) * (x.sync_us / 0.75)
    exp = dlaws.unpacked_fp8_block_expert_us(
        x,
        int(params["hidden"]),
        int(params["inter"]),
        active_experts=int(params["active_experts"]),
        per_expert_bytes=int(params["per_expert_bytes"]) if "per_expert_bytes" in params else None,
    ).total_us
    lp = dlaws.dynamic_loop_tospm_us(
        x,
        int(params.get("outer_trips", 0)),
        int(params.get("inner_trips", 0)),
        us_per_iter=float(params.get("us_per_iter", 3.70)),
    ).total_us
    return env + exp + lp


def _eval_decoder_contraction_block(x: Machine, params: Mapping[str, Any]) -> float:
    base = float(params.get("base_us", 0.0)) * (x.sync_us / 0.75)
    projs = sum(
        rlaws.contraction_routing_cost(
            x, int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]), p[5]
        ).total_us
        for p in params["projections"]
    )
    return base + projs


def _eval_contiguous_dma_ve_chain(x: Machine, params: Mapping[str, Any]) -> float:
    dmas = sum(rlaws.contiguous_dma_us(x, int(b), active_slices=256) for b in params["dma_bytes"])
    ve_u = float(params["ve_us"]) * ((16_000_000.0 / 0.97) / x.macs_per_pe_us)
    ov_u = float(params.get("overlap_us", 0.0)) * (1.005 / x.gather_tbps)
    return dmas + ve_u - ov_u + int(params.get("syncs", 0)) * x.sync_us


def _eval_fp8_packets_overlap_block(x: Machine, params: Mapping[str, Any]) -> float:
    m_sc = (16_000_000.0 / 0.97) / x.macs_per_pe_us
    aux = float(params.get("aux_us", 157.0)) * (x.sync_us / 0.75)
    if not bool(params.get("overlapped", True)):
        wt = (
            2.0 * laws.unaligned_dram_to_sram_read(x, 31_457_280, 320, aligned_256b=False)
            + 8.0 * laws.unaligned_dram_to_sram_read(x, 22_282_240, 320, aligned_256b=False)
            + 4.0 * laws.unaligned_dram_to_sram_read(x, 22_282_240, 320, aligned_256b=False)
        )
        st = (
            laws.strided_sram_to_dram_store(x, 1_572_864, 16, active_slices=128)
            + laws.strided_sram_to_dram_store(x, 2_621_440, 16, active_slices=128)
            + 8.0 * laws.strided_sram_to_dram_store(x, 1_114_112, 16, active_slices=128)
            + 4.0 * laws.strided_sram_to_dram_store(x, 655_360, 16, active_slices=128)
        )
        ar = fl.pcie_allreduce_algorithm_us(x, 5_242_880, algorithm="recursive_doubling", chips=2)
        return wt + st + ar + 340.0 * m_sc + aux
    q = (
        rlaws.packets_fp8_hbm_read_us(x, 15_728_640, 2560, aligned_256b=True)
        + 31.93 * m_sc
        + rlaws.burstdm_hbm_store_us(x, 1_572_864, 3072, dm_stage_us=3.29)
    )
    o = (
        rlaws.packets_fp8_hbm_read_us(x, 15_728_640, 3072, aligned_256b=True)
        + 31.64 * m_sc
        + rlaws.burstdm_hbm_store_us(x, 2_621_440, 5120, dm_stage_us=5.02)
    )
    gu_wt = rlaws.packets_fp8_hbm_read_us(x, 11_141_120, 2560, aligned_256b=True)
    gu_st = rlaws.burstdm_hbm_store_us(x, 1_114_112, 4352, dm_stage_us=8.55)
    gu_ov = rlaws.main_tdma_dm_contention_us(x, 22.97, gu_wt + gu_st + 1.0).wall_us
    gu = 2.0 * (22.97 * m_sc) + gu_wt + gu_st + 6.0 * gu_ov
    dn_wt = rlaws.packets_fp8_hbm_read_us(x, 11_141_120, 2176, aligned_256b=False)
    dn_st = rlaws.burstdm_hbm_store_us(x, 655_360, 1280, dm_stage_us=2.65)
    dn_ov = rlaws.main_tdma_dm_contention_us(x, 23.57, dn_wt + dn_st + 1.0).wall_us
    dn = 2.0 * (23.57 * m_sc) + dn_wt + dn_st + 2.0 * dn_ov
    ar = (
        2.0 * rlaws.pcie_hbm_broadcast_us(x, 1_310_720, chips=2)
        + x.multi_chip_sync_us
        + x.multi_chip_once_us
    )
    rs = rlaws.pcie_hbm_broadcast_us(x, 1_310_720, chips=2) + x.multi_chip_sync_us
    return q + o + gu + dn + ar + rs + aux


def _eval_wide_collective_block(x: Machine, params: Mapping[str, Any]) -> float:
    wt = sum(
        laws.unaligned_dram_to_sram_read(
            x, int(r[0]), int(r[1]), aligned_256b=False, static_us=float(r[2])
        )
        for r in params["wt_loads"]
    )
    act = float(params["linear_act_loads_us"]) * (1.005 / x.gather_tbps)
    main = float(params["linear_main_us"]) * ((16_000_000.0 / 0.97) / x.macs_per_pe_us)
    aligned = bool(params.get("aligned_256b", True))
    st = float(params.get("repack_us", 0.0)) * (x.sync_us / 0.75) + sum(
        laws.strided_sram_to_dram_store(
            x, int(s[0]), int(s[1]), active_slices=int(s[2]), aligned_256b=aligned
        )
        for s in params["burst_stores"]
    )
    ar_alg = (
        "rs_ag"
        if str(params.get("allreduce_algorithm", "rs_ag")) == "rs_ag"
        else "recursive_doubling"
    )
    ar = fl.pcie_allreduce_algorithm_us(
        x, int(params["allreduce_wire_bytes"]), algorithm=ar_alg, chips=int(params.get("chips", 4))
    )
    rs = (
        fl.pcie_dram_to_dram_gather_us(x, int(params["reducescatter_bytes"])) + x.multi_chip_sync_us
    )
    sync = 8.0 * x.core_sync_us + 4.0 * x.sync_us
    return wt + act + main + st + ar + rs + sync


def eval_arm(m: Machine, law: str, params: Mapping[str, Any], is_win: bool) -> float:
    if law == "reduce_axis":
        return kl.reduction_axis_placement_us(
            m,
            int(params["payload_bytes"]),
            int(params["reduce_slices"]),
            outer_stride=int(params["outer_stride"]),
            waves=int(params["waves"]),
        )
    if law == "sram_slot_cost":
        chk = kl.sram_page_slots(
            m,
            tuple(int(x) for x in params["rot_bytes"]),
            buffering=int(params["buffering"]),
            static_per_slice_bytes=tuple(int(x) for x in params["static_bytes"]),
            back_edge_pages=int(params["back_pages"]),
        )
        base = laws.gather(m, int(params["tile_bytes"]))
        if chk.fits:
            return base
        overflow = (chk.total_pages - chk.limit_pages) * m.sram_page_bytes * m.slices_per_chip
        return base + laws.gather(m, overflow)
    if law == "scatter_align":
        return kl.moe_dynamic_routing_us(
            m,
            int(params["rows"]),
            int(params["groups"]),
            int(params["out_dim"]),
            per_slice_scatter_bytes=int(params["scatter_bytes"]),
        ).total_us
    if law == "dmn_vs_tdma":
        if is_win:
            return kl.dmn_broadcast_us(
                m,
                int(params["payload_bytes"]),
                int(params["span_slices"]),
                tiles=int(params["tiles"]),
            )
        return kl.tdma_slice_repl_read_us(m, int(params["nbytes"]), int(params["repl_factor"]))
    if law == "gqa_spill":
        kv_us = kl.grouped_weight_us(
            m, int(params["kv_bytes"]), groups=32, kc=1024, nc=2048, web=1.0
        )
        soft_us = kl.attend_softmax_bcast_us(
            m,
            int(params["rows"]),
            int(params["q_dim"]),
            int(params["ctx"]),
            int(params["kv_dim"]),
            4,
        )
        spill = int(params["spill_bytes"])
        return kv_us + soft_us + (laws.gather(m, spill) if spill > 0 else 0.0)
    if law == "chunk_hoist":
        out_b = int(params["out_bytes"])
        chunks = int(params["chunks"])
        per_chunk = out_b / chunks
        store_us = chunks * (m.store_launch_us + per_chunk / (m.stream_tbps * 1e6) + m.sync_us)
        xp_us = (
            el.dm_strided_transpose_us(m, out_b, chunk_bytes=256, cross_cluster=False)
            if bool(params["dm_transpose"])
            else 0.0
        )
        return store_us + xp_us
    if law in ("stage_8way", "switch_pkt"):
        rows, cols, nb = int(params["rows"]), int(params["cols"]), int(params["nbytes"])
        run_b = 16 if law == "switch_pkt" else 256
        src = ShapeTemplate(
            Space.DM,
            "fp8",
            (("Rows", rows), ("K", cols)),
            (AxisCut("K", 2, "cluster"), AxisCut("K", 4, "pe"), AxisCut("Rows", 64, "slice")),
            512,
            run_b,
            False,
            nb,
        )
        dst = ShapeTemplate(
            Space.DM,
            "fp8",
            (("Rows", rows), ("K", cols)),
            (AxisCut("K", 4, "slice"), AxisCut("K", 2, "slice"), AxisCut("Rows", 64, "slice")),
            512,
            run_b,
            False,
            nb,
        )
        by_mode = {o.mode: o for o in translayout.options(src, dst, m)}
        return by_mode[str(params["mode"])].total_us
    if law == "slice_tdma":
        return el.slice_tdma_us(
            m, int(params["nbytes"]), int(params["slices"]), branches=int(params["branches"])
        )
    if law == "wy_pair":
        fn = kl.paired_wy_us if bool(params["paired"]) else laws.wy_chunk_recurrence
        return fn(
            m,
            int(params["seq_len"]),
            int(params["heads"]),
            head_dim=int(params["head_dim"]),
            chunk_size=int(params["chunk_size"]),
        )
    if law == "sync_guard":
        return laws.gather(m, int(params["nbytes"])) + int(params["syncs"]) * m.core_sync_us
    if law == "vru_replication":
        ch = laws.vru_innermost_replication_conservation(
            m,
            int(params["activation_bytes"]),
            int(params["weight_bytes"]),
            reduce_slices=int(params["reduce_slices"]),
            outer_slices=int(params["outer_slices"]),
            pre_quant_us=float(params["pre_quant_us"]),
        )
        strat = str(params["strategy"])
        if strat == "replicate_activation":
            return ch.replicate_activation_us
        if strat == "replicate_weight":
            return ch.replicate_weight_us
        if strat == "cross_pe_broadcast":
            return ch.cross_pe_broadcast_us
        raise AssertionError(f"unknown vru_replication strategy: {strat}")
    if law == "indirect_dma":
        return laws.indirect_dma_floor_overhead(
            m,
            int(params["gather_bytes"]),
            int(params["scatter_bytes"]),
            gather_repl=int(params["gather_repl"]),
        ).indirect_us
    if law == "gather_cp_hold":
        return laws.gather_cp_hold_asymmetry(
            m,
            float(params["gather_us"]),
            float(params["pre_cmd_us"]),
            float(params["post_cmd_us"]),
            has_control_barrier=bool(params["has_control_barrier"]),
        ).wall_us
    if law == "small_moe":
        return eval_moe(m, params).total_us
    if law == "envelope_tax":
        env = ratchet.Envelope(
            rows=int(params["rows"]),
            live=int(params["live"]),
            chunk=int(params["chunk"]),
            chunk_us=float(params["chunk_us"]),
            host_us=float(params.get("host_us", 0.0)),
            fetch_us=float(params["fetch_us"]) if "fetch_us" in params else None,
            mode=ratchet.GateMode(str(params["mode"])),
        )
        return env.total_us(float(params.get("base_us", 0.0)))
    if law == "wide_decode":
        return el.WideDecode(
            rows=int(params["rows"]),
            ctx=int(params["ctx"]),
            kv_bytes=int(params["kv_bytes"]),
            row_tile=int(params["row_tile"]),
            key_tile=int(params["key_tile"]),
            buffering=int(params["buffering"]),
            hoisted_meta=bool(params["hoisted_meta"]),
            layers=int(params["layers"]),
            hoist_pages=int(params.get("hoist_pages", 0)),
            seam_pages=int(params.get("seam_pages", 0)),
        ).cost(m)
    if law == "sp_transfer":
        tr = kl.SpTransfer(int(params["rows"]), int(params["hidden"]), layers=int(params["layers"]))
        return tr.sp_us(m) if bool(params["sp"]) else tr.ar_us(m)
    if law == "sotrf_hazard":
        return laws.sotrf_trf_hazard(
            m,
            int(params["sotrf_calls"]),
            main_trf_live=bool(params["main_trf_live"]),
            serialize_after_drop=bool(params["serialize_after_drop"]),
        ).total_penalty_us
    if law == "cluster_split_prefix":
        return laws.cluster_split_prefix_penalty_us(
            m,
            int(params["total_bytes"]),
            active_clusters=int(params["active_clusters"]),
        ).penalty_us
    if law == "gather_overlap":
        return laws.gather_overlap_placement(
            m,
            float(params["gather_us"]),
            queued_dma_us=float(params["queued_dma_us"]),
            active_contraction_us=float(params["active_contraction_us"]),
        ).exposed_stall_us
    if law == "switch_bcast_overlap":
        return laws.switch_broadcast_overlap_us(
            float(params["main_us"]),
            float(params["next_dma_us"]),
            float(params["bcast_us"]),
            dma_before_bcast=bool(params["dma_before_bcast"]),
            main_before_bcast=bool(params["main_before_bcast"]),
        ).wall_us
    if law == "block_tile":
        return laws.BlockTile(
            block_height=int(params["block_height"]),
            active_experts=int(params["active_experts"]),
            split_blocks=int(params["split_blocks"]),
            block_weight_bytes=int(params["block_weight_bytes"]),
            base_us=float(params.get("base_us", 0.0)),
            layers=int(params.get("layers", 1)),
        ).cost(m)
    if law == "switch_fanout":
        return laws.SwitchFanout(
            flits=int(params["flits"]),
            slice1=int(params["slice1"]),
            slice0=int(params["slice0"]),
            ops=int(params["ops"]),
            base_us=float(params.get("base_us", 0.0)),
            trf_pad_us=float(params.get("trf_pad_us", 0.0)),
        ).cost(m)
    if law == "dma_fifo":
        halves = int(params.get("halves", 1))
        return (
            halves
            * laws.dma_consumer_priority_us(
                float(params["urgent_us"]),
                float(params["load_us"]),
                float(params["consumer_us"]),
                urgent_first=bool(params["urgent_first"]),
                issue_delay_us=float(params.get("issue_delay_us", 0.0)),
            ).wall_us
        )
    if law == "rolled_loop":
        return laws.RolledLoop(
            envelope_rows=int(params["envelope_rows"]),
            live_rows=int(params["live_rows"]),
            chunk_rows=int(params["chunk_rows"]),
            op_calls=int(params["op_calls"]),
            compute_us=float(params.get("compute_us", 0.0)),
            base_us=float(params.get("base_us", 0.0)),
            chunks=int(params.get("chunks", 1)),
        ).cost(m)
    if law == "chunked_send":
        return fl.ChunkedSendLoop(
            chunk_bytes=int(params["chunk_bytes"]),
            chunks_per_layer=int(params["chunks_per_layer"]),
            main_chunk_us=float(params.get("main_chunk_us", 0.0)),
            coalesce_chunks=int(params.get("coalesce_chunks", 1)),
            prologue_chunk_us=(
                float(params["prologue_chunk_us"]) if "prologue_chunk_us" in params else None
            ),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "gather_fifo_window":
        return fl.GatherFifoWindow(
            queued_us=tuple(float(v) for v in params["queued_us"]),
            urgent_us=float(params["urgent_us"]),
            window_tail_us=float(params["window_tail_us"]),
            hoisted_us=float(params.get("hoisted_us", 0.0)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "runtime_if_drain":
        return fl.RuntimeIfDrain(
            cross_branch_overlap_us=float(params["cross_branch_overlap_us"]),
            branch_boundaries=int(params["branch_boundaries"]),
            if_branch_drains_dma=bool(params.get("if_branch_drains_dma", True)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "row_tile_floor":
        return tl.RowTileFloor(
            rows=int(params["rows"]),
            chips=int(params.get("chips", 4)),
            tile_rows=int(params.get("tile_rows", 64)),
            base_tiles_per_chip=int(params.get("base_tiles_per_chip", 5)),
            base_us=float(params.get("base_us", 81_550.0)),
            half_tile_us=float(params.get("half_tile_us", 6_710.0)),
            full_tile_us=float(params.get("full_tile_us", 10_240.0)),
            pass_threshold_rows=int(params.get("pass_threshold_rows", 384)),
            extra_pass_us=float(params.get("extra_pass_us", 0.0)),
            cliff_penalty_us=float(params.get("cliff_penalty_us", 0.0)),
        ).cost(m)
    if law == "shadow_split_tile":
        return tl.ShadowSplitTile(
            tile0_us=float(params["tile0_us"]),
            tile1_us=float(params["tile1_us"]),
            shadow_budget_us=float(params["shadow_budget_us"]),
            pdma_us=float(params["pdma_us"]),
            second_pass_overhead_us=float(params.get("second_pass_overhead_us", 0.0)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "sub_broadcast01_fill":
        return vl.SubBroadcast01Fill(
            main_fill_us=float(params["main_fill_us"]),
            on_sub=bool(params.get("on_sub", False)),
            tiles=int(params.get("tiles", 1)),
            early_gather_tiles=int(params.get("early_gather_tiles", 0)),
            early_gather_cp_hold_us=float(params.get("early_gather_cp_hold_us", 18.4)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "tail_head":
        return vl.TailHeadAccounting(
            core_work_us=float(params["core_work_us"]),
            vpu_candidates_us=float(params["vpu_candidates_us"]),
            select_allgather_us=float(params["select_allgather_us"]),
            aux_tail_ops_us=float(params["aux_tail_ops_us"]),
            sto_trf_slabs=float(params.get("sto_trf_slabs", 0.0)),
            hbm_spill_bytes=int(params.get("hbm_spill_bytes", 0)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "collective_engine":
        return fl.CollectiveEngineOverlap(
            collective_us=float(params["collective_us"]),
            gemm_us=float(params["gemm_us"]),
            engine=fl.CollectiveEngine(str(params["engine"])),
            tiles=int(params.get("tiles", 1)),
            tile_prologue_us=float(params.get("tile_prologue_us", 0.0)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "loop_war_alias":
        return tl.LoopWarAlias(
            producer_us=float(params["producer_us"]),
            consumer_us=float(params["consumer_us"]),
            other_trip_us=float(params["other_trip_us"]),
            trips=int(params.get("trips", 1)),
            producer_before_drop=bool(params.get("producer_before_drop", True)),
            trf_fill_on_sub=bool(params.get("trf_fill_on_sub", False)),
            sub_trf_penalty_us=float(params.get("sub_trf_penalty_us", 1.43)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "attn_mass_choice":
        return tl.AttentionMassChoice(
            qk_us=float(params["qk_us"]),
            pv_base_us=float(params["pv_base_us"]),
            ve_exp_us=float(params["ve_exp_us"]),
            mode=tl.AttentionMassMode(str(params["mode"])),
            head_dim=int(params.get("head_dim", 128)),
            extra_tu_channels=int(params.get("extra_tu_channels", 8)),
            ve_sum_read_us=float(params.get("ve_sum_read_us", 8.9)),
            sub_extra_us=float(params.get("sub_extra_us", 2.2)),
            trf_fill_us=float(params.get("trf_fill_us", 1.37)),
            online_raise_us=float(params.get("online_raise_us", 0.0)),
            online_post_us=float(params.get("online_post_us", 0.0)),
            trips=int(params.get("trips", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "dm_slab_boundary":
        return tl.DmSlabBoundary(
            slab_bytes_per_slice=int(params["slab_bytes_per_slice"]),
            store_us=float(params["store_us"]),
            next_slab_load_us=float(params["next_slab_load_us"]),
            drop_slab_before_store=bool(params.get("drop_slab_before_store", False)),
            boundaries=int(params.get("boundaries", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "collective_split":
        cs = stlaws.collective_split_us(
            m,
            int(params["payload_bytes"]),
            int(params["collectives_per_layer"]),
            float(params["hidden_main_us"]),
            splits=int(params["splits"]),
            copy_overhead_us=float(params.get("copy_overhead_us", 0.0)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        )
        return cs.split_us if int(params["splits"]) > 1 else cs.unsplit_us
    if law == "paged_decode_pair":
        return float(params["other_us"]) + int(params["attn_layers"]) * laws.paged_kv_gather(
            m,
            int(params["kv_bytes"]),
            int(params["kv_pages"]),
            block_paged=bool(params.get("block_paged", True)),
        )
    if law == "branch_seam_spill":
        return stlaws.branch_seam_spill_us(
            m,
            int(params["branch_a_pages"]),
            int(params["branch_b_pages"]),
            both_branches_active=bool(params.get("both_branches_active", True)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
            extra_loop_us=float(params.get("extra_loop_us", 0.0)),
        ).total_us
    if law == "microbatch_branch_barrier":
        return stlaws.microbatch_branch_barrier_cost(
            m,
            float(params.get("in_flight_pdma_us", 0.0)),
            order_mode="source" if str(params.get("order_mode", "source")) == "source" else "dag",
            runtime_branch_guarded=bool(params.get("runtime_branch_guarded", True)),
            microbatch_factor=int(params.get("microbatch_factor", 1)),
            extra_weight_reload_us=float(params.get("extra_weight_reload_us", 0.0)),
            bounce_ops=int(params.get("bounce_ops", 0)),
            branch_guard_pairs=int(params.get("branch_guard_pairs", 0)),
            overlap_work_us=float(params.get("overlap_work_us", 0.0)),
            prefix_credit_us=float(params.get("prefix_credit_us", 0.0)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "tiled_shuffle_vs_split_pdma":
        if str(params["mode"]) == "tiled_tdma":
            ch = laws.intra_node_shuffle_us(
                m,
                int(params["payload_bytes"]),
                per_slice_bytes=int(params["per_slice_bytes"]),
                tile_bytes=int(params["tile_bytes"]),
            )
            assert ch.engine == "tdma"
            return ch.latency_us
        hb = int(params["half_bytes"])
        return laws.pdma_hbm_shuffle(
            m, hb, concurrent_hbm_traffic=True, include_bounce=False
        ) + laws.pdma_hbm_shuffle(m, hb, concurrent_hbm_traffic=False, include_bounce=False)
    if law == "tiled_tdma_pipeline":
        tp = stlaws.tiled_tdma_pipeline_us(
            m,
            float(params["total_tdma_us"]),
            int(params["dead_gaps"]),
            float(params["dead_gap_us"]),
            hoist_shuffles=bool(params.get("hoist_shuffles", True)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        )
        return tp.hoisted_us if bool(params.get("hoist_shuffles", True)) else tp.interleaved_us
    if law == "sub_dm_bandwidth_guard":
        return vl.SubDmBandwidthGuard(
            compute_a_us=float(params["compute_a_us"]),
            compute_b_us=float(params["compute_b_us"]),
            main_fill_us=float(params.get("main_fill_us", 0.70)),
            sub_fill_us=float(params.get("sub_fill_us", 2.33)),
            register_on_sub=bool(params.get("register_on_sub", False)),
            score_on_sub=bool(params.get("score_on_sub", True)),
            concurrent_dma_active=bool(params.get("concurrent_dma_active", True)),
            carried_trf_hole_reuse=bool(params.get("carried_trf_hole_reuse", True)),
            carried_wait_us=float(params.get("carried_wait_us", 2.20)),
            trips=int(params.get("trips", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).cost(m)
    if law == "rolled_chunk_prefix":
        return stlaws.rolled_chunk_prefix_cost(
            m,
            int(params["live_rows"]),
            compute_tiles=int(params.get("compute_tiles", 1)),
            tdma_iters=int(params.get("tdma_iters", 1)),
            static_tdma_iters=int(params.get("static_tdma_iters", 1)),
            rolled_prefix_ops=int(params.get("rolled_prefix_ops", 0)),
            dm_store_barrier=bool(params.get("dm_store_barrier", False)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "sp_collective":
        return int(params.get("sites", 1)) * laws.sp_collective_us(
            m,
            int(params["rows"]),
            int(params["width"]),
            int(params["chips"]),
            partial_dtype="f32" if str(params.get("partial_dtype", "bf16")) == "f32" else "bf16",
            slab_min_rows=int(params["slab_min_rows"]) if "slab_min_rows" in params else None,
            scatter=bool(params.get("scatter", True)),
            to_hbm=bool(params.get("to_hbm", False)),
            same_socket=bool(params.get("same_socket", False)),
        )
    if law == "dm_cast_pass":
        return laws.dm_cast_pass_us(
            m,
            int(params["rows"]),
            int(params["cols"]),
            fused_epilogue=bool(params.get("fused_epilogue", False)),
            min_prefix_rows=int(params.get("min_prefix_rows", 128)),
            sites=int(params.get("sites", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "strided_sram_to_dram_store":
        return laws.strided_sram_to_dram_store(
            m,
            int(params["total_bytes"]),
            int(params["burst_bytes"]),
            active_slices=int(params.get("active_slices", 128)),
            aligned_256b=bool(params["aligned_256b"]) if "aligned_256b" in params else None,
            repack_us=float(params.get("repack_us", 0.0)),
            static_us=float(params.get("static_us", 0.0)),
        )
    if law == "strided_sram_to_dram_store_4linears":
        aligned = bool(params.get("aligned_256b", True))
        return float(params.get("repack_us", 0.0)) * (m.sync_us / 0.75) + sum(
            laws.strided_sram_to_dram_store(
                m, int(s[0]), int(s[1]), active_slices=int(s[2]), aligned_256b=aligned
            )
            for s in params["stores"]
        )
    if law == "pcie_allreduce_algorithm":
        alg = "rs_ag" if str(params["algorithm"]) == "rs_ag" else "recursive_doubling"
        return fl.pcie_allreduce_algorithm_us(
            m, int(params["wire_bytes_per_chip"]), algorithm=alg, chips=int(params.get("chips", 4))
        )
    if law == "hbm_leaf_chain_plus_wide_collectives":
        return _eval_wide_collective_block(m, params)
    if law == "rolled_loop_parity_penalty":
        return stlaws.rolled_loop_parity_penalty_us(
            m,
            int(params["rolled_trips"]),
            int(params["unroll_factor"]),
            float(params["tail_dma_collision_us"]),
            units=int(params.get("units", 1)),
            base_us=float(params.get("base_us", 0.0)),
        )
    if law == "sub_window_compatibility_stall":
        c_ph = (
            "calculate_no_ve"
            if str(params["clear_under"]) == "calculate_no_ve"
            else "multiply_with_ve"
        )
        v_ph = (
            "calculate_no_ve"
            if str(params["visible_under"]) == "calculate_no_ve"
            else "multiply_with_ve"
        )
        return laws.sub_window_compatibility_stall_us(
            m, c_ph, "ve_pointwise", 16.94, 0.51
        ) + laws.sub_window_compatibility_stall_us(m, v_ph, "transpose_switch", 18.21, 1.38)
    if law == "binary_tail_pack":
        return laws.binary_tail_pack_us(
            m,
            int(params["bulk_bytes"]),
            int(params["active_binary_tails"]),
            int(params.get("skipped_tail_checks", 0)),
        )
    if law == "main_sub_trf_overlap":
        return laws.main_sub_trf_overlap_us(
            m,
            float(params["main_us"]),
            float(params["sub_trf_write_us"]),
            groups=int(params.get("blocks", 1)),
            passes=int(params.get("passes", 1)),
            loop_carried_trf_fill=bool(params["loop_carried_trf_fill"]),
        ).wall_us
    if law == "slab_prefetch_hol_stall":
        return fl.slab_prefetch_hol_stall_us(
            m,
            float(params["prefetch_dma_us"]),
            int(params["chunks"]),
            float(params["block_input_dma_us"]),
            float(params["block_store_dma_us"]),
            float(params["contraction_us"]),
            int(params["interior_passes"]),
        )
    if law == "contraction_routing":
        return rlaws.contraction_routing_cost(
            m,
            int(params["inp"]),
            int(params["out"]),
            int(params["parts"]),
            int(params["blocks"]),
            int(params["passes"]),
            params["routing"],
        ).total_us
    if law == "decoder_contraction_block":
        return _eval_decoder_contraction_block(m, params)
    if law == "contiguous_dma_ve_chain":
        return _eval_contiguous_dma_ve_chain(m, params)
    if law == "fp8_packets_burstdm_overlap_block":
        return _eval_fp8_packets_overlap_block(m, params)
    if law == "broadcast4_tdma_drain_order":
        return dlaws.broadcast4_tdma_drain_order_us(
            m,
            int(params["pdma_tx_bytes"]),
            int(params["tdma_tx_bytes"]),
            float(params["local_work_us"]),
            tdma_before_local=bool(params.get("tdma_before_local", False)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "pipelined_pdma_tdma_bubble":
        return dlaws.pipelined_pdma_tdma_bubble_us(
            m,
            float(params["wave0_pdma_us"]),
            float(params["wave1_pdma_us"]),
            float(params["prep_p1_us"]),
            intervening_tdma_us=float(params.get("intervening_tdma_us", 0.0)),
            post_serial_tdma_us=float(params.get("post_serial_tdma_us", 0.0)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "collective_branch_lowering":
        return dlaws.collective_branch_lowering_us(
            m,
            zero_trip_bcast_loops=int(params.get("zero_trip_bcast_loops", 0)),
            overlapping_bcast_branches=int(params.get("overlapping_bcast_branches", 0)),
            fine_tile_splits=int(params.get("fine_tile_splits", 0)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        )
    if law == "grouped_bcast2c_layer_window":
        return _eval_grouped_bcast2c_layer_window(m, params)
    if law == "hybrid_dynamic_dispatch_window":
        return _eval_hybrid_dynamic_dispatch_window(m, params)
    if law == "attn_tiled_gather_drain_window":
        return _eval_attn_tiled_gather_drain_window(m, params)
    if law == "tp2_skeleton_burstdm_rs_ag":
        return _eval_tp2_skeleton_burstdm_rs_ag(m, params)
    if law == "burstdm_vs_unaligned_store":
        if bool(params.get("burstdm", True)):
            return rlaws.burstdm_hbm_store_us(
                m,
                int(params["pass_bytes"]),
                int(params["burst_bytes"]),
                dm_stage_us=float(params.get("dm_stage_us", 0.0)),
            )
        return laws.strided_sram_to_dram_store(
            m,
            int(params["pass_bytes"]),
            int(params["burst_bytes"]),
            active_slices=int(params.get("active_slices", 128)),
        )
    if law == "hbm_multicast_vs_sram_redist":
        if bool(params.get("use_hbm_multicast", True)):
            return xdlaws.hbm_multicast_load_us(m, int(params["src_bytes"]), int(params["fanout"]))
        return xdlaws.dm_cross_pe_redistribute_us(
            m,
            int(params["src_bytes"]),
            int(params["fanout"]),
            int(params["k_slices"]),
            int(params["run_bytes"]),
        ).latency_us
    if law == "stacked_moe_active_window":
        return _eval_stacked_moe_active_window(m, params)
    if law == "w8a8_rowtile_9op_block":
        return _eval_w8a8_rowtile_9op_block(m, params)
    if law == "merge_pending_sync_penalty":
        return slaws.merge_pending_sync_penalty_us(
            m,
            loop_limit=int(params.get("loop_limit", 1)),
            has_scatter=bool(params.get("has_scatter", False)),
            merge_attempted=bool(params.get("merge_attempted", False)),
            extra_dram_reuse=int(params["extra_dram_reuse"])
            if "extra_dram_reuse" in params
            else None,
            extra_page_updates=int(params["extra_page_updates"])
            if "extra_page_updates" in params
            else None,
            extra_reuse_dma_waits=int(params["extra_reuse_dma_waits"])
            if "extra_reuse_dma_waits" in params
            else None,
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "inline_prefix_gather":
        return slaws.inline_prefix_gather_us(
            m,
            listed_gathers=int(params.get("listed_gathers", 0)),
            inline_gathers=int(params.get("inline_gathers", 0)),
            entries_per_pe=int(params.get("entries_per_pe", 32)),
            critical_path_us=float(params.get("critical_path_us", 0.0)),
            aux_base_us=float(params.get("aux_base_us", 0.0)),
        ).wall_us
    if law == "sparse_loop_hybrid_window":
        return _eval_sparse_loop_hybrid_window(m, params)
    if law == "direct_hbm_bcast_vs_dmtodm_16x":
        sites = int(params.get("sites", 9))
        base = float(params.get("base_us", 0.0)) * (m.sync_us / 0.75)
        if bool(params.get("direct_hbm", True)):
            per = xdlaws.hbm_multicast_load_us(
                m, int(params["src_bytes"]), int(params["fanout"]), clusters=2, run_bytes=2560
            )
        else:
            per = xdlaws.dm_cross_pe_redistribute_us(
                m, int(params["src_bytes"]), int(params["fanout"]), 16, 2560, clusters=2
            ).latency_us
        return base + sites * per
    if law == "feature_split_stride_dma":
        sites = int(params.get("sites", 4))
        base = float(params.get("base_us", 0.0)) * (m.sync_us / 0.75)
        per = claws.feature_split_stride_dma_us(
            m, int(params["total_bytes"]), int(params["burst_bytes"]), int(params["feature_slices"])
        ).total_us
        return base + sites * per
    if law == "dual_cluster_pointwise_add":
        sites = int(params.get("sites", 2))
        base = float(params.get("base_us", 0.0)) * (m.sync_us / 0.75)
        per = claws.dual_cluster_pointwise_add_us(
            m, int(params["elements"]), dual_cluster=bool(params.get("dual_cluster", True))
        ).latency_us
        return base + sites * per
    if law == "active_slice_fp8_gate_up":
        dma = rlaws.packets_fp8_hbm_read_us(
            m,
            int(params["total_bytes"]),
            int(params["burst_bytes"]),
            aligned_256b=True,
            active_slices=int(params["active_slices"]),
        )
        main = claws.inter_slice_reduce_main_us(
            m,
            int(params["reduce_slices"]),
            active_slices=int(params["active_slices"]),
            rows=int(params.get("rows", 8)),
        ).total_us
        return dma + main
    if law == "sub_custom_broadcast_vs_dm":
        ch = claws.sub_custom_broadcast_vs_dm_us(
            m, int(params["source_slices"]), int(params["rows"])
        )
        experts = int(params.get("experts", 72))
        base = float(params.get("base_us", 0.0)) * (1.005 / m.gather_tbps)
        if bool(params.get("use_dm_copy", True)):
            return base + experts * ch.dm_total_us
        inter_xp = float(params.get("inter_transpose_us", 0.60)) * (m.sync_us / 0.75)
        return base + experts * (ch.custom_total_us + inter_xp)
    if law == "dma_gather_dest_rate":
        return claws.dma_gather_dest_rate_us(
            m, int(params["dest_bytes"]), int(params["burst_bytes"])
        ).latency_us
    if law == "w8a8_core_burstdm_vs_slicedm_block":
        return _eval_w8a8_core_burstdm_vs_slicedm_block(m, params)
    if law == "chunkwy_vs_windowed_gqa_layer":
        if bool(params.get("is_chunkwy", True)):
            return claws.chunk_wy_recurrence_us(
                m,
                int(params["chunks"]),
                int(params.get("chunk_len", 32)),
                hbm_multicast=True,
                layer_base_us=float(params["layer_base_us"]),
            ).total_us
        return claws.windowed_gqa_head_slice_us(
            m,
            int(params["kv_heads"]),
            int(params["groups"]),
            int(params["head_dim"]),
            int(params["passes"]),
            live_windows=int(params.get("live_windows", 1)),
            layer_base_us=float(params["layer_base_us"]),
        ).live_total_us
    if law == "wave_offsets_moe_window":
        return slaws.wave_offsets_extract_us(
            m,
            int(params["waves"]),
            active_experts=int(params.get("active_experts", 256)),
            per_expert_us=float(params.get("per_expert_us", 5.15)),
            wave_compaction_us=float(params.get("wave_compaction_us", 66.3)),
            fixed_base_us=float(params.get("fixed_base_us", 0.0)),
        ).total_us
    if law == "source_order_cluster_sync_stall":
        return slaws.source_order_cluster_sync_stall_us(
            m,
            float(params["preceding_dma_us"]),
            float(params["interleaved_tu_us"]),
            groups=int(params.get("groups", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "dma_scatter_overlap_window":
        sc = slaws.dma_scatter_burst_cliff_us(
            m,
            int(params["payload_bytes"]),
            int(params["burst_bytes"]),
            overlap_tu_us=float(params.get("overlap_tu_us", 0.0)),
        )
        groups = int(params.get("groups", 32))
        vau_delta = float(params.get("finish_vau_delta_us", 0.0)) * (
            (16_000_000.0 / 0.97) / m.macs_per_pe_us
        )
        base = float(params.get("base_us", 0.0)) * (1.005 / m.gather_tbps)
        return base + groups * (sc.exposed_us + vau_delta)
    if law == "custom_broadcast_ring":
        return rlaws.custom_broadcast_ring_us(
            m,
            int(params["ring_size"]),
            int(params["rows"]),
            source_slices=int(params.get("source_slices", 8)),
            pre_copy_bytes=int(params.get("pre_copy_bytes", 0)),
        ).switch_us
    if law == "gqa_packed_head_slots_window":
        return swlaws.gqa_packed_head_slots_us(
            m,
            int(params["kv_heads"]),
            int(params["groups"]),
            int(params["head_dim"]),
            int(params["unpacked_passes"]),
            pack_factor=int(params.get("pack_factor", 1)),
            double_buffer=bool(params.get("double_buffer", False)),
            layer_base_us=float(params.get("layer_base_us", 0.0)),
        ).total_us
    if law == "intertranspose_window":
        if "chunks" in params:
            return claws.chunk_wy_recurrence_us(
                m,
                int(params["chunks"]),
                int(params.get("chunk_len", 32)),
                hbm_multicast=bool(params.get("hbm_multicast", True)),
                layer_base_us=float(params.get("layer_base_us", 0.0)),
            ).total_us
        fused = "bf16_cast" if params.get("fused_op") == "bf16_cast" else "silu"
        res = swlaws.intertranspose_vs_tdma_us(
            m,
            int(params["slice_bytes"]),
            int(params.get("slice1", 16)),
            fused_op=fused,
            occurrences=int(params.get("occurrences", 9)),
            base_us=float(params.get("base_us", 0.0)),
        )
        return res.tdma_total_us if params.get("mode") == "tdma" else res.inter_total_us
    if law == "sharded_broadcast01":
        res = swlaws.sharded_broadcast01_vs_custom_us(
            m,
            int(params["flits_per_slice"]),
            int(params["ring_size"]),
            slice0=int(params.get("slice0", 1)),
            single_source_flits=int(params["single_source_flits"])
            if "single_source_flits" in params
            else None,
        )
        return res.custom_bcast_us if params.get("mode") == "custom" else res.bcast01_us
    if law == "dual_cluster_sigmoid_mul":
        return swlaws.dual_cluster_sigmoid_mul_us(
            m,
            int(params["rw_bytes"]),
            dual_cluster=bool(params.get("dual_cluster", True)),
            serial_loops=int(params.get("serial_loops", 6)),
        ).latency_us
    if law == "per_cluster_prefix_window":
        return slaws.per_cluster_prefix_ceiling_us(
            m,
            total_lockstep_us=float(params["total_lockstep_us"]),
            main_bound_inter_skew_us=float(params["main_bound_inter_skew_us"]),
            dram_reuse_scatter_barriers=int(params.get("dram_reuse_scatter_barriers", 8)),
            per_cluster_enabled=bool(params.get("per_cluster_enabled", True)),
            prologue_drain_us=float(params.get("prologue_drain_us", 0.0)),
            layers=int(params.get("layers", 40)),
            baseline_total_us=float(params.get("baseline_total_us", 0.0)),
        ).total_us
    if law == "hybrid_batch_layer":
        return hlaws.hybrid_batch_layer_us(
            m,
            int(params["live_rows"]),
            w8a8=bool(params.get("w8a8", True)),
            k_grouped=bool(params.get("k_grouped", True)),
            burst_parts=int(params.get("burst_parts", 4)),
            prefix_sliced=bool(params.get("prefix_sliced", True)),
        ).total_us
    if law == "w8a8_packet_k_main":
        return hlaws.w8a8_packet_k_main_us(
            m,
            int(params["rows"]),
            int(params["k"]),
            int(params["n"]),
            packet_k=int(params.get("packet_k", 8)),
        ).main_us
    if law == "min_contiguous_burst":
        return hlaws.min_contiguous_burst_us(
            m,
            int(params["total_bytes"]),
            int(params["burst_bytes"]),
            int(params.get("parts", 1)),
            single_wave_main_us=float(params.get("single_wave_main_us", 0.0)),
            single_wave_dma_us=float(params.get("single_wave_dma_us", 0.0)),
            fixed_overhead_us=float(params.get("fixed_overhead_us", 0.0)),
        ).total_us
    if law == "k_grouped_activation_dma":
        return hlaws.k_grouped_activation_dma_us(
            m,
            int(params["k_groups"]),
            int(params["rows"]),
            int(params["group_k"]),
            dtype_bytes=int(params.get("dtype_bytes", 2)),
            k_grouped=bool(params.get("k_grouped", True)),
        ).latency_us
    if law == "pipelined_set_widening":
        return swlaws.pipelined_set_widening_us(
            m,
            params["mode"],
            layers=int(params.get("layers", 22)),
            sets_executed=int(params.get("sets_executed", 3)),
            straggler_tail_tiles=int(params.get("straggler_tail_tiles", 0)),
            hoist_branch_syncs=bool(params.get("hoist_branch_syncs", False)),
            base_step_us=float(params.get("base_step_us", 144_031.0)),
        ).total_us
    if law == "dm_noc_timeout_total":
        return plaws.dm_noc_timeout_us(
            m,
            int(params["main_dmn_util_pct"]),
            int(params["sub_dmn_util_pct"]),
            float(params.get("sub_us", 0.70)),
            sram_dma_in_flight=bool(params.get("sram_dma_in_flight", True)),
            inner_stride_bytes=int(params.get("inner_stride_bytes", 0)),
            trips=int(params.get("trips", 105)),
            base_total_us=float(params.get("base_total_us", 4637.0)),
            step0_after_branch=bool(params.get("step0_after_branch", False)),
        ).total_us
    if law == "slab_quarter_pacing":
        return plaws.slab_quarter_pacing_us(
            m,
            int(params["passes"]),
            int(params["slab_kib"]),
            float(params["contraction_us"]),
            quarter0_on_block0=bool(params.get("quarter0_on_block0", False)),
        ).total_us
    if law == "ve_epilogue_order":
        return plaws.ve_epilogue_order_us(
            m,
            int(params["blocks"]),
            float(params["contraction_us"]),
            float(params["ve_sink_us"]),
            fused=bool(params.get("fused", True)),
            sink_before_fill=bool(params.get("sink_before_fill", False)),
            prefetch_blocks=int(params.get("prefetch_blocks", 24)),
        ).total_us
    if law == "dm_elementwise_fusion":
        return plaws.dm_elementwise_fusion_us(
            m, float(params["hbm_mb"]), int(params.get("passes", 1))
        ).total_us
    if law == "pdma_split_pipeline":
        return plaws.pdma_split_pipeline_us(
            m,
            int(params["pdma_transfers"]),
            baseline_transfers=int(params.get("baseline_transfers", 1)),
            extra_multichip_buffers=int(params.get("extra_multichip_buffers", 0)),
            cross_branch_pdma=bool(params.get("cross_branch_pdma", False)),
            pdma_tdma_shared_buffer=bool(params.get("pdma_tdma_shared_buffer", False)),
            layers=int(params.get("layers", 43)),
            base_step_us=float(params.get("base_step_us", 0.0)),
        ).total_us
    if law == "single_cluster_prefix_load":
        return plaws.single_cluster_prefix_load_us(
            m,
            int(params["total_bytes"]),
            single_cluster=bool(params.get("single_cluster", False)),
            layers=int(params.get("layers", 43)),
            base_step_us=float(params.get("base_step_us", 0.0)),
        ).total_us
    if law == "ring_tail_prefix":
        return plaws.ring_tail_prefix_us(
            m,
            params["mode"],
            ring_depth=int(params.get("ring_depth", 3)),
            layers=int(params.get("layers", 43)),
            base_step_us=float(params.get("base_step_us", 99_545.0)),
        ).total_us
    if law == "rowdm_indm_shuffle":
        return alaws.rowdm_indm_shuffle_us(
            m,
            int(params["width"]),
            int(params.get("rows", 256)),
            source=params.get("source", "hbm_tensor"),
            chunk_bytes=int(params["chunk_bytes"]) if "chunk_bytes" in params else None,
            passes=int(params.get("passes", 1)),
            projections=int(params.get("projections", 1)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "sub_live_across_tdma_step":
        return alaws.sub_live_across_tdma_us(
            m,
            float(params["tdma_fifo_us"]),
            float(params.get("base_tu_us", 1.21)),
            sub_live_across_tdma=bool(params.get("sub_live_across_tdma", True)),
            source_graph_order=bool(params.get("source_graph_order", True)),
        ).step_us
    if law == "sub_live_across_tdma_total":
        return alaws.sub_live_across_tdma_us(
            m,
            float(params["tdma_fifo_us"]),
            float(params.get("base_tu_us", 1.21)),
            sub_live_across_tdma=bool(params.get("sub_live_across_tdma", True)),
            source_graph_order=bool(params.get("source_graph_order", True)),
            groups=int(params.get("groups", 32)),
            base_window_us=float(params.get("base_window_us", 0.0)),
        ).total_us
    if law == "sub_bcast_main_vru":
        return alaws.sub_bcast_main_vru_contention_us(
            m,
            float(params["isolated_main_us"]),
            float(params.get("sub_bcast_us", 1.901)),
            overlap_fraction=float(params.get("overlap_fraction", 1.0)),
        ).contended_main_us
    if law == "w8a8_small_k_exp":
        return alaws.w8a8_small_k_crossover_us(
            m,
            int(params["k"]),
            int(params["n"]),
            wave=int(params.get("wave", 8)),
            use_w8a8=bool(params.get("use_w8a8", True)),
            active_slices=int(params.get("active_slices", 512)),
        ).selected_exp_us
    if law == "w8a8_small_k_crossover":
        return alaws.w8a8_small_k_crossover_us(
            m,
            int(params["k"]),
            int(params["n"]),
            wave=int(params.get("wave", 8)),
            use_w8a8=bool(params.get("use_w8a8", True)),
            quant_spread_per_grp_us=float(
                params.get("quant_spread_per_grp_us", alaws.MID_QUANT_SPREAD_GRP_US)
            ),
            quant_overlap_us=float(params.get("quant_overlap_us", 0.0)),
            groups=int(params.get("groups", 32)),
            active_slices=int(params.get("active_slices", 512)),
            base_window_us=float(params.get("base_window_us", 0.0)),
        ).total_us
    if law == "butterfly_compaction":
        return alaws.butterfly_compaction_us(
            m,
            int(params["rows"]),
            int(params.get("waves", 1)),
            mode=params.get("mode", "butterfly"),
            wave_group=int(params.get("wave_group", 8)),
            compute_base_us=float(params.get("compute_base_us", 0.0)),
            fixed_overhead_us=float(params.get("fixed_overhead_us", 0.0)),
        ).total_us
    if law == "split_phase_cluster_sync":
        return alaws.split_phase_cluster_sync_us(
            m,
            float(params["skew_cluster_us"]),
            float(params["separation_work_us"]),
            barriers_per_layer=int(params.get("barriers_per_layer", 8)),
            sync_present=bool(params.get("sync_present", True)),
            tail_stall_per_layer_us=float(params.get("tail_stall_per_layer_us", 0.0)),
            layers=int(params.get("layers", 40)),
            base_step_us=float(params.get("base_step_us", 0.0)),
        ).total_us
    if law == "hbm_kblocked_alignment":
        return allaws.hbm_kblocked_64kib_alignment_us(
            m,
            int(params["payload_bytes"]),
            int(params.get("chunk_stride_bytes", 655_360)),
            layout=params.get("layout", "kblocked_fp8"),
            linear_loads=int(params.get("linear_loads", 1)),
            scale_loads=int(params.get("scale_loads", 0)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "dm_cross_pe_tx_wall":
        return allaws.dm_cross_pe_tx_wall_us(
            m,
            int(params["transfers_per_cluster"]),
            int(params["bytes_per_transfer"]),
            direct_bypass=bool(params.get("direct_bypass", False)),
            quant_overhead_us=float(params.get("quant_overhead_us", 0.0)),
            tiles=int(params.get("tiles", 1)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "rolled_trf_db_w8a8":
        return allaws.rolled_trf_db_w8a8_us(
            m,
            int(params["passes"]),
            int(params["blocks"]),
            unrolled_trf_db=bool(params.get("unrolled_trf_db", True)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "burst_store_contract_order":
        return allaws.burst_store_contract_order_us(
            m,
            int(params["blocks"]),
            float(params.get("store_us", allaws.BURST_STORE_BLOCK_US)),
            store_before_contract=bool(params.get("store_before_contract", True)),
            source_graph_order=bool(params.get("source_graph_order", True)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "sp2_fp8_allgather_rsnorm":
        return allaws.sp2_fp8_allgather_rsnorm_us(
            m,
            int(params["bf16_payload_bytes"]),
            int(params.get("rows", 256)),
            fp8_allgather=bool(params.get("fp8_allgather", True)),
            separate_scales_ag=bool(params.get("separate_scales_ag", True)),
            fused_rsnorm=bool(params.get("fused_rsnorm", True)),
            allgathers_per_layer=int(params.get("allgathers_per_layer", 1)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "dma_gather_affine_floor":
        return allaws.dma_gather_affine_floor_us(
            m,
            int(params["elem_bytes"]),
            silicon_tile_scale=float(params.get("silicon_tile_scale", 1.0)),
            main_tile_floor_us=float(params.get("main_tile_floor_us", 0.0)),
            full_tiles=int(params.get("full_tiles", 1)),
            layers=int(params.get("layers", 1)),
            in_flight_table_lookup=bool(params.get("in_flight_table_lookup", True)),
            base_step_us=float(params.get("base_step_us", 0.0)),
        ).total_us
    if law == "sub_128b_scatter_cliff":
        return allaws.sub_128b_scatter_cliff_us(
            m,
            int(params["record_bytes"]),
            base_scatter_cy=float(params.get("base_scatter_cy", allaws.SCATTER_128B_BASE_CY)),
            exposed_gather_save_us=float(params.get("exposed_gather_save_us", 0.0)),
            scatters_per_layer=int(params.get("scatters_per_layer", 1)),
            layers=int(params.get("layers", 1)),
            base_step_us=float(params.get("base_step_us", 0.0)),
        ).total_us
    if law == "weight_gather_dequant_crossover":
        return ptlaws.weight_gather_dequant_crossover_us(
            m,
            int(params["expanded_projs"]),
            groups=int(params.get("groups", 1)),
            gather_bw_gbps=float(params.get("gather_bw_gbps", ptlaws.DEFAULT_GATHER_BW_GBPS)),
            restore_us_per_proj=float(
                params.get("restore_us_per_proj", ptlaws.RESTORE_OUTPACKET8_US)
            ),
            placement=params.get("placement", "loop_top"),
            base_step_us=float(params.get("base_step_us", 0.0)),
        ).total_us
    if law == "per_pe_hbm_port":
        return ptlaws.per_pe_hbm_port_us(
            m,
            int(params["total_bytes"]),
            active_clusters=int(params.get("active_clusters", 2)),
            active_pes_per_cluster=int(params.get("active_pes_per_cluster", 4)),
        ).latency_us
    if law == "inter_slice_reduce_linear":
        return ptlaws.inter_slice_reduce_linear_us(
            m,
            int(params["reduced_f32_elements"]),
            slices=int(params.get("slices", 256)),
            calls=int(params.get("calls", 1)),
            unbatched_call_overhead_us=float(params.get("unbatched_call_overhead_us", 0.0)),
        ).total_us
    if law == "indirect_token_gather_cliff":
        return ptlaws.indirect_token_gather_cliff_us(
            m,
            int(params["entry_bytes"]),
            int(params["entries"]),
            concurrent_rows=int(params.get("concurrent_rows", 1)),
            contiguous_block_pool=bool(params.get("contiguous_block_pool", False)),
            aux_sparse_us=float(params.get("aux_sparse_us", 0.0)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "chunk_wy_recurrence":
        return ptlaws.chunk_wy_recurrence_us(
            m,
            int(params["live_rows"]),
            include_chunk_wy=bool(params.get("include_chunk_wy", True)),
            chunks=int(params.get("chunks", 1)),
            chunk_len=int(params.get("chunk_len", 128)),
            batched_coeff=bool(params.get("batched_coeff", True)),
            dual_cluster_w8a8=bool(params.get("dual_cluster_w8a8", True)),
            dm_live_prefix=bool(params.get("dm_live_prefix", True)),
            indirect_entry_bytes=int(params.get("indirect_entry_bytes", 0)),
            indirect_entries=int(params.get("indirect_entries", 0)),
            aux_sparse_us=float(params.get("aux_sparse_us", 0.0)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "batched_tu_contraction":
        div = float(params.get("per_token_scale", 1.0))
        return (
            btlaws.batched_tu_contraction_us(
                m,
                params["mode"],
                op_kind=params.get("op_kind", "down_w8a16"),
                calls=int(params.get("calls", 8)),
                groups=int(params.get("groups", 1)),
                epilogue_slices=int(params.get("epilogue_slices", 64)),
                quantize_overlapped=bool(params.get("quantize_overlapped", True)),
                per_group_us=float(params.get("per_group_us", 0.0)),
                rows=int(params.get("rows", 256)),
                expert_switches=int(params.get("expert_switches", 0)),
                include_gather_scatter=bool(params.get("include_gather_scatter", False)),
                base_prefix_us=float(params.get("base_prefix_us", 0.0)),
            ).total_us
            / div
        )
    if law == "batched_tu_epilogue":
        return btlaws.batched_tu_contraction_us(
            m,
            params.get("mode", "batched_shared"),
            epilogue_slices=int(params["epilogue_slices"]),
        ).epilogue_us
    if law == "inner_pad_burst":
        return btlaws.inner_pad_burst_cliff_us(
            m,
            params["mode"],
            slices=int(params.get("slices", 128)),
            bytes_per_slice=int(params.get("bytes_per_slice", 256)),
            tensors=int(params.get("tensors", 1)),
            blocks=int(params.get("blocks", 1)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "source_order_barrier":
        return btlaws.source_order_barrier_us(
            m,
            int(params["rows"]),
            sub_before_main_after_dma=bool(params.get("sub_before_main_after_dma", False)),
            loop_interior_if_drain=bool(params.get("loop_interior_if_drain", False)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "feature_gate_codesize":
        return btlaws.feature_gate_and_macro_codesize_us(
            m,
            float(params["base_step_us"]),
            cfg_gate_enabled=bool(params.get("cfg_gate_enabled", True)),
            profile_overhead_us=float(params.get("profile_overhead_us", 0.0)),
            gated_opt_savings_us=float(params.get("gated_opt_savings_us", 0.0)),
        ).effective_step_us
    if law == "block_paged_gather_bw":
        return sblaws.block_paged_gather_bw_us(
            m,
            int(params["block_bytes"]),
            int(params["blocks"]),
            blocks_per_slice=int(params.get("blocks_per_slice", 1)),
            active_slices=int(params.get("active_slices", 512)),
            concurrent_rows=int(params.get("concurrent_rows", 64)),
            aux_compute_us=float(params.get("aux_compute_us", 0.0)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "pe_slice_occupancy_hbm":
        return sblaws.pe_slice_occupancy_hbm_us(
            m,
            int(params["total_bytes"]),
            active_clusters=int(params.get("active_clusters", 2)),
            active_pes_per_cluster=int(params.get("active_pes_per_cluster", 4)),
            active_slices_per_pe=int(params.get("active_slices_per_pe", 64)),
        ).latency_us
    if law == "vau_vs_tu_contraction":
        return sblaws.vau_vs_tu_contraction_us(
            m,
            use_tu_contract=bool(params.get("use_tu_contract", True)),
            vau_fmas=int(params.get("vau_fmas", 51_200)),
            transpose_chunks=int(params.get("transpose_chunks", 16_384)),
            sites=int(params.get("sites", 1)),
            store_slices=int(params.get("store_slices", 0)),
            store_bytes_per_slice=int(params.get("store_bytes_per_slice", 8)),
            staged_1slice_store=bool(params.get("staged_1slice_store", True)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "trf_small_operand_attend":
        return sblaws.trf_small_operand_attend_us(
            m,
            int(params["steps"]),
            small_operand_in_trf=bool(params.get("small_operand_in_trf", True)),
            kv_gather_bytes=int(params.get("kv_gather_bytes", 0)),
            kv_gather_blocks=int(params.get("kv_gather_blocks", 0)),
            active_slices=int(params.get("active_slices", 512)),
            packed_gqa_tiles=int(params.get("packed_gqa_tiles", 0)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "fused_shard_reduce_crossover":
        return sblaws.fused_shard_reduce_crossover_us(
            m,
            fused_shard_reduce=bool(params.get("fused_shard_reduce", True)),
            passes=int(params.get("passes", 1)),
            chunk_elems=int(params.get("chunk_elems", 128)),
            calls=int(params.get("calls", 2)),
            layers=int(params.get("layers", 1)),
            continuous_streams=bool(params.get("continuous_streams", False)),
            live_rows=int(params.get("live_rows", 1)),
            aux_saved_us=float(params.get("aux_saved_us", 0.0)),
            base_step_us=float(params.get("base_step_us", 0.0)),
        ).total_us
    if law == "tdma_replicated_fanout":
        return wslaws.tdma_replicated_fanout_us(
            m,
            int(params["input_dim"]),
            int(params["chunk"]),
            float(params.get("fanout_mib", 0.0)),
            routing=params.get("routing", "replicated"),
            fanout_ops=int(params.get("fanout_ops", 1)),
            passes=int(params.get("passes", 1)),
            bands=int(params.get("bands", 1)),
            slab_outer=bool(params.get("slab_outer", False)),
            xpe_stage_us=float(params.get("xpe_stage_us", 0.0)),
            conditioning_sites=int(params.get("conditioning_sites", 0)),
            base_block_us=float(params.get("base_block_us", 0.0)),
        ).total_us
    if law == "window_sweep":
        return wslaws.windowed_prefix_and_narrow_sweep_us(
            m,
            params["mode"],
            int(params["prefix_windows"]),
            chunk_rows=int(params.get("chunk_rows", 1)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "shard_c0_envelope":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                wslaws.shard_reduce_and_c0_envelope_us(
                    m,
                    passes=int(params.get("passes", 1)),
                    shard_elems=int(params.get("shard_elems", 5_120)),
                    elem_bytes=int(params.get("elem_bytes", 2)),
                    fused_shard_reduce=bool(params.get("fused_shard_reduce", True)),
                    calls=int(params.get("calls", 2)),
                    c0_rows=int(params.get("c0_rows", 8)),
                    chunked_k=int(params.get("chunked_k", 192)),
                    epilogue_old_us=float(params.get("epilogue_old_us", 7.65)),
                    epilogue_new_us=float(params.get("epilogue_new_us", 0.78)),
                    shadow_us=float(params.get("shadow_us", 6.7)),
                    epilogue_iters=int(params.get("epilogue_iters", 0)),
                    eliminated_hbm_bytes=int(params.get("eliminated_hbm_bytes", 0)),
                    adaptive_c0=bool(params.get("adaptive_c0", True)),
                    layers=int(params.get("layers", 1)),
                    live_rows=int(params.get("live_rows", 1)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ),
                field,
            )
        )
    if law == "branch_exclusive_kv":
        return bslaws.branch_exclusive_and_shared_kv_us(
            m,
            float(params["taken_arm_us"]),
            float(params.get("untaken_arm_us", 0.0)),
            policy=params.get("policy", "taken_only"),
            rows=int(params.get("rows", 256)),
            owned_to_dm=bool(params.get("owned_to_dm", True)),
            base_layer_us=float(params.get("base_layer_us", 0.0)),
        ).total_us
    if law == "linear_scatter_seam":
        return bslaws.linear_scatter_overlap_seam_us(
            m,
            float(params["main_half0_us"]),
            float(params["main_half1_us"]),
            float(params["rs_half0_us"]),
            float(params["rs_half1_us"]),
            rendezvous_us=float(params.get("rendezvous_us", 1.5)),
            split_2half=bool(params.get("split_2half", True)),
            preloaded_half1_slabs=bool(params.get("preloaded_half1_slabs", True)),
            post_send_slabs=int(params.get("post_send_slabs", 0)),
            layers=int(params.get("layers", 1)),
            rows=int(params.get("rows", 256)),
            fused_interlayer_seam=bool(params.get("fused_interlayer_seam", False)),
            base_step_us=float(params.get("base_step_us", 0.0)),
        ).total_us
    if law == "control_drain_scatter":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                bslaws.control_drain_contention_scatter_us(
                    m,
                    main_before_dma_if=bool(params.get("main_before_dma_if", False)),
                    main_op_us=float(params.get("main_op_us", 0.0)),
                    if_dma_us=float(params.get("if_dma_us", 33.0)),
                    if_main_us=float(params.get("if_main_us", 0.0)),
                    inflight_before_cf_entry=bool(params.get("inflight_before_cf_entry", False)),
                    inflight_drain_us=float(params.get("inflight_drain_us", 0.0)),
                    pdma_uncontested_us=float(params.get("pdma_uncontested_us", 0.0)),
                    pdma_overlaps_tdma=bool(params.get("pdma_overlaps_tdma", False)),
                    bcast_op_us=float(params.get("bcast_op_us", 0.0)),
                    concurrent_dma_us=float(params.get("concurrent_dma_us", 0.0)),
                    scatter_entries=int(params.get("scatter_entries", 0)),
                    scatter_coalesced_128b=bool(params.get("scatter_coalesced_128b", True)),
                    layers=int(params.get("layers", 1)),
                    base_step_us=float(params.get("base_step_us", 0.0)),
                ),
                field,
            )
        )
    if law == "switch_ring_narrow":
        return bslaws.switch_ring_narrow_gather_us(
            m,
            params["mode"],
            flits=int(params.get("flits", 64)),
            ring_size=int(params.get("ring_size", 256)),
            slice1=int(params.get("slice1", 2)),
            slice0=int(params.get("slice0", 1)),
            bytes_per_slice=int(params.get("bytes_per_slice", 256)),
            calls=int(params.get("calls", 1)),
            bytes_per_cluster=int(params.get("bytes_per_cluster", 524_288)),
            transpose_in_slice=bool(params.get("transpose_in_slice", False)),
            entries=int(params.get("entries", 2_048)),
            burst_bytes=int(params.get("burst_bytes", 32)),
            groups=int(params.get("groups", 1)),
            use_dynamic_fp8=bool(params.get("use_dynamic_fp8", False)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "band_outer_shared_kv":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                fulaws.band_outer_and_shared_kv_window_us(
                    m,
                    projections=int(params.get("projections", 0)),
                    bands=int(params.get("bands", 4)),
                    passes=int(params.get("passes", 3)),
                    slab_outer=bool(params.get("slab_outer", False)),
                    stage_via_hbm=bool(params.get("stage_via_hbm", False)),
                    bcast_scale=float(params.get("bcast_scale", 1.0)),
                    kv_mode=params.get("kv_mode", "shared_kv_2phase_trf"),
                    prefix_windows=int(params.get("prefix_windows", 0)),
                    window_scale=float(params.get("window_scale", 1.0)),
                    base_us=float(params.get("base_us", 0.0)),
                ),
                field,
            )
        )
    if law == "rotary_strip_widening":
        return fulaws.rotary_strip_widening_us(
            m,
            int(params["direct_strips"]),
            depth_rows=int(params.get("depth_rows", 4)),
            head_dim=int(params.get("head_dim", 128)),
            zero_all_spans=bool(params.get("zero_all_spans", True)),
            inward_short_copy=bool(params.get("inward_short_copy", True)),
            store_between_rotates=bool(params.get("store_between_rotates", False)),
            operand_before_norm=bool(params.get("operand_before_norm", False)),
            base_compute_us=float(params.get("base_compute_us", 0.0)),
        ).total_us
    if law == "sink_fusion_task":
        return fulaws.sink_fusion_and_task_split_us(
            m,
            blocks=int(params.get("blocks", 148)),
            contraction_us=float(params.get("contraction_us", 57.64)),
            total_tdma_us=float(params.get("total_tdma_us", 8.0)),
            fused_packed_sink=bool(params.get("fused_packed_sink", True)),
            standalone_pack_us=float(params.get("standalone_pack_us", 232.7)),
            task_count=int(params.get("task_count", 1)),
            dead_branch_retained=bool(params.get("dead_branch_retained", False)),
            isolated_boundary_task=bool(params.get("isolated_boundary_task", False)),
            base_block_us=float(params.get("base_block_us", 0.0)),
        ).total_us
    if law == "ve_stovrf_barrier":
        return fulaws.ve_stovrf_and_cf_barrier_us(
            m,
            int(params.get("blocks", 259)),
            use_sub_stovrf=bool(params.get("use_sub_stovrf", True)),
            runtime_if_after_block0=bool(params.get("runtime_if_after_block0", False)),
            cross_op_mutable_slab=bool(params.get("cross_op_mutable_slab", False)),
            slab_kib=float(params.get("slab_kib", 196.0)),
            base_mlp_us=float(params.get("base_mlp_us", 0.0)),
        ).total_us
    if law == "broadcast_sram_write":
        return brlaws.hbm_broadcast_sram_write_us(
            m,
            int(params["dst_dm_bytes_per_cluster"]),
            mode=params.get("mode", "hbm_broadcast"),
            unique_hbm_bytes=int(params.get("unique_hbm_bytes", 1_048_576)),
            inner_row_bytes=int(params.get("inner_row_bytes", 512)),
            fanout_slices=int(params.get("fanout_slices", 32)),
            clusters=int(params.get("clusters", 2)),
        ).broadcast_us
    if law == "unaligned_store_rmw":
        return brlaws.unaligned_hbm_store_rmw_us(
            m,
            int(params.get("store_bytes", 0)),
            int(params.get("slice_run_bytes", 256)),
            residual_mode=params.get("residual_mode", "none"),
            use_fp8_weight_lookup=bool(params.get("use_fp8_weight_lookup", True)),
            weight_bytes=int(params.get("weight_bytes", 0)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "burst_stos_gather_contention":
        return brlaws.burst_stos_and_gather_contention_us(
            m,
            remaining_dram_to_s_us=float(params.get("remaining_dram_to_s_us", 0.0)),
            store_needs_burst=bool(params.get("store_needs_burst", False)),
            burst_overlaps_slab=bool(params.get("burst_overlaps_slab", False)),
            slab_count=int(params.get("slab_count", 1)),
            gather_dma_us=float(params.get("gather_dma_us", 0.0)),
            uncontended_stovrf_us=float(params.get("uncontended_stovrf_us", 0.0)),
            weighted_sum_us=float(params.get("weighted_sum_us", 0.0)),
            fold_us=float(params.get("fold_us", 0.0)),
            stovrf_overlaps_gather=bool(params.get("stovrf_overlaps_gather", False)),
            windows=int(params.get("windows", 1)),
            active_tiles=int(params.get("active_tiles", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "dp_pair_hybrid_layer":
        return brlaws.dp_pair_and_hybrid_layer_us(
            m,
            live_rows=int(params.get("live_rows", 8)),
            passes=int(params.get("passes", 4)),
            clusters=int(params.get("clusters", 2)),
            weight_bytes_per_layer=int(params.get("weight_bytes_per_layer", 0)),
            sharding=params.get("sharding", "dp_pair"),
            layers=int(params.get("layers", 1)),
            extra_envelope_chunks=int(params.get("extra_envelope_chunks", 0)),
            layer_kind=params.get("layer_kind", "none"),
            rows=int(params.get("rows", 256)),
            memset_removed=bool(params.get("memset_removed", True)),
            memset_waves=int(params.get("memset_waves", 0)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "zero_repack_moe":
        return mrlaws.zero_repack_moe_and_sync_us(
            m,
            routed_layers=int(params.get("routed_layers", 40)),
            decode_rows=int(params.get("decode_rows", 1280)),
            k256_waves=int(params.get("k256_waves", 1)),
            group_mode=params.get("group_mode", "group8_full"),
            hoist_widen_past_k256=bool(params.get("hoist_widen_past_k256", False)),
            interleave_gu=bool(params.get("interleave_gu", True)),
            split_wa_broadcast=bool(params.get("split_wa_broadcast", False)),
            if_guarded_peer_tail=bool(params.get("if_guarded_peer_tail", False)),
            hoist_peer_index=bool(params.get("hoist_peer_index", False)),
            hash_layers=int(params.get("hash_layers", 0)),
            single_slice_hash_prefix=bool(params.get("single_slice_hash_prefix", False)),
            route_hidden_packed=bool(params.get("route_hidden_packed", False)),
            packed_reload_saving_us_per_layer=float(
                params.get("packed_reload_saving_us_per_layer", 21.333)
            ),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "moe_supergroup_cliff":
        return mrlaws.moe_supergroup_cliff_us(
            m,
            min_waves=int(params["min_waves"]),
            max_waves=int(params["max_waves"]),
            active_experts=int(params["active_experts"]),
            live_rows=int(params["live_rows"]),
            layers=int(params.get("layers", 40)),
            balanced_routing=bool(params.get("balanced_routing", True)),
            base_step_us=float(params.get("base_step_us", 72_882.35)),
        ).total_us
    if law == "pcie_prologue_compressor":
        return mrlaws.pcie_prologue_and_compressor_wave_us(
            m,
            hash_layers=int(params.get("hash_layers", 3)),
            decouple_paired_pcie=bool(params.get("decouple_paired_pcie", False)),
            has_pcie_wait=bool(params.get("has_pcie_wait", False)),
            early_shared_in_prologue=bool(params.get("early_shared_in_prologue", False)),
            use_ctx_net_delta=bool(params.get("use_ctx_net_delta", False)),
            hoist_prompt_relay_before_fold=bool(
                params.get("hoist_prompt_relay_before_fold", False)
            ),
            wide_comp_wave1_layers=int(params.get("wide_comp_wave1_layers", 0)),
            narrow_comp_layers=int(params.get("narrow_comp_layers", 0)),
            skip_swa_wave1_and_prewiden=bool(params.get("skip_swa_wave1_and_prewiden", False)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "switch_ring_bcast":
        return pflaws.switch_ring_broadcast_vs_stos_us(
            m,
            int(params.get("payload_bytes", 524_288)),
            ring_size=int(params.get("ring_size", 256)),
            packets=int(params.get("packets", 128)),
            use_custom_broadcast=bool(params.get("use_custom_broadcast", True)),
            groups_per_layer=float(params.get("groups_per_layer", 1.0)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "hidden_contraction_gather":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                pflaws.hidden_contraction_and_subburst_gather_us(
                    m,
                    weight_bytes=int(params.get("weight_bytes", 8_388_608)),
                    contraction_us=float(params.get("contraction_us", 4.81)),
                    gather_rows=int(params.get("gather_rows", 64)),
                    row_bytes=int(params.get("row_bytes", 2_048)),
                    prequant_dm_copy_us=float(params.get("prequant_dm_copy_us", 0.0)),
                    scale_gather_rows=int(params.get("scale_gather_rows", 0)),
                    scale_row_bytes=int(params.get("scale_row_bytes", 32)),
                    groups_per_layer=float(params.get("groups_per_layer", 1.0)),
                    base_us=float(params.get("base_us", 0.0)),
                ),
                field,
            )
        )
    if law == "pdma_shared_fifo":
        return pflaws.pdma_shared_tdma_fifo_us(
            m,
            pdma_bytes_per_dir=int(params.get("pdma_bytes_per_dir", 524_288)),
            preloaded_main_us=float(params.get("preloaded_main_us", 11.22)),
            post_pdma_tdma_us=float(params.get("post_pdma_tdma_us", 9.82)),
            half_streamed=bool(params.get("half_streamed", True)),
            preload_before_pdma=bool(params.get("preload_before_pdma", True)),
            layers=int(params.get("layers", 1)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "shared_hbm_bcast_tile":
        return pflaws.shared_hbm_bcast_and_burst_tile_us(
            m,
            metadata_clusters=int(params.get("metadata_clusters", 1)),
            kept_cols=int(params.get("kept_cols", 128)),
            dtype_bytes=int(params.get("dtype_bytes", 2)),
            pass_halves=int(params.get("pass_halves", 4)),
            quantized_gate_mul=bool(params.get("quantized_gate_mul", False)),
            base_us=float(params.get("base_us", 0.0)),
        ).total_us
    if law == "four_chip_routed_scaling":
        return pflaws.four_chip_routed_layer_scaling_us(
            m,
            live_groups_per_chip=int(params.get("live_groups_per_chip", 16)),
            router_mode=params.get("router_mode", "sparse_index"),
            total_layers=int(params.get("total_layers", 1)),
            dense_history_layers=int(params.get("dense_history_layers", 0)),
            window_table_layers=int(params.get("window_table_layers", 0)),
            rolled_step=bool(params.get("rolled_step", False)),
        ).total_us
    if law == "packed_down_slice_merge":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                mblaws.packed_down_and_slice_merge_us(
                    m,
                    dst_dm_bytes_per_cluster=int(params.get("dst_dm_bytes_per_cluster", 8_388_608)),
                    packed_down=bool(params.get("packed_down", True)),
                    src_parts=int(params.get("src_parts", 32)),
                    dst_parts=int(params.get("dst_parts", 16)),
                    merge_bytes_per_cluster=int(params.get("merge_bytes_per_cluster", 262_144)),
                    inner_bytes=int(params.get("inner_bytes", 256)),
                    rows=int(params.get("rows", 256)),
                    read_parts=int(params.get("read_parts", 32)),
                    base_us=float(params.get("base_us", 0.0)),
                ),
                field,
            )
        )
    if law == "tdma_replica_bcast":
        return mblaws.tdma_slice_bcast_replica_us(
            m,
            src_hbm_bytes=int(params["src_hbm_bytes"]),
            dst_dm_bytes_per_cluster=int(params["dst_dm_bytes_per_cluster"]),
            broadcast_replicas=int(params["broadcast_replicas"]),
            burst_bytes=int(params.get("burst_bytes", 32_768)),
        ).bcast_us
    if law == "index_select_tradeoff":
        field = str(params.get("metric", "wave_us"))
        return float(
            getattr(
                mblaws.index_select_slice_tradeoff_us(
                    m,
                    active_slices=int(params.get("active_slices", 8)),
                    tokens_per_slice=int(params.get("tokens_per_slice", 512)),
                    rows_per_cluster=int(params.get("rows_per_cluster", 32)),
                    heads=int(params.get("heads", 4)),
                    head_dim=int(params.get("head_dim", 128)),
                    q_src_bytes=int(params.get("q_src_bytes", 32_768)),
                    w_src_bytes=int(params.get("w_src_bytes", 1_024)),
                    waves=int(params.get("waves", 1)),
                ),
                field,
            )
        )
    if law == "supergroup_hybrid_step":
        return mblaws.cluster_parallel_supergroup_and_hybrid_step_us(
            m,
            block_kind=params.get("block_kind", "rolled_hybrid_step"),
            rows=int(params.get("rows", 256)),
            live_rows=int(params["live_rows"]) if "live_rows" in params else None,
            min_waves=int(params.get("min_waves", 1)),
            max_waves=int(params.get("max_waves", 1)),
            active_experts=int(params.get("active_experts", 256)),
            pair_groups=int(params.get("pair_groups", 16)),
            monotone_supergroup_guard=bool(params.get("monotone_supergroup_guard", True)),
            padding_keys_masked=bool(params.get("padding_keys_masked", True)),
            balanced_routing=bool(params.get("balanced_routing", True)),
            recurrence_layers=int(params.get("recurrence_layers", 30)),
            sparse_attn_layers=int(params.get("sparse_attn_layers", 10)),
            rolled_step=bool(params.get("rolled_step", True)),
        ).total_us
    if law == "fp8_dpe_trf":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                drlaws.fp8_dpe_rate_and_trf_bank_us(
                    m,
                    k_slice=int(params.get("k_slice", 64)),
                    rows=int(params.get("rows", 192)),
                    trf_reuse=int(params.get("trf_reuse", 4)),
                    trf_a_kib=float(params.get("trf_a_kib", 24.0)),
                    trf_b_kib=float(params.get("trf_b_kib", 24.0)),
                    land_burst_bytes=int(params.get("land_burst_bytes", 256)),
                    is_down_proj=bool(params.get("is_down_proj", False)),
                    use_pipe_state=bool(params.get("use_pipe_state", True)),
                    groups_per_layer=int(params.get("groups_per_layer", 4)),
                    layers=int(params.get("layers", 40)),
                ),
                field,
            )
        )
    if law == "switch_slice0_hop":
        field = str(params.get("metric", "switch_us"))
        return float(
            getattr(
                drlaws.switch_slice0_ring_hop_us(
                    m,
                    int(params["payload_bytes"]),
                    slice0=int(params.get("slice0", 1)),
                    groups_per_layer=int(params.get("groups_per_layer", 4)),
                    layers=int(params.get("layers", 1)),
                    base_us=float(params.get("base_us", 0.0)),
                ),
                field,
            )
        )
    if law == "stos_fanout_multicast":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                drlaws.stos_fanout_vs_hbm_multicast_us(
                    m,
                    fanout=int(params.get("fanout", 32)),
                    src_slices=int(params.get("src_slices", 32)),
                    live_rows=int(params.get("live_rows", 16)),
                    active_experts=int(params.get("active_experts", 38)),
                    use_hbm_multicast=bool(params.get("use_hbm_multicast", True)),
                    layers=int(params.get("layers", 48)),
                ),
                field,
            )
        )
    if law == "row_group_dup":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                edlaws.row_group_weight_duplication_us(
                    m,
                    read_row_groups=int(params.get("read_row_groups", 2)),
                    live_rows=int(params.get("live_rows", 1)),
                    layers=int(params.get("layers", 48)),
                    sites_per_layer=int(params.get("sites_per_layer", 2)),
                ),
                field,
            )
        )
    if law == "expert_dispatch_sg":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                edlaws.single_expert_dispatch_vs_supergroup_us(
                    m,
                    mode=params.get("mode", "single_expert_kept_dm"),
                    active_experts=int(params.get("active_experts", 119)),
                    live_rows=int(params.get("live_rows", 128)),
                    shared_trf_qsa=bool(params.get("shared_trf_qsa", True)),
                    layers=int(params.get("layers", 48)),
                ),
                field,
            )
        )
    if law == "prefix_tier_ep4_skew":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                edlaws.prefix_tier_and_ep4_skew_us(
                    m,
                    sharding=params.get("sharding", "tp4_e8"),
                    regime=params.get("regime", "decode_4d"),
                    ep_placement=params.get("ep_placement", "strided"),
                    e_global=int(params.get("e_global", 64)),
                    standalone_1l_serving=bool(params.get("standalone_1l_serving", True)),
                    dual_switch_pcie=bool(params.get("dual_switch_pcie", True)),
                    layers=int(params.get("layers", 40)),
                ),
                field,
            )
        )
    if law == "tp2_decode_items":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                dslaws.tp2_small_batch_collective_and_items_us(
                    m,
                    workload=params.get("workload", "decode"),
                    live_rows=int(params.get("live_rows", 1)),
                    context_len=int(params.get("context_len", 1_536)),
                    use_1hop_bf16_reduce=bool(params.get("use_1hop_bf16_reduce", True)),
                    use_fused_ar_norm=bool(params.get("use_fused_ar_norm", True)),
                    use_small_rms_norm=bool(params.get("use_small_rms_norm", True)),
                    use_paged_items_lut=bool(params.get("use_paged_items_lut", True)),
                    use_c0_dp_small=bool(params.get("use_c0_dp_small", True)),
                    layers=int(params.get("layers", 40)),
                ),
                field,
            )
        )
    if law == "gather_drain_splitk":
        field = str(params.get("metric", "total_us"))
        return float(
            getattr(
                dslaws.fixed_schedule_gather_drain_and_splitk_us(
                    m,
                    gather_plus_bias_us=float(params.get("gather_plus_bias_us", 61.41)),
                    qk_softmax_prefix_us=float(params.get("qk_softmax_prefix_us", 20.30)),
                    weighted_sum_us=float(params.get("weighted_sum_us", 12.0)),
                    fold_us=float(params.get("fold_us", 2.0)),
                    sub_stovrf_present=bool(params.get("sub_stovrf_present", False)),
                    defer_load_packed=bool(params.get("defer_load_packed", False)),
                    order_source_graph=bool(params.get("order_source_graph", True)),
                    live_rows=int(params.get("live_rows", 128)),
                    rest_windows=int(params.get("rest_windows", 7)),
                    win_slot=int(params.get("win_slot", 1)),
                    layers=int(params.get("layers", 64)),
                ),
                field,
            )
        )
    if law == "stos_8x_passes2":
        field = str(params.get("metric", "step_64l_us"))
        return float(
            getattr(
                dslaws.broadcast_stos_8x_and_passes2_invariance_us(
                    m,
                    in_dm_mode=params.get("in_dm_mode", "direct_p32"),
                    swiglu_slice_bytes=int(params.get("swiglu_slice_bytes", 4_352)),
                    use_1hop_ar_norm=bool(params.get("use_1hop_ar_norm", True)),
                    passes=int(params.get("passes", 2)),
                    reorder_store_half_before_slab1=bool(
                        params.get("reorder_store_half_before_slab1", False)
                    ),
                    live_rows=int(params.get("live_rows", 1)),
                    layers=int(params.get("layers", 64)),
                ),
                field,
            )
        )
    if law == "pcie_prefix_bcast4":
        return pflaws.pcie_prefix_bcast4_us(
            m,
            int(params["payload_bytes"]),
            live_rows=int(params["live_rows"]),
            concurrent_ic_tdma_us=float(params.get("concurrent_ic_tdma_us", 0.0)),
        ) + float(params.get("loop_barrier_us", 0.0))
    if law == "sram_pe_bcast":
        return pflaws.sram_pe_bcast_us(
            m, int(params["nbytes"]), src_pes=int(params.get("src_pes", 1))
        )
    if law == "strided_store_128b":
        nb, rb = int(params["nbytes"]), int(params["run_bytes"])
        u = laws.store(m, nb, rb)
        return (
            max(u, translayout.strided_shatter_us(m, nb, rb, m.store_launch_us)) if rb < 256 else u
        )
    if law == "cross_cluster_stos":
        nb, sr, dr = int(params["nbytes"]), int(params["src_run"]), int(params["dst_run"])
        src = ShapeTemplate(
            Space.DM,
            "bf16",
            (("Rows", 128), ("Width", 6144)),
            (AxisCut("Width", 2, "cluster"), AxisCut("Width", 16, "slice")),
            512,
            sr,
            False,
            nb,
        )
        dst = ShapeTemplate(
            Space.DM,
            "bf16",
            (("Rows", 128), ("Width", 6144)),
            (AxisCut("Rows", 2, "cluster"), AxisCut("Width", 16, "slice")),
            512,
            dr,
            False,
            nb,
        )
        opt = translayout.resolve(src, dst, m, mode=str(params["mode"]))
        assert opt is not None
        return opt.total_us
    if law == "mcast_ov_dm":
        wb, mc = int(params["window_bytes"]), int(params["mcast"])
        dm_b = wb * mc
        bw_sc = m.stream_tbps / 1.40
        ov = (
            dm_b / (attend_shared.MCAST_OV_DM_TBPS * bw_sc * 1e6)
            if (mc >= 16 and dm_b >= 16_777_216)
            else dm_b / (attend_shared.DIRECT_MCAST_TBPS * bw_sc * 1e6)
        )
        return max(float(params.get("comp_us", 0.0)), ov)
    if law == "hbm_mcast_allgather":
        rows, nb = int(params["rows"]), int(params["nbytes"])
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
        opt = translayout.resolve(src, dst, m, mode=str(params["mode"]))
        assert opt is not None
        return opt.total_us
    if law == "bcast2_burst_frontier":
        sc = m.pcie_upstream_gbps / 45.90
        bw = (
            peer_modes.bcast2_burst_gbps(
                int(params["burst_bytes"]),
                int(params["live_slices"]),
                int(params.get("bursts_per_slice", 1)),
            )
            * sc
        )
        return int(params["payload_bytes"]) / (bw * 1_000.0)
    if law == "moe_paircl_crossover":
        specs = moe_modes.paircl_moe_specs(
            m,
            int(params["active_experts"]),
            int(params["groups"]),
            int(params["rows"]),
            int(params["weight_bytes"]),
            int(params.get("active_groups", 0)),
            blockwise_active=bool(params.get("blockwise_active", False)),
        )
        hit = next(s for s in specs if s.name == str(params["mode"]))
        return hit.dur_us
    if law == "flash_fixed_base":
        return eval_fixed_base(m, params)
    if law == "outcl_wave_crossover":
        return stage_modes.outcl_wave_us(
            m,
            int(params["weight_bytes"]),
            int(params["local_rows"]),
            outcl=bool(params["outcl"]),
        )
    if law == "conj_rot_cost":
        return stage_modes.conj_rot_us(
            m, int(params["rows"]), precomputed=bool(params["precomputed"])
        )
    if law == "tdma_ring_preload":
        hb = int(params["hbm_bytes"])
        base = laws.gather(m, hb, trusted=True)
        port = DmPortMode.TDMA_RING_CONTEND if bool(params["contend"]) else DmPortMode.NONE
        st = (TimelineStep("preload", Engine.DMA, base, (), 0, hb, dm_port=port),)
        return simulate_timeline(st, m).makespan_us
    if law == "router_plan_dm_fusion":
        live = int(params["live_rows"])
        op = Op(
            "rp",
            "route_plan",
            OpRole.OTHER,
            (0,),
            (1,),
            attrs=FrozenMapping({"router_plan_dm_fused": True}),
        )
        tpl = (ShapeTemplate(Space.DM, "bf16", (("Rows", live),), (), 512, 256, False, live * 256),)
        cands = stage_modes.plan_dm_modes(op, tpl, tpl, (0,), live, m)
        nm = "route_plan_dm_fused" if bool(params["fused"]) else "route_plan_hbm_staged"
        return next(c for c in cands if c.name == nm).cp_us()
    if law == "dm_staged_row_copy":
        return dmalaws.row_stage_us(
            m,
            int(params["nbytes"]),
            int(params["stage_burst"]),
            active_slices=int(params.get("active_slices", 256)),
        )
    if law == "xcluster_bcast_stage":
        tb = int(params["tile_bytes"])
        bc_u = laws.pcie_pair(m, tb)
        own_u = laws.store(m, tb, 256, active_slices=512) + laws.gather(m, tb, trusted=True)
        if bool(params["direct_dm_view"]):
            steps = (
                TimelineStep("bcast2", Engine.COLLECTIVE, bc_u, (), tb),
                TimelineStep(
                    "xcl_dm",
                    Engine.DMA,
                    own_u,
                    (),
                    0,
                    tb,
                    dm_port=DmPortMode.SRAM_XCLUSTER,
                    sram_write_bytes=tb,
                ),
            )
        else:
            steps = (
                TimelineStep("bcast2", Engine.COLLECTIVE, bc_u, (), tb),
                TimelineStep("own_hbm", Engine.DMA, own_u, (), 0, tb),
            )
        return simulate_timeline(steps, m).makespan_us
    if law == "residual_dm_carry":
        return stage_modes.residual_carry_us(
            m, int(params["nbytes"]), dm_fused=bool(params["dm_fused"])
        )
    if law == "index_select_dispatch":
        w, it, calls = int(params["waves"]), int(params["iters"]), int(params.get("calls", 1))
        st = (
            TimelineStep(
                "index_select",
                Engine.DMA,
                0.0,
                (),
                dispatch=DispatchSpec(DispatchKind.INDEX_SELECT, waves=w, iters=it, calls=calls),
            ),
        )
        return simulate_timeline(st, m).makespan_us
    if law == "slot_combine_dispatch":
        hb, blks = int(params["hbm_bytes"]), int(params["blocks"])
        st = (
            TimelineStep(
                "slot_combine",
                Engine.DMA,
                0.0,
                (),
                0,
                hb,
                dispatch=DispatchSpec(DispatchKind.SLOT_COMBINE, blocks=blks),
            ),
        )
        return simulate_timeline(st, m).makespan_us
    if law == "plan_onesl_dispatch":
        bw = float(params["base_work_us"])
        disp, act = int(params["dispatches"]), int(params["active_slices"])
        hb = int(params.get("hbm_bytes", 0))
        st = (
            TimelineStep(
                "plan_onesl",
                Engine.MAIN,
                0.0,
                (),
                0,
                hb,
                dispatch=DispatchSpec(
                    DispatchKind.PLAN_ONESL,
                    dispatches=disp,
                    active_slices=act,
                    base_work_us=bw,
                ),
            ),
        )
        return simulate_timeline(st, m).makespan_us
    raise AssertionError(f"unknown ranking law: {law}")


def test_diagnose_gate() -> None:
    """Four-term telescoping decomposes to zero residual and gates Amdahl violations."""
    p_patch = diagnose.Phase("proj", 100.0, 110.0, 160.0, 165.0, 168.0, noise=2.0)
    p_mre = diagnose.Phase("sync", 100.0, 110.0, 115.0, 185.0, 190.0, noise=2.0)
    p_cal = diagnose.Phase("law", 100.0, 110.0, 120.0, 125.0, 210.0, noise=2.0)
    p_stop = diagnose.Phase("tight", 100.0, 102.0, 103.0, 104.0, 104.5, noise=2.0)
    p_floor = diagnose.Phase("bad_floor", 200.0, 210.0, 220.0, 225.0, 180.0, noise=2.0)
    p_noisy = diagnose.Phase("noisy", 100.0, 110.0, 160.0, 165.0, 168.0, trusted=False)

    for phase in (p_patch, p_mre, p_cal, p_stop, p_floor, p_noisy):
        assert phase.gap().residual(phase) == pytest.approx(0.0, abs=1e-9)

    assert p_patch.diagnose().action == diagnose.Action.PATCH
    assert p_mre.diagnose().action == diagnose.Action.MRE
    assert p_cal.diagnose().action == diagnose.Action.CALIBRATE
    assert p_stop.diagnose().action == diagnose.Action.STOP
    assert p_floor.diagnose().action == diagnose.Action.CONTRADICTED
    assert p_noisy.diagnose().action == diagnose.Action.UNTRUSTED

    # Amdahl gate: 4.1 ms front (floor 2.0 ms -> ceiling 2.1 ms) rejects an 8.0 ms claim.
    front = diagnose.Phase("front", 2000.0, 2100.0, 3900.0, 4000.0, 4100.0, noise=20.0)
    tail = diagnose.Phase("tail", 5000.0, 5100.0, 5100.0, 5100.0, 5100.0, noise=10.0)
    drop = diagnose.Phase("drop", 100.0, 120.0, 300.0, 310.0, 320.0, trusted=False)
    step = diagnose.Step.run((front, tail, drop))
    assert step.targets[0].name == "front"
    assert step.finding("tail") is not None
    assert step.finding("absent") is None
    assert step.contradicted

    rej = step.admit(("front",), 8000.0)
    assert not rej.admitted and rej.status == diagnose.Admission.AMDAHL
    assert rej.ceiling == pytest.approx(2100.0)

    # Duplicate target names cannot inflate the physical ceiling.
    dup = step.admit(("front", "front", "front"), 3000.0)
    assert dup.status == diagnose.Admission.AMDAHL
    assert dup.targets == ("front",)

    ok = step.admit(("front",), 1800.0)
    assert ok.admitted and ok.status == diagnose.Admission.OK
    assert step.admit(("drop",), 50.0).status == diagnose.Admission.UNTRUSTED
    assert step.admit(("missing",), 50.0).status == diagnose.Admission.UNKNOWN


def test_liveness_rules() -> None:
    """TCB liveness check catches reuse overlap, 17-slot SRAM, 640-B scatter, and DMN > 128."""
    bad_reuse = (
        liveness.Slot("acc_m", 4096, born=0, last=3),
        liveness.Slot("new_m", 4096, born=2, last=5, prev="acc_m"),
    )
    v_reuse = liveness.Check.verify(slots=bad_reuse)
    assert not v_reuse.passed
    assert any(v.rule == liveness.Rule.REUSE for v in v_reuse.violations)

    good_reuse = (
        liveness.Slot("acc_m", 4096, born=0, last=3),
        liveness.Slot("new_m", 4096, born=4, last=6, prev="acc_m"),
    )
    assert liveness.Check.verify(slots=good_reuse).passed

    tiny_17 = tuple(liveness.Slot(f"t{i}", 64, born=0, last=2) for i in range(17))
    v_sram = liveness.Check.verify(slots=tiny_17)
    assert not v_sram.passed and v_sram.peak == 17
    assert any(v.rule == liveness.Rule.SRAM for v in v_sram.violations)

    v_scat = liveness.Check.verify(scatters=(liveness.Scatter("bad", 640),))
    assert not v_scat.passed
    assert any(v.rule == liveness.Rule.SCATTER for v in v_scat.violations)
    assert liveness.Check.verify(scatters=(liveness.Scatter("good", 1280),)).passed

    v_dmn = liveness.Check.verify(broadcasts=(liveness.Broadcast("wide", 64, 4, intra=True),))
    assert not v_dmn.passed
    assert any(v.rule == liveness.Rule.DMN for v in v_dmn.violations)
    assert liveness.Check.verify(broadcasts=(liveness.Broadcast("ok", 32, 4, intra=True),)).passed
    assert liveness.Check.verify(
        broadcasts=(liveness.Broadcast("cross", 64, 4, intra=False),)
    ).passed


def test_ranking_campaign() -> None:
    """Ranking catches flipped ordering and Campaign enforces completeness and image digest."""
    ok_pair = ratchet.Pair(
        "p1", ratchet.Arm("fast", 100.0, 98.0), ratchet.Arm("slow", 150.0, 148.0), noise=2.0
    )
    flip_pair = ratchet.Pair(
        "p2", ratchet.Arm("fast", 100.0, 160.0), ratchet.Arm("slow", 150.0, 140.0), noise=2.0
    )
    tied_pair = ratchet.Pair(
        "p3", ratchet.Arm("a", 100.0, 110.0), ratchet.Arm("b", 102.0, 95.0), noise=3.0
    )

    r_ok = ratchet.Ranking.check((ok_pair, tied_pair))
    assert r_ok.passed and r_ok.status == ratchet.RankStatus.OK
    assert r_ok.tied == ("p3",)

    r_flip = ratchet.Ranking.check((ok_pair, flip_pair))
    assert not r_flip.passed and r_flip.status == ratchet.RankStatus.FLIPPED
    assert len(r_flip.flips) == 1 and r_flip.flips[0].id == "p2"

    r_tied = ratchet.Ranking.check((tied_pair,))
    assert r_tied.passed and r_tied.status == ratchet.RankStatus.TIED

    targets = (
        ratchet.Target("b1_s1", ref=10.0, scale=1.0),
        ratchet.Target("b64_s1", ref=20.0, scale=0.5),
    )
    samples = (
        ratchet.Sample("b1_s1", value=10.0, digest="sha_a"),
        ratchet.Sample("b64_s1", value=32.0, digest="sha_a"),
    )
    g_ok = ratchet.Campaign.grade(targets, samples)
    assert g_ok.complete and g_ok.status == ratchet.GridStatus.COMPLETE
    assert g_ok.grades[0].ratio == pytest.approx(1.0)
    assert g_ok.grades[1].ratio == pytest.approx(40.0 / 32.0)

    g_inc = ratchet.Campaign.grade(targets, samples[:1])
    assert not g_inc.complete and g_inc.status == ratchet.GridStatus.INCOMPLETE
    assert g_inc.missing == ("b64_s1",)

    g_mis = ratchet.Campaign.grade(
        targets,
        (
            ratchet.Sample("b1_s1", value=10.0, digest="sha_a"),
            ratchet.Sample("b64_s1", value=32.0, digest="sha_b"),
        ),
    )
    assert not g_mis.complete and g_mis.status == ratchet.GridStatus.MISMATCH
    assert g_mis.mismatched == ("b64_s1",)


def test_calibration_corpus() -> None:
    """Live scheduler physics laws satisfy every span, window, and ranking pair in corpus."""
    raw = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    m = Machine()

    spans = tuple(
        SpanCheck.evaluate(
            entry["name"],
            eval_span(m, entry["law"], entry["params"]),
            float(entry["span"]),
            noise_us=float(entry["noise"]),
            wait_free=bool(entry["wait_free"]),
        )
        for entry in raw["spans"]
    )
    windows = tuple(
        WindowSample(
            entry["name"],
            eval_window(m, entry["law"], entry["params"]),
            float(entry["measured"]),
            noise_us=float(entry["noise"]),
        )
        for entry in raw["windows"]
    )
    pairs = tuple(
        ratchet.Pair(
            id=entry["id"],
            win=ratchet.Arm(
                entry["win"]["tag"],
                float(entry["win"]["silicon"]),
                eval_arm(m, entry["law"], entry["win"]["params"], True),
            ),
            lose=ratchet.Arm(
                entry["lose"]["tag"],
                float(entry["lose"]["silicon"]),
                eval_arm(m, entry["law"], entry["lose"]["params"], False),
            ),
            noise=float(entry["noise"]),
        )
        for entry in raw["pairs"]
    )
    verdict = ratchet.Corpus.verify(spans=spans, windows=windows, pairs=pairs)
    assert verdict.passed, (
        f"corpus ratchet failed: spans={verdict.spans}, "
        f"windows={verdict.windows}, ranking={verdict.ranking}"
    )
    assert len(spans) == 357 and not verdict.spans
    assert verdict.windows is not None and len(verdict.windows.windows) == 241
    assert verdict.windows.wape <= 0.015
    # Verify per-layer sub-corpus WAPE independently so whole-step windows cannot mask drift.
    assert WindowCheck.evaluate(windows[:23]).wape <= 0.015
    assert verdict.ranking is not None and len(verdict.ranking.pairs) == 473
    assert not verdict.ranking.flips and not verdict.ranking.tied


def test_envelope_tax() -> None:
    """Unfilled static-envelope detector charges zero tax when full-gated and catches ungated."""
    live256 = ratchet.Envelope(256, 1, 256, 16_210.0, host_us=10_820.0, mode=ratchet.GateMode.FULL)
    live1024 = ratchet.Envelope(
        1024, 1, 256, 16_210.0, host_us=10_820.0, mode=ratchet.GateMode.FULL
    )
    unlived = ratchet.Envelope(
        1024, 1, 256, 16_210.0, host_us=10_820.0, mode=ratchet.GateMode.UNGATED
    )
    filled = ratchet.Envelope(
        1024, 1024, 256, 16_210.0, host_us=10_820.0, mode=ratchet.GateMode.UNGATED
    )

    assert live256.tax_us() == 0.0 and not live256.violates
    assert live1024.tax_us() == 0.0 and not live1024.violates
    assert live1024.total_us(8_160.0) == pytest.approx(24_370.0)
    assert unlived.violates and unlived.wasted_chunks == 3
    assert unlived.tax_us() == pytest.approx(81_090.0)
    assert unlived.total_us(8_160.0) == pytest.approx(105_460.0)
    assert filled.tax_us() == 0.0 and not filled.violates


def test_commit_gate() -> None:
    """CommitOnly gating prices static fetch tax strictly between full-gated and ungated."""
    full = ratchet.Envelope(
        1024, 1, 256, 16_210.0, host_us=10_820.0, fetch_us=3_100.0, mode=ratchet.GateMode.FULL
    )
    commit = ratchet.Envelope(
        1024,
        1,
        256,
        16_210.0,
        host_us=10_820.0,
        fetch_us=3_100.0,
        mode=ratchet.GateMode.COMMIT_ONLY,
    )
    raw = ratchet.Envelope(
        1024, 1, 256, 16_210.0, host_us=10_820.0, fetch_us=3_100.0, mode=ratchet.GateMode.UNGATED
    )
    default_commit = ratchet.Envelope(1024, 1, 256, 16_210.0, mode=ratchet.GateMode.COMMIT_ONLY)
    filled = ratchet.Envelope(
        1024, 1024, 256, 16_210.0, fetch_us=3_100.0, mode=ratchet.GateMode.COMMIT_ONLY
    )

    assert full.total_us(8_160.0) < commit.total_us(8_160.0) < raw.total_us(8_160.0)
    assert commit.total_us(8_160.0) == pytest.approx(33_670.0)
    assert commit.violates and default_commit.violates
    assert default_commit.tax_us() == pytest.approx(3 * 0.2 * 16_210.0)
    assert filled.tax_us() == 0.0 and not filled.violates


def test_commit_batches() -> None:
    """CommitOnly fetch tax spans +9.3..25.5 ms across sparse decode batches inside R=1024."""
    b1 = ratchet.Envelope(
        1024, 1, 256, 16_210.0, fetch_us=3_100.0, mode=ratchet.GateMode.COMMIT_ONLY
    )
    b64 = ratchet.Envelope(
        1024, 64, 256, 38_020.0, fetch_us=8_133.0, mode=ratchet.GateMode.COMMIT_ONLY
    )
    b128 = ratchet.Envelope(
        1024, 128, 256, 62_310.0, fetch_us=8_510.0, mode=ratchet.GateMode.COMMIT_ONLY
    )

    assert 9_000.0 <= b1.tax_us() <= 9_600.0
    assert 24_000.0 <= b64.tax_us() <= 24_800.0
    assert 25_000.0 <= b128.tax_us() <= 26_000.0


def test_envelope_invalid() -> None:
    """Envelope rejects invalid row bounds, chunk sizes, and negative or non-finite timings."""
    with pytest.raises(ValueError, match="envelope requires"):
        ratchet.Envelope(256, 512, 256, 10.0)
    with pytest.raises(ValueError, match="envelope requires"):
        ratchet.Envelope(256, 1, 0, 10.0)
    with pytest.raises(ValueError, match="nonnegative"):
        ratchet.Envelope(256, 1, 256, -1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        ratchet.Envelope(256, 1, 256, 10.0, fetch_us=-1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        ratchet.Envelope(256, 1, 256, 10.0).total_us(-1.0)


def test_cli_gates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI diagnose and admit emit JSON verdicts with exit code 0 (pass) and 2 (reject)."""
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps(
            {
                "phases": [
                    {
                        "name": "front",
                        "floor": 2000.0,
                        "opt": 2100.0,
                        "cur": 3900.0,
                        "rlir": 4000.0,
                        "silicon": 4100.0,
                        "noise": 20.0,
                    }
                ],
                "targets": ["front"],
                "claimed": 1500.0,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["diagnose", str(good)]) == 0
    diag_out = json.loads(capsys.readouterr().out)
    assert diag_out["findings"][0]["action"] == "patch"
    assert diag_out["findings"][0]["gap"]["residual"] == 0.0

    assert cli_main(["admit", str(good)]) == 0
    admit_out = json.loads(capsys.readouterr().out)
    assert admit_out["admitted"] is True

    assert cli_main(["admit", str(good), "--claimed", "8000"]) == 2
    rej_out = json.loads(capsys.readouterr().out)
    assert rej_out["admitted"] is False and rej_out["status"] == "amdahl"

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "phases": [
                    {
                        "name": "broken",
                        "floor": 500.0,
                        "opt": 510.0,
                        "cur": 520.0,
                        "rlir": 530.0,
                        "silicon": 400.0,
                        "noise": 5.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["diagnose", str(bad)]) == 2
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["contradicted"] is True
    assert bad_out["findings"][0]["action"] == "contradicted"
