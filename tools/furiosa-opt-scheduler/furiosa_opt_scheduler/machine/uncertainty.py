"""Hardware parameter uncertainty maps for monotone Machine.interval_pair scaling."""

from __future__ import annotations

UNCERTAINTY_FIELDS = frozenset(
    {
        "mac_rel_uncertainty",
        "dma_rel_uncertainty",
        "collective_rel_uncertainty",
        "switch_rel_uncertainty",
    }
)

NONNEG_FIELDS = frozenset(
    {
        "tdma_ring_contention_us_per_mib",
        "switch_ring_contention_us",
        "trf_write_contention_us",
        "sotrf_lowering_overhead_us",
        "sotrf_hazard_exposed_bcast_us",
        "cluster_split_prefix_penalty_40m_us",
        "multi_chip_sync_us",
        "loop_barrier_drain_us",
    }
)

RATE_UNCERTAINTY_MAP: dict[str, str] = {
    "macs_per_pe_us": "mac_rel_uncertainty",
    "main_values_ns": "mac_rel_uncertainty",
    "sub_bytes_ns": "mac_rel_uncertainty",
    "te_f8_bytes_per_cycle": "mac_rel_uncertainty",
    "gather_tbps": "dma_rel_uncertainty",
    "grouped_stream_tbps": "dma_rel_uncertainty",
    "stream_tbps": "dma_rel_uncertainty",
    "gather_128k_tbps": "dma_rel_uncertainty",
    "gather_64k_tbps": "dma_rel_uncertainty",
    "random_512b_gather_tbps": "dma_rel_uncertainty",
    "random_512b_paged_gather_tbps": "dma_rel_uncertainty",
    "burst_tbps": "dma_rel_uncertainty",
    "broadcast_load_tbps": "dma_rel_uncertainty",
    "dm_crosscluster_tbps": "dma_rel_uncertainty",
    "cross_cluster_dm_repl_tbps": "dma_rel_uncertainty",
    "dm_strided_256b_tbps": "dma_rel_uncertainty",
    "sram_tdma_tbps": "dma_rel_uncertainty",
    "pcie_upstream_gbps": "collective_rel_uncertainty",
}

LATENCY_UNCERTAINTY_MAP: dict[str, str] = {
    "tu_start_us": "mac_rel_uncertainty",
    "slab_us": "mac_rel_uncertainty",
    "stationary_us": "mac_rel_uncertainty",
    "broadcast_load_start_us": "dma_rel_uncertainty",
    "broadcast_load_slice_64k_us": "dma_rel_uncertainty",
    "tdma_bcast_all_slices_us": "dma_rel_uncertainty",
    "one_slice_load_us": "dma_rel_uncertainty",
    "gather_start_us": "dma_rel_uncertainty",
    "gather_issuer_hold_us": "dma_rel_uncertainty",
    "scatter_start_us": "dma_rel_uncertainty",
    "scatter_entry_us": "dma_rel_uncertainty",
    "pert_index_us": "dma_rel_uncertainty",
    "rmw128_us": "dma_rel_uncertainty",
    "store_launch_us": "dma_rel_uncertainty",
    "strided_128b_store_64k_us": "dma_rel_uncertainty",
    "strided_128b_read_64k_us": "dma_rel_uncertainty",
    "tdma_ring_contention_us_per_mib": "dma_rel_uncertainty",
    "tdma_shuffle_start_us": "dma_rel_uncertainty",
    "tdma_shuffle_us_per_mib": "dma_rel_uncertainty",
    "burst_8b_read_us": "dma_rel_uncertainty",
    "burst_8b_write_us": "dma_rel_uncertainty",
    "slice_tile_copy_us": "dma_rel_uncertainty",
    "cluster_split_prefix_penalty_40m_us": "dma_rel_uncertainty",
    "pcie_bidir_us_per_mib": "collective_rel_uncertainty",
    "pcie_hbm_contention_us_per_mib": "collective_rel_uncertainty",
    "pdma_hbm_bounce_us": "collective_rel_uncertainty",
    "multi_chip_sync_us": "collective_rel_uncertainty",
    "switch_hop_us": "switch_rel_uncertainty",
    "custom_broadcast_256_32k_us": "switch_rel_uncertainty",
    "cross_pe_bcast_us_per_mb": "switch_rel_uncertainty",
    "sub_custom_bcast_256_small_us": "switch_rel_uncertainty",
    "exposed_custom_bcast_256_us": "switch_rel_uncertainty",
    "switch_ring_contention_us": "switch_rel_uncertainty",
    "trf_write_contention_us": "switch_rel_uncertainty",
    "broadcast_start_us": "switch_rel_uncertainty",
    "broadcast_tick_us": "switch_rel_uncertainty",
    "broadcast1_start_us": "switch_rel_uncertainty",
    "broadcast1_tile_us": "switch_rel_uncertainty",
    "sotrf_lowering_overhead_us": "switch_rel_uncertainty",
    "sotrf_hazard_exposed_bcast_us": "switch_rel_uncertainty",
    "transpose_tick_us": "switch_rel_uncertainty",
    "inter_transpose_tick_us": "switch_rel_uncertainty",
    "sync_us": "switch_rel_uncertainty",
    "guarded_sync_us": "switch_rel_uncertainty",
    "cp_cmd_us": "switch_rel_uncertainty",
    "core_sync_us": "switch_rel_uncertainty",
    "core_imp_cmd_us": "switch_rel_uncertainty",
    "dm_prefix_ctrl_us": "switch_rel_uncertainty",
    "loop_barrier_drain_us": "switch_rel_uncertainty",
}
