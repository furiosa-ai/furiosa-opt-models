"""Frozen RNGD hardware specification and strict JSON codec."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from math import isfinite
from pathlib import Path
from typing import Any

UNCERTAINTY_FIELDS = frozenset(
    {
        "mac_rel_uncertainty",
        "dma_rel_uncertainty",
        "collective_rel_uncertainty",
        "switch_rel_uncertainty",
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
    "gather_start_us": "dma_rel_uncertainty",
    "gather_issuer_hold_us": "dma_rel_uncertainty",
    "scatter_start_us": "dma_rel_uncertainty",
    "scatter_entry_us": "dma_rel_uncertainty",
    "pert_index_us": "dma_rel_uncertainty",
    "rmw128_us": "dma_rel_uncertainty",
    "store_launch_us": "dma_rel_uncertainty",
    "tdma_ring_contention_us_per_mib": "dma_rel_uncertainty",
    "tdma_shuffle_start_us": "dma_rel_uncertainty",
    "tdma_shuffle_us_per_mib": "dma_rel_uncertainty",
    "burst_8b_read_us": "dma_rel_uncertainty",
    "burst_8b_write_us": "dma_rel_uncertainty",
    "slice_tile_copy_us": "dma_rel_uncertainty",
    "pcie_bidir_us_per_mib": "collective_rel_uncertainty",
    "pcie_hbm_contention_us_per_mib": "collective_rel_uncertainty",
    "pdma_hbm_bounce_us": "collective_rel_uncertainty",
    "switch_hop_us": "switch_rel_uncertainty",
    "custom_broadcast_256_32k_us": "switch_rel_uncertainty",
    "broadcast_start_us": "switch_rel_uncertainty",
    "broadcast_tick_us": "switch_rel_uncertainty",
    "broadcast1_start_us": "switch_rel_uncertainty",
    "broadcast1_tile_us": "switch_rel_uncertainty",
    "transpose_tick_us": "switch_rel_uncertainty",
    "inter_transpose_tick_us": "switch_rel_uncertainty",
    "sync_us": "switch_rel_uncertainty",
    "guarded_sync_us": "switch_rel_uncertainty",
    "cp_cmd_us": "switch_rel_uncertainty",
    "core_sync_us": "switch_rel_uncertainty",
    "core_imp_cmd_us": "switch_rel_uncertainty",
    "dm_prefix_ctrl_us": "switch_rel_uncertainty",
}


@dataclass(frozen=True, slots=True)
class MachineInterval:
    """Optimistic-lower and conservative-upper hardware parameter endpoints."""

    lo: Machine
    hi: Machine


@dataclass(frozen=True, slots=True)
class Machine:
    """Calibrated single-chip and multi-chip RNGD hardware parameters."""

    chips: int = 1
    clusters: int = 2
    engines: int = 8
    clock_ghz: float = 2.0
    slices_per_chip: int = 512
    sram_pages: int = 16
    sram_page_kib: int = 32
    dm_pages: int = 16
    dm_page_bytes: int = 16 * 1024 * 1024
    trf_total_kib: int = 64
    trf_half_kib: int = 32
    vrf_kib: float = 16.0
    vrf_cache_kib: float = 1.0
    macs_per_pe_us: float = 16_000_000 / 0.97
    main_values_ns: float = 4.0
    sub_bytes_ns: float = 7.76
    tu_start_us: float = 0.6
    gather_tbps: float = 1.005
    grouped_stream_tbps: float = 1.11
    stream_tbps: float = 1.40
    gather_128k_tbps: float = 0.965
    gather_64k_tbps: float = 0.824
    random_512b_gather_tbps: float = 0.720
    sub_strided_factor: float = 4.0
    sub_switch_slowdown: float = 4.0
    sub_switch_parity: float = 1.0
    local_to_trf_main_speedup: float = 3.0
    te_f8_max_in_rows: int = 8
    te_f8_bytes_per_cycle: float = 8.0
    ve_i32_reduce_width: int = 4
    bank_conflict_512b_factor: float = 0.50
    burst_tbps: float = 0.512
    burst_fanout_slope: float = 0.3828125
    broadcast_load_start_us: float = 0.50
    broadcast_load_tbps: float = 0.31
    broadcast_load_slice_64k_us: float = 1.4
    gather_start_us: float = 0.9
    gather_issuer_hold_us: float = 4.5
    scatter_start_us: float = 0.55
    scatter_entry_us: float = 0.019
    pert_index_us: float = 0.020
    slab_bytes: int = 32_768
    slab_us: float = 21.35
    stationary_us: float = 154.0 / 30.0
    switch_hop_us: float = 33.13 / 8192.0
    custom_broadcast_256_32k_us: float = 22.3
    flit_bytes: int = 32
    broadcast_start_us: float = 1.0
    broadcast_tick_us: float = 0.001
    broadcast1_start_us: float = 0.33
    broadcast1_tile_us: float = 0.064
    transpose_tick_us: float = 0.001
    inter_transpose_tick_us: float = 0.0077
    rmw128_us: float = 17.5
    store_launch_us: float = 0.50
    sync_us: float = 0.75
    guarded_sync_us: float = 5.7
    cp_cmd_us: float = 0.075
    core_sync_us: float = 1.56
    core_imp_cmd_us: float = 0.1
    dm_crosscluster_tbps: float = 0.160
    cross_cluster_dm_repl_tbps: float = 0.19
    dm_strided_256b_tbps: float = 0.25
    sram_tdma_tbps: float = 0.180
    pair_chips: int = 2
    pcie_bidir_us_per_mib: float = 39.35
    pcie_upstream_gbps: float = 45.90
    pcie_hbm_contention_us_per_mib: float = 0.55
    tdma_ring_contention_us_per_mib: float = 0.0
    tdma_shuffle_start_us: float = 1.0
    tdma_shuffle_us_per_mib: float = 32.8
    tdma_shuffle_max_bytes: int = 1_310_720
    tdma_shuffle_min_slice_bytes: int = 1280
    tdma_shuffle_unaligned_factor: float = 2.85
    pdma_hbm_bounce_us: float = 20.0
    burst_8b_read_us: float = 5.7
    burst_8b_write_us: float = 30.4
    dm_prefix_ctrl_us: float = 0.30
    slice_tile_copy_us: float = 12.0
    mac_rel_uncertainty: float = 0.03
    dma_rel_uncertainty: float = 0.05
    collective_rel_uncertainty: float = 0.06
    switch_rel_uncertainty: float = 0.05

    @property
    def pcie_upstream_us_per_mib(self) -> float:
        return 1_048_576.0 / (self.pcie_upstream_gbps * 1_000.0)

    @property
    def dm_bytes(self) -> int:
        return self.dm_pages * self.dm_page_bytes

    @property
    def sram_page_bytes(self) -> int:
        return self.sram_page_kib * 1024

    def __post_init__(self) -> None:
        if self.chips < 1 or self.clusters < 1 or self.engines % self.clusters != 0:
            raise ValueError("chips and clusters must be positive and divide engines")
        if self.slices_per_chip < 1 or self.slices_per_chip % self.engines != 0:
            raise ValueError("slices_per_chip must be a positive multiple of engines")
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, bool):
                raise ValueError(f"{f.name} must be numeric, not bool")
            if f.name in UNCERTAINTY_FIELDS:
                if not isfinite(val) or not (0.0 <= val < 1.0):
                    raise ValueError(f"{f.name} must lie in [0.0, 1.0)")
                continue
            lo_ok = val >= 0.0 if f.name == "tdma_ring_contention_us_per_mib" else val > 0.0
            if not isfinite(val) or not lo_ok:
                raise ValueError(f"{f.name} out of valid range")

    def with_chips(self, chips: int) -> Machine:
        return Machine(**{**self.to_dict(), "chips": chips})

    def interval_pair(self) -> MachineInterval:
        """Build optimistic-lower (lo) and conservative-upper (hi) endpoint machines."""
        lo_upd: dict[str, Any] = {}
        hi_upd: dict[str, Any] = {}
        for name, u_field in RATE_UNCERTAINTY_MAP.items():
            rel = float(getattr(self, u_field))
            val = float(getattr(self, name))
            lo_upd[name] = val / (1.0 - rel)
            hi_upd[name] = val / (1.0 + rel)
        for name, u_field in LATENCY_UNCERTAINTY_MAP.items():
            rel = float(getattr(self, u_field))
            val = float(getattr(self, name))
            lo_upd[name] = val * (1.0 - rel)
            hi_upd[name] = val * (1.0 + rel)
        for u_field in UNCERTAINTY_FIELDS:
            lo_upd[u_field] = 0.0
            hi_upd[u_field] = 0.0
        return MachineInterval(replace(self, **lo_upd), replace(self, **hi_upd))

    def to_dict(self) -> dict[str, int | float]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_json(cls, path_or_data: str | Path | Mapping[str, Any]) -> Machine:
        def reject(tok: str) -> Any:
            raise ValueError(f"non-finite JSON constant not allowed: {tok}")

        raw: Any = (
            json.loads(Path(path_or_data).read_text(encoding="utf-8"), parse_constant=reject)
            if isinstance(path_or_data, (str, Path))
            else path_or_data
        )
        if not isinstance(raw, Mapping):
            raise ValueError("machine profile must be a JSON object")
        known = {f.name: f for f in fields(cls)}
        if unknown := sorted(set(raw) - set(known)):
            raise ValueError(f"unknown machine fields: {', '.join(unknown)}")
        parsed: dict[str, Any] = {}
        for name, val in raw.items():
            if isinstance(val, bool):
                raise ValueError(f"{name} must be numeric, not bool")
            if type(known[name].default) is int:
                if type(val) is not int:
                    raise ValueError(f"{name} must be an integer")
                parsed[name] = val
            else:
                if not isinstance(val, (int, float)):
                    raise ValueError(f"{name} must be a number")
                try:
                    fv = float(val)
                except OverflowError as exc:
                    raise ValueError(f"{name} overflows float range") from exc
                if not isfinite(fv):
                    raise ValueError(f"{name} must be finite")
                parsed[name] = fv
        return cls(**parsed)
