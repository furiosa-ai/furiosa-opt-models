"""Frozen RNGD hardware specification and strict JSON codec."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Any


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


@dataclass(frozen=True, slots=True)
class Machine:
    """Calibrated single-chip and multi-chip RNGD hardware parameters."""

    chips: int = 1
    clusters: int = 2
    engines: int = 8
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
    gather_128k_tbps: float = 0.965
    gather_64k_tbps: float = 0.824
    random_512b_gather_tbps: float = 0.720
    sub_strided_factor: float = 4.0
    sub_switch_slowdown: float = 4.0
    bank_conflict_512b_factor: float = 0.50
    burst_tbps: float = 0.512
    burst_fanout_slope: float = 0.3828125
    broadcast_load_start_us: float = 0.50
    broadcast_load_tbps: float = 0.31
    broadcast_load_slice_64k_us: float = 1.4
    gather_start_us: float = 0.9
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
    pair_chips: int = 2
    pcie_bidir_us_per_mib: float = 39.35
    # Dual-switch Gen5 x16 shared upstream bisection: 45.90 GB/s per {0,1}/{2,3} chip pair.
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
            if f.name == "tdma_ring_contention_us_per_mib":
                if not isfinite(val) or val < 0.0:
                    raise ValueError(f"{f.name} must be finite and nonnegative")
            elif not isfinite(val) or val <= 0.0:
                raise ValueError(f"{f.name} must be finite and positive")

    def with_chips(self, chips: int) -> Machine:
        return Machine(**{**self.to_dict(), "chips": chips})

    def to_dict(self) -> dict[str, int | float]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_json(cls, path_or_data: str | Path | Mapping[str, Any]) -> Machine:
        if isinstance(path_or_data, (str, Path)):
            raw: Any = json.loads(
                Path(path_or_data).read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite,
            )
        else:
            raw = path_or_data
        if not isinstance(raw, Mapping):
            raise ValueError("machine profile must be a JSON object")
        known = {f.name: f for f in fields(cls)}
        unknown = sorted(set(raw) - set(known))
        if unknown:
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
                    fval = float(val)
                except OverflowError as exc:
                    raise ValueError(f"{name} overflows float range") from exc
                if not isfinite(fval):
                    raise ValueError(f"{name} must be finite")
                parsed[name] = fval
        return cls(**parsed)
