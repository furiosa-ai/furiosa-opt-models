"""Frozen RNGD hardware specification and strict JSON codec."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from math import isfinite
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from .uncertainty import (
    LATENCY_UNCERTAINTY_MAP as LATENCY_UNCERTAINTY_MAP,
    NONNEG_FIELDS as NONNEG_FIELDS,
    RATE_UNCERTAINTY_MAP as RATE_UNCERTAINTY_MAP,
    UNCERTAINTY_FIELDS as UNCERTAINTY_FIELDS,
)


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
    dm_slice_bytes: int = 65_536
    trf_total_kib: int = 64
    trf_half_kib: int = 32
    vrf_kib: float = 16.0
    vrf_cache_kib: float = 1.0
    macs_per_pe_us: float = 16_000_000 / 0.97
    tu_min_m_rows: int = 16
    tu_min_n_cols: int = 32
    main_values_ns: float = 4.0
    sub_bytes_ns: float = 7.76
    tu_start_us: float = 0.6
    gather_tbps: float = 1.005
    grouped_stream_tbps: float = 1.11
    stream_tbps: float = 1.40
    gather_128k_tbps: float = 0.965
    gather_64k_tbps: float = 0.824
    random_512b_gather_tbps: float = 0.720
    random_512b_paged_gather_tbps: float = 0.83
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
    tdma_bcast_all_slices_us: float = 5.71
    one_slice_load_us: float = 0.52
    gather_start_us: float = 0.9
    gather_issuer_hold_us: float = 4.5
    gather_cp_hold_us: float = 4.0
    scalar_to_spm_us: float = 0.48
    indirect_dma_overhead_factor: float = 1.35
    indirect_gather_repl_slope: float = 0.55
    cross_pe_bcast_us_per_mb: float = 4.50
    scatter_start_us: float = 0.55
    scatter_entry_us: float = 0.019
    pert_index_us: float = 0.020
    slab_bytes: int = 32_768
    slab_us: float = 21.35
    stationary_us: float = 154.0 / 30.0
    switch_hop_us: float = 33.13 / 8192.0
    custom_broadcast_256_32k_us: float = 22.3
    sub_custom_bcast_256_small_us: float = 2.31
    exposed_custom_bcast_256_us: float = 3.50
    switch_ring_contention_us: float = 6.80
    trf_write_contention_us: float = 5.50
    flit_bytes: int = 32
    broadcast_start_us: float = 1.0
    broadcast_tick_us: float = 0.001
    broadcast1_start_us: float = 0.33
    broadcast1_tile_us: float = 0.064
    sotrf_lowering_overhead_us: float = 0.32
    sotrf_hazard_exposed_bcast_us: float = 4.87
    cluster_split_prefix_penalty_40m_us: float = 9.52
    long_contraction_hide_min_us: float = 40.0
    multi_gather_window_min_us: float = 50.0
    inter_slice_reduce_store_stall_us: float = 3.5
    branch_exit_drain_us: float = 6.0
    closure_branch_cancel_frac: float = 0.45
    max_symbolic_loop_ternary_depth: int = 2
    transpose_tick_us: float = 0.001
    inter_transpose_tick_us: float = 0.0077
    rmw128_us: float = 17.5
    store_launch_us: float = 0.50
    subburst_store_us: float = 0.0419
    strided_128b_store_64k_us: float = 6.24
    strided_128b_read_64k_us: float = 0.75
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
    pcie_pair_sync_us: float = 15.0
    pcie_upstream_gbps: float = 45.90
    pcie_send_dir_gbps: float = 16.3
    pcie_hbm_contention_us_per_mib: float = 0.55
    pdma_hbm_staging_us_per_mib: float = 11.45
    pdma_hbm_contention_us_per_mib: float = 32.7
    pdma_hbm_three_tensor_bounce_us: float = 30.0
    tdma_ring_contention_us_per_mib: float = 0.0
    tdma_shuffle_start_us: float = 1.0
    tdma_shuffle_us_per_mib: float = 32.8
    tdma_shuffle_max_bytes: int = 1_310_720
    tdma_shuffle_min_slice_bytes: int = 1280
    tdma_shuffle_unaligned_factor: float = 2.85
    pdma_hbm_bounce_us: float = 20.0
    multi_chip_sync_us: float = 12.0
    multi_chip_once_us: float = 5.4
    sub_broadcast01_slowdown: float = 2.6
    sto_trf_dm_arb_us_per_slab: float = 3.6
    vpu_narrow_reduce_cy: float = 2.0
    vpu_logic_chain_cy: float = 2.0
    if_branch_dma_drain_us: float = 11.0
    branch_dispatch_sync_us: float = 3.25
    burst_8b_read_us: float = 5.7
    burst_8b_write_us: float = 30.4
    dm_prefix_ctrl_us: float = 0.30
    micro_tile_loop_overhead_us: float = 2.38
    short_kernel_cold_entry_max_us: float = 30.0
    loop_barrier_drain_us: float = 2.20
    pe_code_budget_bytes: int = 2_460_000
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

    @property
    def pe_slices(self) -> int:
        return self.slices_per_chip // self.engines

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
            lo_ok = val >= 0.0 if f.name in NONNEG_FIELDS else val > 0.0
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
        try:
            model = (
                MACHINE_SCHEMA.model_validate_json(Path(path_or_data).read_text(encoding="utf-8"))
                if isinstance(path_or_data, (str, Path))
                else MACHINE_SCHEMA.model_validate(path_or_data)
            )
        except ValidationError as exc:
            raise ValueError(format_pydantic_error(exc)) from exc
        return cls(**model.model_dump())


def format_pydantic_error(exc: ValidationError) -> str:
    err = exc.errors()[0]
    loc = ".".join(str(p) for p in err["loc"]) or "input"
    et, val = err["type"], err.get("input")
    if isinstance(val, bool) and et in ("int_type", "float_type"):
        return f"{loc} must be {'int' if et == 'int_type' else 'numeric'}, not bool"
    if et == "int_type":
        return f"{loc} must be int"
    if et in ("float_type", "finite_number") and type(val) is int:
        return f"{loc} overflows finite float range"
    if et == "finite_number":
        return f"{loc} must be finite (non-finite value rejected)"
    return f"{loc}: {err['msg']}"


MACHINE_SCHEMA: type[BaseModel] = create_model(
    "MachineSchema",
    __config__=ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False),
    **{f.name: (int if type(f.default) is int else float, f.default) for f in fields(Machine)},  # type: ignore[call-overload]
)
