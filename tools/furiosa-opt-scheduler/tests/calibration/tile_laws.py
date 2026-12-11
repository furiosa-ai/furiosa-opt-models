"""Tile boundary, shadow cap, DM slab capacity, loop WAR alias, and attention mass-channel laws."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine


class AttentionMassMode(StrEnum):
    """Where 1-pass fixed-base attention accumulates BF16 weight sums."""

    TU_EXTRA_CHANNELS = "tu_extra_channels"
    VE_WEIGHT_SUM = "ve_weight_sum"


@dataclass(frozen=True, slots=True)
class ShadowSplitCost:
    """Pre-PDMA shadow overflow and post-PDMA tile exposure for a two-tile split."""

    pre_pdma_delay_us: float
    post_pdma_exposed_us: float
    total_us: float
    overflows_shadow: bool


@dataclass(frozen=True, slots=True)
class DmSlabBoundaryCost:
    """Pass-boundary cost when a per-slice weight slab cannot double-buffer in DM."""

    can_double_buffer: bool
    shifted_store_us: float
    total_us: float


@dataclass(frozen=True, slots=True)
class RowTileFloorCost:
    """64-row quantized tile floor plus extra-pass and optional static-cliff penalties."""

    tile_floor_us: float
    extra_pass_us: float
    cliff_us: float
    total_us: float


@dataclass(frozen=True, slots=True)
class LoopWarAliasCost:
    """Fixed-schedule loop trip latency with alternating WAR DM aliasing detection."""

    even_trip_us: float
    odd_trip_us: float
    war_penalty_us: float
    total_us: float
    has_war_alias: bool


@dataclass(frozen=True, slots=True)
class AttentionMassCost:
    """Per-trip and total cost comparing TU extra mass channels against a 2nd VE weight read."""

    mode: AttentionMassMode
    trip_us: float
    sub_exposed_us: float
    total_us: float


@dataclass(frozen=True, slots=True)
class ShadowSplitTile:
    """Pre-PDMA TDMA shadow cap when splitting tile 0 (pre-PDMA) and tile 1 (post-PDMA)."""

    tile0_us: float
    tile1_us: float
    shadow_budget_us: float
    pdma_us: float
    second_pass_overhead_us: float = 0.0
    layers: int = 1
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.tile0_us,
            self.tile1_us,
            self.shadow_budget_us,
            self.pdma_us,
            self.second_pass_overhead_us,
            self.layers - 1,
            self.base_us,
        )

    def evaluate(self, m: Machine) -> ShadowSplitCost:
        """Expose tile0_us - shadow_budget_us onto critical-path PDMA launch per layer."""
        scale = 4.0 / m.main_values_ns
        pre = max(0.0, self.tile0_us - self.shadow_budget_us) * scale
        post_work = self.tile1_us + (self.second_pass_overhead_us if self.tile1_us > 0.0 else 0.0)
        post = max(0.0, post_work - self.pdma_us) * scale
        per_layer = (self.shadow_budget_us + self.pdma_us) * scale + pre + post
        return ShadowSplitCost(
            pre_pdma_delay_us=self.layers * pre,
            post_pdma_exposed_us=self.layers * post,
            total_us=self.base_us + self.layers * per_layer,
            overflows_shadow=pre > 0.0,
        )

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class DmSlabBoundary:
    """Per-slice DM weight slab capacity and store-behind-load pass-boundary serialization."""

    slab_bytes_per_slice: int
    store_us: float
    next_slab_load_us: float
    drop_slab_before_store: bool = False
    boundaries: int = 1
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.slab_bytes_per_slice,
            self.store_us,
            self.next_slab_load_us,
            self.boundaries - 1,
            self.base_us,
        )

    def evaluate(self, m: Machine) -> DmSlabBoundaryCost:
        """Check 2x slab fit in DM; dropping an oversize slab shifts final store behind load."""
        dm_cap = m.sram_pages * m.sram_page_bytes
        can_double = 2 * self.slab_bytes_per_slice <= dm_cap
        if not can_double and self.drop_slab_before_store:
            shifted = self.store_us
            per_b = self.next_slab_load_us + self.store_us
        else:
            shifted = 0.0
            per_b = max(self.store_us, self.next_slab_load_us)
        return DmSlabBoundaryCost(
            can_double_buffer=can_double,
            shifted_store_us=self.boundaries * shifted,
            total_us=self.base_us + self.boundaries * per_b,
        )

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class RowTileFloor:
    """64-row quantized tile step floor plus extra-pass and static-cliff penalties."""

    rows: int
    chips: int = 4
    tile_rows: int = 64
    base_tiles_per_chip: int = 5
    base_us: float = 81_550.0
    half_tile_us: float = 6_710.0
    full_tile_us: float = 10_240.0
    pass_threshold_rows: int = 384
    extra_pass_us: float = 0.0
    cliff_penalty_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.rows - 1,
            self.chips - 1,
            self.tile_rows - 1,
            self.base_tiles_per_chip - 1,
            self.base_us,
            self.half_tile_us,
            self.full_tile_us,
            self.pass_threshold_rows - 1,
            self.extra_pass_us,
            self.cliff_penalty_us,
        )

    def evaluate(self, m: Machine) -> RowTileFloorCost:
        """Compute half/full 64-row tile quantization floor and optional static-cliff tax."""
        per_chip = self.rows / self.chips
        extra = max(0.0, (per_chip - self.base_tiles_per_chip * self.tile_rows) / self.tile_rows)
        full_steps = math.floor(extra + 1e-9)
        has_half = (extra - full_steps) > 1e-9
        scale = 1.005 / m.gather_tbps
        floor = (
            self.base_us + full_steps * self.full_tile_us + (self.half_tile_us if has_half else 0.0)
        ) * scale
        over = per_chip > self.pass_threshold_rows
        extra_p = (self.extra_pass_us * scale) if over else 0.0
        cliff = (self.cliff_penalty_us * scale) if over else 0.0
        return RowTileFloorCost(floor, extra_p, cliff, floor + extra_p + cliff)

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class LoopWarAlias:
    """Fixed-schedule loop WAR DM aliasing when drop(prev) precedes producer allocation."""

    producer_us: float
    consumer_us: float
    other_trip_us: float
    trips: int = 1
    producer_before_drop: bool = True
    trf_fill_on_sub: bool = False
    sub_trf_penalty_us: float = 1.43
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.producer_us,
            self.consumer_us,
            self.other_trip_us,
            self.trips - 1,
            self.sub_trf_penalty_us,
            self.base_us,
        )

    def evaluate(self, m: Machine) -> LoopWarAliasCost:
        """Serialize producer after consumer on alternating trips when drop precedes producer."""
        scale = 4.0 / m.main_values_ns
        even_t = (max(self.producer_us, self.consumer_us) + self.other_trip_us) * scale
        odd_t = (
            even_t
            if self.producer_before_drop
            else (self.producer_us + self.consumer_us + self.other_trip_us) * scale
        )
        odd_n = self.trips // 2
        even_n = self.trips - odd_n
        war_pen = odd_n * (odd_t - even_t)
        sub_pen = self.trips * (self.sub_trf_penalty_us * scale if self.trf_fill_on_sub else 0.0)
        tot = self.base_us + even_n * even_t + odd_n * odd_t + sub_pen
        return LoopWarAliasCost(even_t, odd_t, war_pen, tot, not self.producer_before_drop)

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class AttentionMassChoice:
    """1-pass fixed-base attention: TU extra mass channels vs 2nd VE weight-sum read."""

    qk_us: float
    pv_base_us: float
    ve_exp_us: float
    mode: AttentionMassMode = AttentionMassMode.TU_EXTRA_CHANNELS
    head_dim: int = 128
    extra_tu_channels: int = 8
    ve_sum_read_us: float = 8.9
    sub_extra_us: float = 2.2
    trf_fill_us: float = 1.37
    online_raise_us: float = 0.0
    online_post_us: float = 0.0
    trips: int = 1
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.qk_us,
            self.pv_base_us,
            self.ve_exp_us,
            self.head_dim - 1,
            self.extra_tu_channels,
            self.ve_sum_read_us,
            self.sub_extra_us,
            self.trf_fill_us,
            self.online_raise_us,
            self.online_post_us,
            self.trips - 1,
            self.base_us,
        )

    def evaluate(self, m: Machine) -> AttentionMassCost:
        """Compare extra TU mass channels (+1.06 us) against a 2nd VE weight read (+8.9 us)."""
        scale = 4.0 / m.main_values_ns
        match self.mode:
            case AttentionMassMode.TU_EXTRA_CHANNELS:
                pv_u = self.pv_base_us * (self.head_dim + self.extra_tu_channels) / self.head_dim
                sub_u = self.ve_exp_us + self.sub_extra_us + self.online_raise_us
            case AttentionMassMode.VE_WEIGHT_SUM:
                pv_u = self.pv_base_us
                sub_u = (
                    self.ve_exp_us + self.ve_sum_read_us + self.sub_extra_us + self.online_raise_us
                )
            case unreachable:
                assert_never(unreachable)
        trip_u = (max(self.qk_us, sub_u) + pv_u + self.trf_fill_us + self.online_post_us) * scale
        exposed = max(0.0, sub_u - self.qk_us) * scale
        return AttentionMassCost(self.mode, trip_u, exposed, self.base_us + self.trips * trip_u)

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us
