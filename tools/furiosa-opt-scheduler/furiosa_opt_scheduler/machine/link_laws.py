"""Multi-chip PCIe link and collective topology physics laws."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, NamedTuple, assert_never

from .spec import Machine


class ShuffleChoice(NamedTuple):
    engine: Literal["tdma", "pdma"]
    latency_us: float


def require_nonneg(*vals: float) -> None:
    if any(v < 0 for v in vals):
        raise ValueError("law argument must be nonnegative")


def pcie_pair(m: Machine, size: int) -> float:
    require_nonneg(size)
    return 5.0 + m.pcie_bidir_us_per_mib * size / 1_048_576.0


def pcie_p2p(m: Machine, size: int, *, to_hbm: bool = True) -> float:
    require_nonneg(size)
    rate = 37.45 if to_hbm else m.pcie_bidir_us_per_mib * 1.8
    return 0.0 if size == 0 else 5.0 + rate * size / 1_048_576.0


def pcie_cross_pair(m: Machine, size: int, sharing: int) -> float:
    require_nonneg(size, sharing - 1)
    up = 5.0 + m.pcie_upstream_us_per_mib * size * sharing / 1_048_576.0
    return max(pcie_pair(m, size), up)


def chip_reduce(machine: Machine, size: int, inner: int, outer: int, *, scatter: bool) -> float:
    require_nonneg(size, inner - 1, outer - 1)
    stages = 1 if scatter else 2
    cost = pcie_pair(machine, math.ceil(stages * size * (inner - 1) / inner)) if inner > 1 else 0.0
    if outer > 1:
        cross = math.ceil(stages * size * (outer - 1) / (outer * inner))
        cost += pcie_cross_pair(machine, cross, machine.pair_chips)
    return cost


def collective_topology_us(
    machine: Machine,
    payload_bytes: int,
    topology: Literal["TP4", "2xTP2", "EP4", "TEP4"],
    *,
    top_k: int = 8,
    to_hbm: bool = True,
    dedup_dispatch: bool = False,
) -> float:
    """Price 4-chip collective under dual-switch PCIe upstream bisection."""
    require_nonneg(payload_bytes, top_k - 1)
    if payload_bytes == 0:
        return 0.0
    if topology == "TEP4":
        inn = min(4, machine.pair_chips)
        return chip_reduce(machine, payload_bytes, inn, max(1, 4 // inn), scatter=True)
    if not to_hbm:
        return pcie_p2p(machine, payload_bytes * 2, to_hbm=False)
    if topology == "TP4":
        mib = payload_bytes / 1_048_576.0
        lo = min(1.0, max(0.0, (mib - 0.5) * 2.0))
        hi = min(1.0, max(0.0, mib - 1.0))
        gbps = 22.3 + 6.2 * lo + 6.6 * hi
        return 5.0 + (3.0 * payload_bytes) / (gbps * 1000.0)
    if topology == "2xTP2":
        return pcie_pair(machine, payload_bytes)
    if topology == "EP4":
        cf, lf = (0.75, 0.375) if dedup_dispatch else (top_k * 0.5, top_k * 0.25)
        c_b, l_b = math.ceil(payload_bytes * cf), math.ceil(payload_bytes * lf)
        return pcie_cross_pair(machine, c_b, machine.pair_chips) + pcie_pair(machine, l_b)
    assert_never(topology)


def tdma_chip_shuffle(
    m: Machine,
    size: int,
    *,
    per_slice_bytes: int | None = None,
    tile_bytes: int | None = None,
) -> float:
    """Price intra-node in-DM TDMA chip_shuffle (per-tile <= tdma_shuffle_max_bytes)."""
    require_nonneg(size)
    if per_slice_bytes is not None and per_slice_bytes <= 0:
        raise ValueError("per_slice_bytes must be positive")
    if tile_bytes is not None and tile_bytes <= 0:
        raise ValueError("tile_bytes must be positive")
    if size == 0:
        return 0.0
    eff_tile = size if tile_bytes is None else min(size, tile_bytes)
    sl = eff_tile // m.slices_per_chip if per_slice_bytes is None else per_slice_bytes
    base = m.tdma_shuffle_start_us + m.tdma_shuffle_us_per_mib * size / 1_048_576.0
    return base * m.tdma_shuffle_unaligned_factor if sl < m.tdma_shuffle_min_slice_bytes else base


def pdma_hbm_shuffle(
    m: Machine,
    size: int,
    *,
    concurrent_hbm_traffic: bool = False,
    include_bounce: bool = True,
    three_tensor_bounce: bool = False,
) -> float:
    """Price intra-node PDMA HBM-staged chip_shuffle with optional contention and HBM bounce."""
    require_nonneg(size)
    if size == 0:
        return 0.0
    if not concurrent_hbm_traffic and include_bounce and not three_tensor_bounce:
        return pcie_pair(m, size) + m.pdma_hbm_bounce_us
    mib = size / 1_048_576.0
    extra_rate = m.pdma_hbm_staging_us_per_mib + (
        m.pdma_hbm_contention_us_per_mib if concurrent_hbm_traffic else 0.0
    )
    xfer = pcie_pair(m, size) + extra_rate * mib
    if not include_bounce:
        return xfer
    return xfer + (
        m.pdma_hbm_three_tensor_bounce_us if three_tensor_bounce else m.pdma_hbm_bounce_us
    )


def prefer_tdma_chip_shuffle(
    m: Machine,
    size: int,
    *,
    per_slice_bytes: int | None = None,
    tile_bytes: int | None = None,
) -> bool:
    """Return True when aligned per-tile payload (<= tdma_shuffle_max_bytes) wins on TDMA."""
    if tile_bytes is not None and tile_bytes <= 0:
        raise ValueError("tile_bytes must be positive")
    eff_tile = size if tile_bytes is None else min(size, tile_bytes)
    if size <= 0 or eff_tile > m.tdma_shuffle_max_bytes:
        return False
    sl = eff_tile // m.slices_per_chip if per_slice_bytes is None else per_slice_bytes
    if sl < m.tdma_shuffle_min_slice_bytes:
        return False
    return tdma_chip_shuffle(m, size, per_slice_bytes=sl, tile_bytes=tile_bytes) < pdma_hbm_shuffle(
        m, size
    )


def intra_node_shuffle_us(
    m: Machine,
    size: int,
    *,
    per_slice_bytes: int | None = None,
    tile_bytes: int | None = None,
) -> ShuffleChoice:
    """Select TDMA vs PDMA intra-node chip_shuffle and return ShuffleChoice(engine, latency_us)."""
    require_nonneg(size)
    if size == 0:
        return ShuffleChoice("tdma", 0.0)
    if prefer_tdma_chip_shuffle(m, size, per_slice_bytes=per_slice_bytes, tile_bytes=tile_bytes):
        return ShuffleChoice(
            "tdma",
            tdma_chip_shuffle(m, size, per_slice_bytes=per_slice_bytes, tile_bytes=tile_bytes),
        )
    return ShuffleChoice("pdma", pdma_hbm_shuffle(m, size))


def tdma(m: Machine, per_slice_bytes: int, *, run_bytes: int | None = None) -> float:
    if per_slice_bytes < 0 or (run_bytes is not None and run_bytes <= 0):
        raise ValueError("invalid tdma arguments")
    rb = per_slice_bytes if run_bytes is None else run_bytes
    rate = 128_000 if per_slice_bytes <= 2048 and rb >= 64 and rb % 64 == 0 else 62_500
    return max(0.85, 0.18 + per_slice_bytes * 64 * (m.engines // m.clusters) / rate)


def sram_tdma_copy(
    m: Machine,
    nbytes: int,
    *,
    cross_cluster: bool = False,
    repl_factor: int = 1,
    waves: int = 1,
) -> float:
    require_nonneg(nbytes, repl_factor - 1, waves - 1)
    if nbytes == 0:
        return 0.0
    if cross_cluster and repl_factor >= 4:
        # Full-chip cross-cluster/PE broadcast serializes on the narrow inter-PE DM NoC.
        bw = (
            1.5 * m.dm_crosscluster_tbps
            if repl_factor >= m.engines
            else m.clusters * m.cross_cluster_dm_repl_tbps
        )
        return m.broadcast_load_start_us + nbytes * repl_factor / (bw * 1e6) + 4 * waves * m.sync_us
    if cross_cluster and repl_factor >= 2:
        # Cross-cluster DM-to-DM AllGather traverses the narrow inter-cluster crossbar (~45 GB/s).
        bw = 0.045 * (m.dm_crosscluster_tbps / 0.160)
        return m.broadcast_load_start_us + nbytes / (bw * 1e6) + 3.5 * waves * m.sync_us
    tbps = m.dm_crosscluster_tbps if cross_cluster else m.sram_tdma_tbps
    return m.broadcast_load_start_us + nbytes / (tbps * 1e6) + (m.sync_us if cross_cluster else 0.0)


def custom_broadcast(m: Machine, size: int, ring_size: int | None = None) -> float:
    if size < 0 or (ring_size is not None and ring_size < 1):
        raise ValueError("invalid custom_broadcast arguments")
    if ring_size is not None:
        return 0.55 + (m.custom_broadcast_256_32k_us - 0.55) * (size / 32768.0) * (
            ring_size / 256.0
        )
    return 4.75 + ((size + 255) // 256) * 64 * m.switch_hop_us


def sp_slab_bytes(
    rows: int,
    width: int,
    chips: int,
    *,
    elem_bytes: float = 2.0,
    slab_min_rows: int | None = None,
) -> int:
    """Compute contiguous power-of-two slab payload bytes with minimum slab row quantization."""
    require_nonneg(rows, width, chips - 1, elem_bytes)
    if rows == 0 or width == 0:
        return 0
    min_r = (2 * chips) if slab_min_rows is None else max(chips, slab_min_rows)
    eff_r = max(min_r, math.ceil(rows / chips) * chips)
    return math.ceil(eff_r * width * elem_bytes)


def sp_collective_us(
    m: Machine,
    rows: int,
    width: int,
    chips: int,
    *,
    partial_dtype: Literal["bf16", "f32"] = "bf16",
    slab_min_rows: int | None = None,
    scatter: bool = True,
    to_hbm: bool = False,
    same_socket: bool = False,
) -> float:
    """Price SP collective under contiguous slab quantization (Q_min) and partial wire dtype."""
    eb = 4.0 if partial_dtype == "f32" else 2.0
    pay = sp_slab_bytes(rows, width, chips, elem_bytes=eb, slab_min_rows=slab_min_rows)
    if pay == 0 or chips < 2:
        return 0.0
    if same_socket:
        wire = (1 if scatter else 2) * pay * (chips - 1) / chips
        start = 2.0 * m.tdma_shuffle_start_us if wire <= 524_288 else 5.0 + 3.0 * m.sync_us
        us = start + 1.05 * m.pcie_upstream_us_per_mib * wire / 1_048_576.0
    else:
        inn = min(chips, m.pair_chips)
        us = chip_reduce(m, pay, inn, max(1, chips // inn), scatter=scatter)
    return us + m.pdma_hbm_bounce_us if to_hbm else us


@dataclass(frozen=True, slots=True)
class SpTransfer:
    """Two-chip PCIe crossover between 2-barrier AllReduce and 5-barrier sequence parallelism."""

    rows: int
    hidden: int
    layers: int = 1
    min_sp_rows: int = 64

    def __post_init__(self) -> None:
        require_nonneg(self.rows, self.hidden - 1, self.layers - 1, self.min_sp_rows - 1)

    def ar_us(self, m: Machine) -> float:
        """Price 2-barrier BF16 AllReduce (AR_out + AR_down) across layers."""
        if self.rows == 0:
            return 0.0
        return self.layers * 2.0 * chip_reduce(m, self.rows * self.hidden * 2, 2, 1, scatter=False)

    def sp_us(self, m: Machine) -> float:
        """Price 5-barrier FP8 sequence parallelism plus HBM staging bounce across layers."""
        if self.rows == 0:
            return 0.0
        pad_r = max(self.rows, self.min_sp_rows)
        sp_bytes = (self.rows * 5 + pad_r) * self.hidden // 2
        wire_u = 5.0 * 5.0 + m.pcie_bidir_us_per_mib * sp_bytes / 1_048_576.0
        bounce_u = (
            max(sp_bytes / 1_048_576.0 * 1.35, m.store_launch_us)
            + m.gather_start_us
            + sp_bytes / (m.gather_tbps * 1e6)
            + 2.0 * m.sync_us
        )
        return self.layers * (wire_u + bounce_u)

    def prefer_sp(self, m: Machine) -> bool:
        """True when SP bandwidth savings amortize the 3 extra PCIe barriers and HBM bounce."""
        return self.sp_us(m) < self.ar_us(m)
