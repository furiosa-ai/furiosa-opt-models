"""Pure RNGD compute, memory, link, and multi-chip collective physics laws."""

from __future__ import annotations

import math
from typing import Literal, NoReturn

from .spec import Machine


def _assert_never(val: NoReturn) -> NoReturn:
    raise AssertionError(f"unhandled variant: {val!r}")


def _check_nonneg(*vals: float) -> None:
    if any(v < 0 for v in vals):
        raise ValueError("law argument must be nonnegative")


def mac(
    machine: Machine,
    operations: int,
    *,
    fp8: bool = False,
    fp32: bool = False,
    tu_cmds: int = 1,
    inline_switch_us: float = 0.0,
    whole_trf_refill: bool = False,
) -> float:
    _check_nonneg(operations, inline_switch_us, tu_cmds - 1)
    scale = 2.0 if fp8 else (0.5 if fp32 else 1.0)
    dpe = operations / (machine.macs_per_pe_us * machine.engines * scale)
    return (
        tu_cmds * machine.tu_start_us + dpe * (2.5 if whole_trf_refill else 1.0) + inline_switch_us
    )


def ve(
    machine: Machine,
    per_slice: int,
    *,
    sub: bool = False,
    tu_cmds: int = 1,
    repl_factor: int = 1,
    uses_stash: bool = False,
) -> float:
    _check_nonneg(per_slice, tu_cmds - 1, repl_factor - 1)
    rate = machine.sub_bytes_ns if sub else machine.main_values_ns
    mult = 2.0 if uses_stash else 1.0
    return tu_cmds * machine.tu_start_us + (per_slice * repl_factor * mult) / (1000.0 * rate)


def fp4_restore(machine: Machine, elems: int, *, width: float = 8.0) -> float:
    if elems < 0 or width <= 0.0:
        raise ValueError("elems must be nonnegative and width positive")
    return 0.0 if elems == 0 else elems / (machine.slices_per_chip * width * 1000.0) + 0.23


def sto_trf(
    machine: Machine, slabs: float, *, stationary: bool = False, sub_strided: bool = False
) -> float:
    _check_nonneg(slabs)
    base = slabs * (machine.stationary_us if stationary else machine.slab_us)
    return base * machine.sub_strided_factor if sub_strided else base


def wy_chunk_recurrence(
    machine: Machine, seq_len: int, heads: int = 16, *, head_dim: int = 128, chunk_size: int = 64
) -> float:
    if seq_len < 0 or min(heads, head_dim, chunk_size) <= 0:
        raise ValueError("invalid chunk recurrence geometry")
    if seq_len == 0:
        return 0.0
    chunks, cs = math.ceil(seq_len / chunk_size), machine.slices_per_chip // machine.clusters
    ce = (heads / machine.clusters) * chunk_size * head_dim / cs
    ie = (heads / machine.clusters) * chunk_size * chunk_size / cs
    flits = max(1, math.ceil((ce * 2.0) / 32.0))
    aux = (
        3.0 * machine.tu_start_us
        + 8.0 * flits * machine.broadcast_tick_us
        + (ce * 2.0) / (1000.0 * machine.sub_bytes_ns)
        + broadcast(machine, flits, 4, 4)
        + machine.sync_us
    )
    ops = heads * chunk_size * head_dim * (4 * chunk_size + 3 * head_dim)
    return chunks * (mac(machine, ops) + ve(machine, math.ceil(8.0 * ce + 4.0 * ie)) + aux)


def gdn_decode_step(
    machine: Machine,
    state_bytes: int,
    rows: int,
    *,
    heads: int = 12,
    head_dim: int = 128,
    waves: int = 4,
) -> tuple[float, float]:
    """Return (dma_us, main_us) for decode gated-delta recurrence over FP32 HBM state."""
    if state_bytes < 0 or min(rows, heads, head_dim, waves) < 1:
        raise ValueError("invalid GDN decode geometry")
    dma = gather(machine, state_bytes, rows * heads) + store(
        machine, state_bytes, 256, active_slices=machine.slices_per_chip
    )
    ops = rows * heads * head_dim * head_dim * 2
    per_sl = math.ceil((ops * 2) / machine.slices_per_chip)
    return dma, mac(machine, ops, fp32=True, tu_cmds=waves) + ve(machine, per_sl, tu_cmds=waves)


def gather(
    machine: Machine,
    size: int,
    indices: int = 0,
    *,
    trusted: bool = True,
    slice_kib: int | None = None,
    random_512b: bool = False,
) -> float:
    _check_nonneg(size, indices)
    if size == 0 and (trusted or indices == 0):
        return 0.0
    if random_512b:
        tbps = machine.random_512b_gather_tbps
    elif slice_kib is None:
        tbps = machine.gather_tbps
    elif slice_kib <= 0:
        raise ValueError("slice_kib must be positive")
    else:
        lo, hi = machine.gather_64k_tbps, machine.gather_128k_tbps
        frac = min(1.0, max(0.0, (slice_kib - 64) / 64.0))
        tbps = lo + frac * (hi - lo)
    return (
        machine.gather_start_us
        + size / (tbps * 1e6)
        + (0.0 if trusted else indices * machine.pert_index_us)
    )


def burst(
    machine: Machine,
    size: int,
    *,
    pe_fraction: float = 1.0,
    fanout: int = 1,
    run_bytes: int | None = None,
) -> float:
    if (
        size < 0
        or not (0.0 < pe_fraction <= 1.0)
        or fanout < 1
        or (run_bytes is not None and run_bytes <= 0)
    ):
        raise ValueError("invalid burst arguments")
    base = (
        size
        * (1.0 + machine.burst_fanout_slope * (fanout - 1))
        / (1e6 * machine.burst_tbps * pe_fraction)
    )
    return base + machine.burst_8b_read_us if (size > 0 and run_bytes and run_bytes <= 8) else base


def store(m: Machine, size: int, width: int, *, active_slices: int | None = None) -> float:
    if size < 0 or width <= 0 or (active_slices is not None and active_slices < 1):
        raise ValueError("invalid store arguments")
    if size == 0:
        return 0.0
    if width <= 8:
        base = m.burst_8b_write_us + size / 16384.0 * 3.83
    elif width == 128:
        base = size / 524288.0 * m.rmw128_us
    elif width == 256:
        base = max(size / 1_048_576.0 * 1.35, m.store_launch_us)
    else:
        base = size / 16384.0 * (3.83 if width <= 64 else 0.51)
    if active_slices is None or active_slices >= m.slices_per_chip:
        return base
    pe_frac = max(1, math.ceil(active_slices / 64)) / m.engines
    cliff = m.burst_8b_write_us * (64 - active_slices) / 64.0 if active_slices < 64 else 0.0
    narrow = (
        m.store_launch_us + (size / 1_048_576.0 * 1.35) * m.slices_per_chip / active_slices + cliff
    )
    return max(base, narrow) if width == 256 else max(base / pe_frac + cliff, narrow)


def broadcast(
    m: Machine,
    flits: int,
    slice1: int,
    slice0: int,
    *,
    mode: Literal["flits", "tiles"] = "flits",
    sub: bool = False,
) -> float:
    _check_nonneg(flits, slice1 - 1, slice0 - 1)
    mult = m.sub_strided_factor if sub else 1.0
    if mode == "flits":
        return 1.0 + flits * slice1 * slice0 * m.broadcast_tick_us * mult
    if mode == "tiles":
        return m.broadcast1_start_us + flits * m.broadcast1_tile_us * mult
    _assert_never(mode)


def transpose(
    m: Machine,
    flits: int,
    s1: int,
    s0: int,
    *,
    inner_stride_bytes: int = 0,
    fetch_bytes: int = 32,
    ppc: int = 1,
) -> float:
    _check_nonneg(flits, s1 - 1, s0 - 1, inner_stride_bytes, fetch_bytes - 1, ppc - 1)
    hit = fetch_bytes <= 8 and inner_stride_bytes > 0 and inner_stride_bytes % 256 == 0 and ppc < 4
    bank = 1.0 + m.bank_conflict_512b_factor / ppc if hit else 1.0
    return m.tu_start_us + flits * s1 * s0 * m.transpose_tick_us * bank


def inter_transpose(m: Machine, blocks: int, slice1: int = 8, slice0: int = 8) -> float:
    _check_nonneg(blocks, slice1 - 1, slice0 - 1)
    return m.tu_start_us + blocks * slice1 * slice0 * m.inter_transpose_tick_us


def tdma(m: Machine, per_slice_bytes: int, *, run_bytes: int | None = None) -> float:
    """TDMA multicast time from per-slice bytes (never whole-chip bytes)."""
    if per_slice_bytes < 0 or (run_bytes is not None and run_bytes <= 0):
        raise ValueError("invalid tdma arguments")
    rb = per_slice_bytes if run_bytes is None else run_bytes
    rate = 128_000 if per_slice_bytes <= 2048 and rb >= 64 and rb % 64 == 0 else 62_500
    return max(0.85, 0.18 + per_slice_bytes * 64 * (m.engines // m.clusters) / rate)


def custom_broadcast(m: Machine, size: int, ring_size: int | None = None) -> float:
    if size < 0 or (ring_size is not None and ring_size < 1):
        raise ValueError("invalid custom_broadcast arguments")
    if ring_size is not None:
        return 0.55 + (m.custom_broadcast_256_32k_us - 0.55) * (size / 32768.0) * (
            ring_size / 256.0
        )
    return 4.75 + ((size + 255) // 256) * 64 * m.switch_hop_us


def pcie_pair(m: Machine, size: int) -> float:
    _check_nonneg(size)
    return 5.0 + m.pcie_bidir_us_per_mib * size / 1_048_576.0


def pcie_p2p(m: Machine, size: int, *, to_hbm: bool = True) -> float:
    _check_nonneg(size)
    rate = 37.45 if to_hbm else m.pcie_bidir_us_per_mib * 7.5
    return 0.0 if size == 0 else 5.0 + rate * size / 1_048_576.0


def pcie_cross_pair(m: Machine, size: int, sharing: int) -> float:
    _check_nonneg(size, sharing - 1)
    up = 5.0 + m.pcie_upstream_us_per_mib * size * sharing / 1_048_576.0
    return max(pcie_pair(m, size), up)


def chip_reduce(machine: Machine, size: int, inner: int, outer: int, *, scatter: bool) -> float:
    _check_nonneg(size, inner - 1, outer - 1)
    stages = 1 if scatter else 2
    cost = pcie_pair(machine, math.ceil(stages * size * (inner - 1) / inner)) if inner > 1 else 0.0
    if outer > 1:
        cross = math.ceil(stages * size * (outer - 1) / (outer * inner))
        cost += pcie_cross_pair(machine, cross, machine.pair_chips)
    return cost


def collective_topology_us(
    machine: Machine,
    payload_bytes: int,
    topology: Literal["TP4", "2xTP2", "EP4"],
    *,
    top_k: int = 8,
    to_hbm: bool = True,
) -> float:
    """Price 4-chip collective under dual-switch 45.90 GB/s PCIe upstream bisection."""
    _check_nonneg(payload_bytes, top_k - 1)
    if payload_bytes == 0:
        return 0.0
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
        c_b, l_b = math.ceil(payload_bytes * top_k * 0.5), math.ceil(payload_bytes * top_k * 0.25)
        return pcie_cross_pair(machine, c_b, machine.pair_chips) + pcie_pair(machine, l_b)
    _assert_never(topology)
