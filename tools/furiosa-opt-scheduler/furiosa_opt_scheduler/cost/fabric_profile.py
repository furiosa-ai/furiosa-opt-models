"""Hardware fabric ceilings and per-item lock, CP issue, and byte profiles for fluid simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from ..ir import work
from ..ir.work import Engine, HbmCliff, HbmDirection
from ..machine import Interval, Machine

__all__ = ["Fabric", "FabricRates", "ItemProfile"]

ENG_BIT: dict[Engine, int] = {eng: 1 << idx for idx, eng in enumerate(Engine)}
BIT_SWITCH, BIT_VE, BIT_DPE, BIT_TE = 1 << 5, 1 << 6, 1 << 7, 1 << 8


class Fabric(StrEnum):
    """Four physical shared fabrics modeled by fluid contention and exclusive locks."""

    HBM3, DM_PORT, SWITCH, VE = "hbm3", "dm_port", "switch", "ve"


@dataclass(frozen=True, slots=True)
class ItemProfile:
    """Bound-independent exclusive locks, CP issue intervals, and fabric byte volumes."""

    locks: int
    launch: Interval
    hold: Interval
    hbm_bytes: float
    is_read: bool
    is_write: bool
    dm_bytes: float
    dpe_slices: int

    @classmethod
    def of(cls, item: work.Item, machine: Machine) -> ItemProfile:
        """Projects one `work.Item` into exclusive locks, CP issue bounds, and fabric bytes."""
        chip = machine.chip
        dma, tu = chip.dma, chip.cluster.pe.tu
        mask, ln_iv, hd_iv = ENG_BIT[item.engine], Interval.ZERO, dma.launch.interval
        hbm_b, is_rd, is_wr, dm_b, dpe_sl = 0.0, False, False, 0.0, 0
        match item:
            case work.Dpe():
                mask |= BIT_DPE | (BIT_VE if item.occupies_ve else 0)
                mask |= BIT_SWITCH if item.fetch is not None else 0
                ln_iv = hd_iv = tu.dpe.launch.interval
                if item.macs > 0:
                    dpe_sl = min(chip.slices, max(1, item.active_slices or chip.slices))
            case work.Ve():
                mask |= BIT_VE | (BIT_SWITCH if item.inter_slice else 0)
                ln_iv = hd_iv = tu.dpe.launch.interval
            case work.Te():
                mask |= BIT_TE
                hd_iv = tu.dpe.launch.interval
                ln_iv = hd_iv if item.slice_bytes is not None else Interval.ZERO
                raw = item.slice_bytes * chip.slices if item.slice_bytes else item.bytes_count
                dm_b = 2.0 * raw
            case work.Hbm():
                burst, r_sec = max(1, item.burst), max(1, chip.hbm.read_sector // 2)
                sec = chip.hbm.write_sector if item.direction.is_write else r_sec
                amp = (((burst + sec - 1) // sec) * sec) / burst
                g_mult = (
                    item.replicas
                    if item.direction is HbmDirection.GATHER
                    or item.cliff is HbmCliff.ORDER_MISMATCH
                    else 1
                )
                hbm_b = item.bytes_count * g_mult * amp
                is_rd, is_wr = item.direction is not HbmDirection.WRITE, item.direction.is_write
                dm_b = float(item.bytes_count * item.replicas)
                if item.channel is Engine.TDMA:
                    ln_iv = hd_iv = dma.launch * (1.0 + math.log2(item.replicas) / chip.clusters)
                    if item.direction is HbmDirection.GATHER and item.requests:
                        cls_n = min(chip.clusters, max(1, item.active_clusters or chip.clusters))
                        reqs = (item.requests * item.replicas) / cls_n
                        hd_iv = hd_iv.max(dma.gather_base.interval + dma.gather_per_req * reqs)
                    if burst < r_sec:
                        bursts = (item.bytes_count * g_mult + burst - 1) // burst
                        hd_iv = hd_iv.max(dma.launch.interval + dma.gather_per_req * bursts)
            case work.Sram():
                s_fan = (
                    item.active_slices == 1
                    and item.slice_bytes is not None
                    and item.bytes_count > item.slice_bytes
                )
                if item.slice_bytes is not None and not s_fan:
                    ln_iv = hd_iv = tu.te.fill_overhead.interval
                    act = min(chip.slices, max(1, item.active_slices or chip.slices))
                    dm_b = float(max(item.bytes_count, item.slice_bytes * act))
                else:
                    ln_iv = hd_iv = dma.launch.interval
                    dm_b = float(item.bytes_count * (1 + item.fanout))
            case work.Switch():
                mask |= BIT_SWITCH
                ln_iv = hd_iv = (
                    tu.te.fill_overhead.interval
                    if item.config == "CustomBroadcast"
                    else dma.launch.interval
                )
            case work.Link():
                mask |= ENG_BIT[Engine.MAIN] if item.channel is Engine.TDMA else 0
                if item.bytes_count > 0:
                    hbm_b, is_rd, is_wr = float(item.bytes_count), True, True
                    dm_b = float(item.bytes_count) if item.channel is Engine.TDMA else 0.0
        return cls(mask, ln_iv, hd_iv, hbm_b, is_rd, is_wr, dm_b, dpe_sl)


@dataclass(frozen=True, slots=True)
class FabricRates:
    """Physical HBM3 and DM-port ceilings for one `[lower, upper]` interval bound."""

    upper: bool
    hbm_seq: float
    hbm_rw: float
    dm_port: float
    slice_dm_rate: float

    @classmethod
    def of(cls, machine: Machine, *, upper: bool) -> FabricRates:
        """Derives scalar HBM3 and DM-port bandwidth ceilings strictly from `Machine`."""
        chip, hbm = machine.chip, machine.chip.hbm
        seq_n = min(hbm.sequential.nominal, hbm.peak)
        rw_n = min(hbm.read_write.nominal, seq_n)
        if upper:
            hbm_seq = max(1e-9, seq_n * (1.0 - hbm.sequential.tolerance))
            hbm_rw = max(1e-9, rw_n * (1.0 - hbm.read_write.tolerance))
            clk = max(1e-9, chip.tcp_clock * (1.0 - chip.clock_tolerance))
        else:
            hbm_seq = min(seq_n * (1.0 + hbm.sequential.tolerance), hbm.peak)
            hbm_rw = min(rw_n * (1.0 + hbm.read_write.tolerance), hbm.peak)
            clk = chip.tcp_clock
        slice_dm_rate = chip.cluster.pe.sram.slice_bw_bytes_per_cycle * clk
        return cls(upper, hbm_seq, hbm_rw, chip.slices * slice_dm_rate, slice_dm_rate)

    def pick(self, iv: Interval) -> float:
        """Selects this bound's microsecond endpoint from `iv`."""
        return iv.upper.microseconds if self.upper else iv.lower.microseconds

    @staticmethod
    def water_fill(demands: list[tuple[int, float]], cap: float) -> dict[int, float]:
        """Computes max-min fair progress scales conserving aggregate throughput `<= cap`."""
        if not demands or sum(d for _, d in demands) <= cap * (1.0 + 1e-12):
            return {idx: 1.0 for idx, _ in demands}
        rem_cap, rem_n, scales = cap, len(demands), dict[int, float]()
        for idx, dem in sorted(demands, key=lambda pair: pair[1]):
            share = rem_cap / rem_n
            if dem <= share:
                scales[idx] = 1.0
                rem_cap -= dem
            else:
                scales[idx] = share / dem
                rem_cap -= share
            rem_n -= 1
        return scales
