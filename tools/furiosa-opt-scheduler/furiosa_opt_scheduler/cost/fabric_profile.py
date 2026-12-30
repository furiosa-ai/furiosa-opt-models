"""Hardware fabric ceilings and per-item lock, CP issue, and byte profiles for fluid simulation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

from ..ir import work
from ..ir.work import Engine, HbmDirection
from ..machine import Interval, Machine
from . import hbm

__all__ = ["Banks", "Fabric", "FabricRates", "ItemProfile"]

ENG_BIT: dict[Engine, int] = {eng: 1 << idx for idx, eng in enumerate(Engine)}
BIT_VE, BIT_DPE, BIT_TE, BIT_VRF_WRITE = 1 << 5, 1 << 6, 1 << 7, 1 << 8
PE_SHIFT = BIT_VRF_WRITE.bit_length()


class Fabric(StrEnum):
    HBM3, DM_PORT, VE = "hbm3", "dm_port", "ve"


@dataclass(frozen=True, slots=True)
class Banks:
    width: int
    slots: int
    dwell: int = 1
    jump: int = 4
    address: int = 0
    spacing: int = 1

    def stall(self, length: int, start: int = 0, offset: int = 0) -> int:
        return Banks.compute_stall(self, length, start, offset)

    @staticmethod
    @lru_cache(maxsize=4096)
    def compute_stall(banks: Banks, length: int, start: int, offset: int) -> int:
        slot: int = offset
        access: int = 0
        bank = (start >> 3) - (banks.address >> 3)
        seen: dict[int, tuple[int, int]] = {}
        end = banks.slots * banks.spacing
        while slot < end and access < length:
            group, phase = divmod(slot, banks.dwell * banks.spacing)
            relative = (bank + access - group * banks.jump) & 15
            if not phase:
                if relative in seen:
                    prior, previous = seen[relative]
                    interval = slot - prior
                    progress = access - previous
                    copies = (end - slot) // interval
                    if progress:
                        copies = min(copies, (length - access - 1) // progress)
                    slot += copies * interval
                    access += copies * progress
                    seen.clear()
                    if slot == end:
                        break
                seen[relative] = slot, access
            if phase % banks.spacing or relative >= banks.width:
                access += 1
            slot += 1
        return slot - offset - access


@dataclass(frozen=True, slots=True)
class ItemProfile:
    """Bound-independent exclusive locks, CP issue intervals, and fabric byte volumes."""

    locks: int
    launch: Interval
    hold: Interval
    hbm_bytes: float
    is_read: bool
    is_write: bool
    is_gather: bool
    dm_bytes: float
    dpe_slices: int
    streams: tuple[Banks, ...]
    sub_read: int
    landing_pes: int = 0
    dm_reader_pes: int = 0
    trf_conflict_pes: int = 0
    trf_writer_pes: int = 0

    @classmethod
    def of(cls, item: work.Item, machine: Machine) -> ItemProfile:
        """Projects one `work.Item` into exclusive locks, CP issue bounds, and fabric bytes."""
        chip = machine.chip
        dma, tu = chip.dma, chip.cluster.pe.tu
        mask, ln_iv, hd_iv = ENG_BIT[item.engine], Interval.ZERO, dma.launch.interval
        hbm_b, is_rd, is_wr, is_gath, dm_b, dpe_sl = 0.0, False, False, False, 0.0, 0
        all_pe = (1 << (chip.clusters * chip.cluster.pes)) - 1
        land_pes = reader_pes = trf_c_pes = trf_w_pes = 0
        match item:
            case work.Dpe():
                mask |= BIT_DPE | (BIT_VE if item.occupies_ve else 0)
                ln_iv = hd_iv = tu.dpe.launch.interval
                if item.unit is work.ComputeUnit.MAIN and item.trf_bank_conflict:
                    trf_c_pes = item.pe_mask or all_pe
                if item.read_bytes is not None:
                    dm_b = float(item.read_bytes)
                elif item.macs > 0:
                    dpe_sl = min(chip.slices, max(1, item.active_slices or chip.slices))
            case work.Ve():
                mask |= BIT_VE | (BIT_VRF_WRITE if item.run else 0)
                if item.bank_saturated:
                    mask |= ENG_BIT[Engine.TDMA]
                ln_iv = hd_iv = tu.dpe.launch.interval
                if item.fetch_bytes or item.commit_bytes:
                    reader_pes = all_pe
            case work.Te():
                mask |= BIT_TE | (ENG_BIT[Engine.TDMA] if item.bank_saturated else 0)
                hd_iv = tu.dpe.launch.interval
                ln_iv = hd_iv if item.slice_bytes is not None else Interval.ZERO
                raw = item.slice_bytes * chip.slices if item.slice_bytes else item.bytes_count
                dm_b = 2.0 * raw
                reader_pes = all_pe
            case work.Hbm():
                hbm_b = hbm.traffic(item, machine)
                is_rd, is_wr = item.direction is not HbmDirection.WRITE, item.direction.is_write
                is_gath = item.direction is HbmDirection.GATHER
                dm_b = float(item.bytes_count * item.replicas)
                if item.channel is Engine.TDMA:
                    ln_iv = dma.launch.interval
                    hd_iv = hbm.hold(item, machine)
                    act_sl = max(1, item.active_slices or chip.slices)
                    if (
                        item.direction is HbmDirection.READ
                        and dm_b >= act_sl * chip.cluster.pe.sram.page
                    ):
                        land_pes = item.pe_mask
            case work.Sram():
                s_fan = (
                    item.active_slices == 1
                    and item.slice_bytes is not None
                    and item.bytes_count > item.slice_bytes
                )
                if item.slice_bytes is not None and not s_fan:
                    if item.engine is Engine.SUB and item.target is not work.MemorySpace.TRF:
                        mask |= BIT_VRF_WRITE
                    elif item.engine is Engine.SUB and item.target is work.MemorySpace.TRF:
                        trf_w_pes = item.pe_mask or all_pe
                    ln_iv = hd_iv = tu.te.fill_overhead.interval
                    act = min(chip.slices, max(1, item.active_slices or chip.slices))
                    dm_b = float(max(item.bytes_count, item.slice_bytes * act))
                    reader_pes = item.pe_mask or all_pe
                else:
                    ln_iv = hd_iv = dma.launch.interval
                    dm_b = float(item.bytes_count * (1.0 + 1.0 / item.fanout))
            case work.Switch():
                if item.unit is work.ComputeUnit.SUB and item.target is not work.MemorySpace.TRF:
                    mask |= BIT_VRF_WRITE
                ln_iv = hd_iv = (
                    tu.te.fill_overhead.interval
                    if item.config == "CustomBroadcast"
                    else dma.launch.interval
                )
            case work.Link():
                mask |= ENG_BIT[Engine.MAIN] if item.channel is Engine.TDMA else 0
                if item.kind in (work.LinkKind.ALL_GATHER, work.LinkKind.ALL_TO_ALL):
                    mask |= ENG_BIT[item.channel]
                if item.bytes_count > 0:
                    hbm_b, is_rd, is_wr = float(item.bytes_count), True, True
                    dm_b = float(item.bytes_count) if item.channel is Engine.TDMA else 0.0
        if mask & ENG_BIT[Engine.TDMA]:
            owners = (
                item.pe_mask if isinstance(item, work.Hbm | work.Sram | work.Te | work.Ve) else 0
            )
            if owners:
                mask &= ~ENG_BIT[Engine.TDMA]
            mask |= (owners or all_pe) << PE_SHIFT
        sram = chip.cluster.pe.sram
        read = written = 0
        match item:
            case work.Dpe():
                read = item.fetch_bytes or (item.fetch.slice_bytes if item.fetch else 0) or 0
                if not read and item.read_bytes:
                    slices = item.active_slices or chip.slices
                    dpe = tu.dpe
                    cols = dpe.fp8_cols if item.dtype.bits <= 8 else dpe.bf16_cols
                    width = slices * dpe.mac_rows * cols
                    issue = (item.macs + width - 1) // width
                    read = min(
                        (item.read_bytes + slices - 1) // slices,
                        issue * sram.slice_bw_bytes_per_cycle,
                    )
                written = item.commit_bytes
            case work.Ve():
                read, written = item.fetch_bytes, item.commit_bytes
            case work.Te():
                read = written = item.slice_bytes or item.bytes_count // chip.slices
            case work.Sram() | work.Switch():
                read = item.slice_bytes or item.bytes_count // chip.slices
            case work.Link() | work.Hbm():
                pass
        streams: list[Banks] = []
        if item.engine is Engine.MAIN:
            for write, volume in enumerate((read, written)):
                if not volume:
                    continue
                width = sram.slice_bw_bytes_per_cycle
                if isinstance(item, work.Dpe) and write and item.output:
                    width = item.output.byte_size(tu.ve.ways)
                dwell = item.dwell if isinstance(item, work.Dpe | work.Ve) else 1
                banks = width // sram.bank_bytes
                slots = (volume + width - 1) // width
                spacing = 1
                if isinstance(item, work.Dpe):
                    cols = tu.dpe.fp8_cols if item.dtype.bits <= 8 else tu.dpe.bf16_cols
                    steps = item.macs // (
                        (item.active_slices or chip.slices) * tu.dpe.mac_rows * cols
                    )
                    spacing = max(1, steps // slots)
                    dwell = item.dwell if write else 1
                streams.append(Banks(banks, slots, dwell, banks, spacing=spacing))
        sub_read = read if item.engine is Engine.SUB else 0
        return cls(
            mask, ln_iv, hd_iv, hbm_b, is_rd, is_wr, is_gath, dm_b, dpe_sl,
            tuple(streams), sub_read, land_pes, reader_pes, trf_c_pes, trf_w_pes,
        )  # fmt: skip


@dataclass(frozen=True, slots=True)
class FabricRates:
    """Physical HBM3 and DM-port ceilings for one `[lower, upper]` interval bound."""

    upper: bool
    hbm_seq: float
    hbm_rw: float
    hbm_gather_rw: float
    dm_port: float
    slice_dm_rate: float

    @classmethod
    def of(cls, machine: Machine, *, upper: bool) -> FabricRates:
        """Derives scalar HBM3 and DM-port bandwidth ceilings strictly from `Machine`."""
        chip, hbm = machine.chip, machine.chip.hbm
        seq_n = min(hbm.sequential.nominal, hbm.peak)
        rw_n = min(hbm.read_write.nominal, seq_n)
        gw_n = min(hbm.gather_write.nominal, rw_n)
        if upper:
            hbm_seq = max(1e-9, seq_n * (1.0 - hbm.sequential.tolerance))
            hbm_rw = max(1e-9, rw_n * (1.0 - hbm.read_write.tolerance))
            hbm_gw = max(1e-9, gw_n * (1.0 - hbm.gather_write.tolerance))
            clk = max(1e-9, chip.tcp_clock * (1.0 - chip.clock_tolerance))
        else:
            hbm_seq = min(seq_n * (1.0 + hbm.sequential.tolerance), hbm.peak)
            hbm_rw = min(rw_n * (1.0 + hbm.read_write.tolerance), hbm.peak)
            hbm_gw = min(gw_n * (1.0 + hbm.gather_write.tolerance), hbm.peak)
            clk = chip.tcp_clock
        slice_dm_rate = chip.cluster.pe.sram.slice_bw_bytes_per_cycle * clk
        return cls(upper, hbm_seq, hbm_rw, hbm_gw, chip.slices * slice_dm_rate, slice_dm_rate)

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
