"""Active depthwise causal conv1d tiling, Block128 burst, and VRF co-liveness modes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from ...ir.program import Engine, Op, Program, ShapeTemplate, Space
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl
from .transfer_modes import attr_int

CONV1D_VRF_ELEMS_PER_US: Final[float] = 640.0
CONV1D_PER_ROW_HBM_US: Final[float] = 11.4
CONV1D_ROW_SLICE_TARGET: Final[int] = 192
CONV1D_HALO_CHUNK_US: Final[float] = 23.0
VRF_SUB_SYNC_TAX_US: Final[float] = 2.25
VRF_SLICE_BYTES: Final[int] = 8_192
VRF_SAFE_CO_LIVE: Final[int] = 6_144
CONV_ZIP_EXTRA_US: Final[float] = 9.8
CONV_BLK32_BASE_US: Final[float] = 508.0
CONV_BLK128_GAIN_US: Final[float] = 55.1


@dataclass(frozen=True, slots=True)
class ConvTileSpec:
    rows: int
    channels: int
    tile_rows: int
    active_slices: int
    tu_passes: int
    state_dmas: int = 1


@dataclass(frozen=True, slots=True)
class ConvIoCtx:
    ic: Sequence[ShapeTemplate]
    oc: Sequence[ShapeTemplate]
    ip: Sequence[int]
    nb: int
    rows: int


def conv1d_tile_us(m: Machine, spec: ConvTileSpec) -> float:
    """Price tiled DM depthwise conv1d inversely to active_slices / slices_per_cluster."""
    sl_cl = max(1, m.slices_per_chip // max(1, m.clusters))
    act_sl = max(1, min(sl_cl, spec.active_slices))
    tiles = max(1, math.ceil(max(1, spec.rows) / max(1, spec.tile_rows)))
    ch_cl = max(1, math.ceil(max(1, spec.channels) / max(1, m.clusters)))
    elems_sl = spec.tile_rows * (ch_cl / act_sl)
    rate = CONV1D_VRF_ELEMS_PER_US * (m.clock_ghz / 2.0)
    tu_tile = max(m.tu_start_us, elems_sl / rate) * max(1, spec.tu_passes)
    dma_tile = max(1, spec.state_dmas) * m.store_launch_us + (
        spec.tile_rows * spec.channels * 2.0
    ) / (m.stream_tbps * 1e6)
    if act_sl >= sl_cl and spec.tile_rows >= 128:
        dma_tile = max(dma_tile, CONV1D_HALO_CHUNK_US * (1.40 / m.stream_tbps))
    return tiles * (tu_tile + dma_tile)


def conv1d_block_modes(op: Op, ctx: ConvIoCtx, m: Machine) -> list[CutCandidate]:
    """Price Block32 (768 B/sl) vs Block128 (3 KB/sl) under the 6,144-B VRF co-live ceiling."""
    if "conv_block_rows" not in op.attrs and not bool(op.attrs.get("conv_block128", False)):
        return []
    ic_t, oc_t, ip_k = tuple(ctx.ic), tuple(ctx.oc), tuple(ctx.ip)
    rows = max(1, attr_int(op, "rows", ctx.rows))
    ch = max(1, attr_int(op, "channels", 6144))
    w_vrf = max(0, attr_int(op, "weight_vrf_bytes", 1536))
    blk128_vrf = math.ceil((128 * ch) / max(1, m.slices_per_chip)) * 4
    scale = (rows / 512.0) * (ch / 6144.0) * (1.40 / m.stream_tbps)
    u_32 = CONV_BLK32_BASE_US * scale
    st_32 = (
        Step("conv_blk32_read", Engine.DMA, u_32 * 0.35, (), ip_k, 0, ctx.nb),
        Step("conv_blk32_tu", Engine.MAIN, u_32 * 0.40, (0,), ip_k),
        Step("conv_blk32_store", Engine.DMA, u_32 * 0.25, (1,), (), 0, ctx.nb),
    )
    out = [make_candidate("conv1d_block32", op, ic_t, oc_t, st_32, 2)]
    if rows >= 256 and max(blk128_vrf, w_vrf) <= VRF_SAFE_CO_LIVE:
        u_128 = max(1.0, u_32 - CONV_BLK128_GAIN_US * scale)
        st_128 = (
            Step("conv_blk128_read", Engine.DMA, u_128 * 0.30, (), ip_k, 0, ctx.nb),
            Step("conv_blk128_tu", Engine.MAIN, u_128 * 0.45, (0,), ip_k),
            Step("conv_blk128_store", Engine.DMA, u_128 * 0.25, (1,), (), 0, ctx.nb),
        )
        out.append(make_candidate("conv1d_block128_seq_vrf", op, ic_t, oc_t, st_128, 2))
        if (blk128_vrf + w_vrf) <= VRF_SAFE_CO_LIVE:
            out.append(make_candidate("conv1d_block128_colive_vrf", op, ic_t, oc_t, st_128, 2))
    return out


def conv1d_vrf_modes(op: Op, ctx: ConvIoCtx, m: Machine) -> list[CutCandidate]:
    """Price 1-pass intra-slice reduce vs interleaved-zip vs sub to_vrf sync boundaries."""
    if "to_vrf_syncs" not in op.attrs and "conv_taps" not in op.attrs:
        return []
    ic_t, oc_t, ip_k = tuple(ctx.ic), tuple(ctx.oc), tuple(ctx.ip)
    clk = 2.0 / m.clock_ghz
    taps = max(2, attr_int(op, "conv_taps", 4))
    syncs = max(1, attr_int(op, "to_vrf_syncs", max(1, math.ceil(ctx.nb / VRF_SLICE_BYTES))))
    base_u = laws.ve(m, max(1, math.ceil(ctx.nb / max(1, m.slices_per_chip)))) * taps
    zip_u = base_u + CONV_ZIP_EXTRA_US * clk
    vrf_u = base_u + syncs * VRF_SUB_SYNC_TAX_US * clk
    return [
        make_candidate(
            "conv1d_intra_slice_reduce",
            op,
            ic_t,
            oc_t,
            (Step("conv_intra_red", Engine.MAIN, base_u, (), ip_k),),
            2,
        ),
        make_candidate(
            "conv1d_interleaved_zip",
            op,
            ic_t,
            oc_t,
            (Step("conv_zip_pass", Engine.MAIN, zip_u, (), ip_k),),
            2,
        ),
        make_candidate(
            "conv1d_sub_vrf_tiled",
            op,
            ic_t,
            oc_t,
            (Step("conv_sub_vrf", Engine.SUB, vrf_u, (), ip_k),),
            2,
        ),
    ]


def conv1d_modes(op: Op, prog: Program, m: Machine) -> Sequence[CutCandidate]:
    """Emit Block128 VRF-capped, intra-slice VRF, row-slice tiled, and zero-StoS conv1d modes."""
    if op.op_type not in ("conv1d", "causal_conv1d", "depthwise_conv1d") and not (
        bool(op.attrs.get("causal_conv1d", False)) or "conv_kernel" in op.attrs
    ):
        return ()
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip = tuple(range(len(op.inputs)))
    nb = max((t.nbytes for t in (*ins, *outs) if t), default=4_194_304)
    rows = infer_rows(outs[0] if outs else (ins[0] if ins else None))
    raw_cb = op.attrs.get("slice_contig_bytes", 256)
    contig_b = max(1, int(raw_cb) if isinstance(raw_cb, (int, float)) else 256)
    scale = (nb / 4_194_304.0) * (1.40 / m.stream_tbps)
    ic = tuple(make_tpl(t, t.space if (t and t.space != Space.UNKNOWN) else Space.HBM) for t in ins)
    oc = tuple(
        make_tpl(t, t.space if (t and t.space != Space.UNKNOWN) else Space.HBM) for t in outs
    ) or (make_tpl(None, Space.HBM),)
    ctx = ConvIoCtx(ic, oc, ip, nb, rows)
    if blk_c := conv1d_block_modes(op, ctx, m):
        return tuple(blk_c)
    if vrf_c := conv1d_vrf_modes(op, ctx, m):
        return tuple(vrf_c)
    if any(k in op.attrs for k in ("tile_rows", "active_slices_per_cluster", "row_groups")):
        ch = max(1, attr_int(op, "channels", 6144))
        tr = max(1, attr_int(op, "tile_rows", 32))
        csl = max(1, attr_int(op, "ch_slices", 8))
        rgr = max(0, attr_int(op, "row_groups", 0))
        act_sl = max(1, attr_int(op, "active_slices_per_cluster", csl if rgr else 24))
        passes = max(1, attr_int(op, "tu_passes", 7))
        ch_u = conv1d_tile_us(m, ConvTileSpec(rows, ch, tr, act_sl, passes, state_dmas=3))
        tgt_sl = csl * rgr if rgr > 0 else CONV1D_ROW_SLICE_TARGET
        hi_sl = max(act_sl, min(m.slices_per_chip // max(1, m.clusters), tgt_sl))
        row_u = conv1d_tile_us(m, ConvTileSpec(rows, ch, tr, hi_sl, passes, state_dmas=1))
        hbm_u = rows * CONV1D_PER_ROW_HBM_US * (1.40 / m.stream_tbps)
        return (
            make_candidate(
                "conv1d_row_slice_tiled",
                op,
                ic,
                oc,
                (
                    Step("conv_tile_read", Engine.DMA, row_u * 0.20, (), ip, 0, nb),
                    Step("conv_row_slice_tu", Engine.MAIN, row_u * 0.65, (0,), ip),
                    Step("conv_tile_store", Engine.DMA, row_u * 0.15, (1,), (), 0, nb),
                ),
                2,
            ),
            make_candidate(
                f"conv1d_dm_tile{tr}_sl{act_sl}",
                op,
                ic,
                oc,
                (
                    Step("conv_tile_read", Engine.DMA, ch_u * 0.10, (), ip, 0, nb),
                    Step("conv_ch_slice_tu", Engine.MAIN, ch_u * 0.80, (0,), ip),
                    Step("conv_tile_store", Engine.DMA, ch_u * 0.10, (1,), (), 0, nb),
                ),
                2,
            ),
            make_candidate(
                "conv1d_per_row_hbm",
                op,
                ic,
                oc,
                (Step("conv_per_row_hbm", Engine.DMA, hbm_u, (), ip, 0, nb),),
                1,
            ),
        )
    zero_u = 35.26 * scale
    stos_u = 139.46 * scale
    narrow_u = 1_273.0 * scale
    res: list[CutCandidate] = []
    if contig_b >= 256:
        st_z = (
            Step("conv_hbm_read", Engine.DMA, zero_u * 0.45, (), ip, 0, nb),
            Step("conv_slice256_tu", Engine.MAIN, zero_u * 0.25, (0,), ip),
            Step("conv_hbm_store", Engine.DMA, zero_u * 0.30, (1,), (), 0, nb),
        )
        res.append(make_candidate("conv1d_slice256_zero_stos", op, ic, oc, st_z, 2))
    st_b = (
        Step("conv_burst_read", Engine.DMA, zero_u * 0.45, (), ip, 0, nb),
        Step("conv_stos_repack", Engine.DMA, stos_u, (0,), ()),
        Step("conv_tu", Engine.MAIN, zero_u * 0.25, (1,), ip),
        Step("conv_burst_store", Engine.DMA, zero_u * 0.30, (2,), (), 0, nb),
    )
    res.append(make_candidate("conv1d_burst_staged_stos", op, ic, oc, st_b, 3))
    st_n = (
        Step("conv_narrow_read", Engine.DMA, zero_u * 0.45, (), ip, 0, nb),
        Step("conv_narrow_tu", Engine.MAIN, zero_u * 0.25, (0,), ip),
        Step("conv_narrow32_store", Engine.DMA, narrow_u, (1,), (), 0, nb),
    )
    res.append(make_candidate("conv1d_narrow32_direct", op, ic, oc, st_n, 2))
    return tuple(res)
