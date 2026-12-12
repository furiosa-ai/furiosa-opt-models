"""Active StoS shatter, burst fanout, HBM->HBM staircase, strided DMA, and conv1d VRF modes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...ir.program import Engine, Op, Program, ShapeTemplate, Space, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate
from .fusion import build_io_cuts
from .sram_modes import iter_wave_modes
from .transfer_modes import attr_int, indirect_gather_us, multicast_sram_us

VRF_SUB_SYNC_TAX_US: Final[float] = 2.25
VRF_SLICE_BYTES: Final[int] = 8_192
CONV_ZIP_EXTRA_US: Final[float] = 9.8
HBM2HBM_COPY_US: Final[float] = 1.06
DM_SHIFT_PACKED_US: Final[float] = 1.5
STOS_SHATTER_GBPS: Final[float] = 14.0
STOS_ALIGNED_GBPS: Final[float] = 200.0
DM_REPACK_XSLICE_GBPS: Final[float] = 155.0
DM_REPACK_FLOOR_US: Final[float] = 6.5
HBM_DIRECT_NORM_GBPS: Final[float] = 250.0
HBM_BCAST_256B_GBPS: Final[float] = 1_100.0
STRIDED_64B_TBPS: Final[float] = 0.287
WIDE_256B_TBPS: Final[float] = 1.30
DM_VIEW_SHATTER_GBPS: Final[float] = 0.17
TU_COMMIT_VIEW_US: Final[float] = 1.5


def conv1d_vrf_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip_t: Sequence[int],
    nb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Price 1-pass intra-slice reduce vs interleaved-zip vs sub to_vrf sync boundaries."""
    if "to_vrf_syncs" not in op.attrs and "conv_taps" not in op.attrs:
        return []
    ic_t, oc_t, ip_k = tuple(ic), tuple(oc), tuple(ip_t)
    clk = 2.0 / m.clock_ghz
    taps = max(2, attr_int(op, "conv_taps", 4))
    syncs = max(1, attr_int(op, "to_vrf_syncs", max(1, math.ceil(nb / VRF_SLICE_BYTES))))
    base_u = laws.ve(m, max(1, math.ceil(nb / max(1, m.slices_per_chip)))) * taps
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


def stos_shatter_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip_t: Sequence[int],
    tb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit HBM->HBM staircase, cross-cluster StoS gcd<=32 shatter, and burst_dm 8x->16x."""
    ic_t, oc_t, ip_k = tuple(ic), tuple(oc), tuple(ip_t)
    bw_sc, clk = m.stream_tbps / 1.40, 2.0 / m.clock_ghz
    out: list[CutCandidate] = []
    if "hbm_to_hbm_copies" in op.attrs:
        copies = max(1, attr_int(op, "hbm_to_hbm_copies", 32))
        stair_u = copies * HBM2HBM_COPY_US * clk
        shift_u = DM_SHIFT_PACKED_US * clk
        st_h2h = (Step("hbm2hbm_stair", Engine.DMA, stair_u, (), ip_k, 0, tb),)
        st_sh = (Step("dm_shift_pack", Engine.MAIN, shift_u, (), ip_k),)
        out.append(make_candidate("dma_hbm2hbm_staircase", op, ic_t, oc_t, st_h2h, 1))
        out.append(make_candidate("dma_dm_shift_direct", op, ic_t, oc_t, st_sh, 2))
    if "src_chunk" in op.attrs and "dst_chunk" in op.attrs and tb > 0:
        sc = max(1, attr_int(op, "src_chunk", 256))
        dc = max(1, attr_int(op, "dst_chunk", 96))
        shat = math.gcd(sc, dc) <= 32
        stos_bw = (STOS_SHATTER_GBPS if shat else STOS_ALIGNED_GBPS) * bw_sc
        stos_u = tb / (stos_bw * 1_000.0)
        hbm_u = m.gather_start_us + tb / (HBM_BCAST_256B_GBPS * bw_sc * 1_000.0)
        tiles = max(1, math.ceil(tb / max(1, m.slices_per_chip * m.flit_bytes)))
        bc1_u = m.broadcast1_start_us + tiles * m.broadcast1_tile_us
        nm = "stos_xcluster_shatter" if shat else "stos_xcluster_aligned"
        out.append(make_candidate(nm, op, ic_t, oc_t, (Step(nm, Engine.DMA, stos_u, (), ip_k),), 2))
        st_hbm = (Step("hbm_b256", Engine.DMA, hbm_u, (), ip_k, 0, tb),)
        st_bc1 = (Step("sw_bcast1", Engine.SUB, bc1_u, (), ip_k),)
        out.append(make_candidate("hbm_bcast_256b", op, ic_t, oc_t, st_hbm, 2))
        out.append(make_candidate("switch_bcast1", op, ic_t, oc_t, st_bc1, 2))
    if bool(op.attrs.get("burst_dm_fanout", False)) and tb > 0:
        dst_sl = max(16, attr_int(op, "dst_slices", 256))
        src_lo = max(1, attr_int(op, "src_slices", 16))
        fan_hi = max(16, dst_sl // src_lo)
        u_f8 = tb / (STOS_ALIGNED_GBPS * bw_sc * 1_000.0)
        u_fhi = u_f8 * (fan_hi / 8.0)
        st_f8 = (Step("burst_f8", Engine.DMA, u_f8, (), ip_k),)
        st_fhi = (Step(f"burst_f{fan_hi}", Engine.DMA, u_fhi, (), ip_k),)
        out.append(make_candidate("burst_dm_fan8", op, ic_t, oc_t, st_f8, 2))
        out.append(make_candidate(f"burst_dm_fan{fan_hi}", op, ic_t, oc_t, st_fhi, 2))
    if (
        bool(op.attrs.get("dm_cross_slice_repack", False)) or "repack_src_slices" in op.attrs
    ) and tb > 0:
        direct_u = tb / (HBM_DIRECT_NORM_GBPS * bw_sc * 1_000.0)
        stage_u = tb / (WIDE_256B_TBPS * bw_sc * 1e6)
        n_ten = max(1, attr_int(op, "repack_tensors", 1))
        repack_u = max(
            tb / (DM_REPACK_XSLICE_GBPS * bw_sc * 1_000.0), n_ten * DM_REPACK_FLOOR_US * clk
        )
        st_dir = (Step("direct_hbm_norm", Engine.DMA, direct_u, (), ip_k, 0, tb),)
        st_rep = (
            Step("stage_hbm_read", Engine.DMA, stage_u, (), ip_k, 0, tb),
            Step("dm_xslice_repack", Engine.DMA, repack_u, (0,), ()),
        )
        out.append(make_candidate("dma_direct_hbm_norm", op, ic_t, oc_t, st_dir, 2))
        out.append(make_candidate("dma_staged_dm_repack", op, ic_t, oc_t, st_rep, 3))
        if bool(op.attrs.get("allow_inter_transpose", False)):
            flits = max(1, math.ceil(tb / max(1, m.slices_per_chip * m.flit_bytes)))
            xp_u = laws.inter_transpose(m, flits, slice1=4, slice0=1)
            out.append(
                make_candidate(
                    "dma_inter_transpose_repack",
                    op,
                    ic_t,
                    oc_t,
                    (Step("inter_xp_repack", Engine.SUB, xp_u, (), ip_k),),
                    2,
                )
            )
    if (
        "dm_view_inner_bytes" in op.attrs or bool(op.attrs.get("strided_dm_view", False))
    ) and tb > 0:
        inner_b = max(1, attr_int(op, "dm_view_inner_bytes", 16))
        views = max(1, attr_int(op, "dm_view_copies", 4))
        if inner_b < 256:
            shat_u = tb / (DM_VIEW_SHATTER_GBPS * (inner_b / 16.0) * bw_sc * 1_000.0)
            tu_u = views * TU_COMMIT_VIEW_US * clk
            st_shat = (Step("dm_view_shat", Engine.DMA, shat_u, (), ip_k),)
            st_tu = (Step("tu_xp_commit", Engine.MAIN, tu_u, (), ip_k),)
            out.append(make_candidate("dm_view_strided_shatter", op, ic_t, oc_t, st_shat, 2))
            out.append(make_candidate("tu_transpose_commit_view", op, ic_t, oc_t, st_tu, 2))
    out.extend(iter_wave_modes(op, ic_t, oc_t, ip_k, tb, m))
    return out


def strided_dma_modes(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    ip: Sequence[int],
    tb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Price dense strided <256B HBM3 burst cliff (~287 GB/s) vs 256B wide + InterTranspose."""
    if ("strided_burst_bytes" not in op.attrs and "slice_burst_bytes" not in op.attrs) or tb <= 0:
        return []
    ip_t = tuple(ip)
    ic_h = build_io_cuts(op, list(ins), list(outs), Space.HBM).in_cuts
    oc_d = build_io_cuts(op, list(ins), list(outs), Space.DM).out_cuts
    bb = max(1, attr_int(op, "strided_burst_bytes", attr_int(op, "slice_burst_bytes", 64)))
    fan = max(1, attr_int(op, "multicast_factor", 1))
    sram_u = multicast_sram_us(m, tb, fan)
    scale = m.stream_tbps / 1.40
    narrow_tbps = (
        STRIDED_64B_TBPS * scale * (bb / 64.0)
        if bb <= 64
        else (
            (STRIDED_64B_TBPS + (WIDE_256B_TBPS - STRIDED_64B_TBPS) * ((bb - 64) / 192.0)) * scale
            if bb < 256
            else WIDE_256B_TBPS * scale
        )
    )
    eff_b = tb * fan if bb < 256 else tb
    narrow_u = max(m.gather_start_us + eff_b / (narrow_tbps * 1e6), sram_u)
    wide_u = max(m.gather_start_us + tb / (WIDE_256B_TBPS * scale * 1e6), sram_u)
    flits = max(1, math.ceil(tb / max(1, m.slices_per_chip * m.flit_bytes)))
    xp_u = laws.inter_transpose(m, flits, slice1=4, slice0=1)
    return [
        make_candidate(
            f"dma_strided_{bb}b",
            op,
            ic_h,
            oc_d,
            (Step(f"dma_st_{bb}b", Engine.DMA, narrow_u, (), ip_t, 0, tb),),
            2,
        ),
        make_candidate(
            "dma_wide256_transpose",
            op,
            ic_h,
            oc_d,
            (
                Step("dma_w256", Engine.DMA, wide_u, (), ip_t, 0, tb),
                Step("sub_inter_xp", Engine.SUB, xp_u, (0,), ()),
            ),
            2,
        ),
    ]


def wave_pad_gather(op: Op, prog: Program, m: Machine) -> list[CutCandidate]:
    """Price batched gather minimum-wave padding ceil(live/Rw)*Rw and leaf-local Rw=16/32."""
    if "min_wave_rows" not in op.attrs:
        return []
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    gb = (
        int(op.attrs["transfer_nbytes"])
        if "transfer_nbytes" in op.attrs
        else (
            outs[0].nbytes if (outs and outs[0]) else max((t.nbytes for t in ins if t), default=0)
        )
    )
    if gb <= 0:
        return []
    ip_t = tuple(range(len(op.inputs)))
    ic_h = build_io_cuts(op, ins, outs, Space.HBM).in_cuts
    oc_d = build_io_cuts(op, ins, outs, Space.DM).out_cuts
    live = max(1, attr_int(op, "live_local_rows", attr_int(op, "rows", 4)))
    rw_hi = max(1, attr_int(op, "min_wave_rows", 128))
    atom_b = max(1, attr_int(op, "page_atom_bytes", attr_int(op, "indirect_atom_bytes", 16_384)))
    rws = [(f"gather_wave_pad_rw{rw_hi}", rw_hi, 0.0)]
    if bool(op.attrs.get("allow_wave_branch", True)) and live <= 32 and rw_hi > 32:
        rws.append(("gather_wave_branch_rw16", 16, m.branch_exit_drain_us))
        rws.append(("gather_wave_branch_rw32", 32, m.branch_exit_drain_us))
    out: list[CutCandidate] = []
    for nm, rw, br_u in rws:
        pad_r = math.ceil(live / rw) * rw
        waves, eff_b = max(1, pad_r // rw), max(1, round(gb * (pad_r / live)))
        g_u = waves * indirect_gather_us(m, math.ceil(eff_b / waves), atom_b) + br_u
        st = (Step(f"g_rw{rw}", Engine.DMA, g_u, (), ip_t, 0, eff_b),)
        out.append(make_candidate(nm, op, ic_h, oc_d, st, 2))
    return out
