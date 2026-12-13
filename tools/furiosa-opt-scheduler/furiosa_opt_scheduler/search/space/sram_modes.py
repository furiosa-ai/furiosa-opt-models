"""Active 2x/OutCl weight multicast, TDMA FIFO HoL, CustomBroadcast, and iterative wave modes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...cost.contention import MCAST_SMALL_MAX_BYTES, small_mcast_us, sub_bcast_us
from ...ir.program import Engine, Op, ShapeTemplate
from ...machine import laws
from ...machine.spec import Machine
from .burst_modes import aligned_store_modes as aligned_store_modes, float_attr, int_attr
from .cuts import CutCandidate, Step, make_candidate
from .stage_modes import outcl_wave_modes

TDMA_HBM_BCAST_GBPS: Final[float] = 902.0
RING_BCAST_NS_PER_PKT_HOP: Final[float] = 0.5
WAVE_STOS_SERIAL_US: Final[float] = 8.5
DM_ROUNDTRIP_US: Final[float] = 0.52
ROUTER_PACKED_US: Final[float] = 13.0
ROUTER_UNPACKED_US: Final[float] = 36.0


def bcast_ring_reject(m: Machine, packets: int, ring_size: int, tdma_bytes: int) -> bool:
    """Reject CustomBroadcast when packets*ring_size*0.5ns exceeds TDMA HBM broadcast time."""
    if packets <= 0 or ring_size <= 0 or tdma_bytes <= 0:
        return False
    clk = 2.0 / m.clock_ghz
    bw_sc = m.stream_tbps / 1.40
    ring_u = packets * ring_size * (RING_BCAST_NS_PER_PKT_HOP / 1_000.0) * clk
    tdma_u = tdma_bytes / (900_000.0 * bw_sc)
    return ring_u > tdma_u


def hbm_bcast_cand(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip_t: Sequence[int],
    tdma_bytes: int,
    m: Machine,
) -> CutCandidate:
    """Emit HBM->DM TDMA broadcast candidate (~902 GB/s) competing against CustomBroadcast."""
    bw_sc = m.stream_tbps / 1.40
    tdma_u = tdma_bytes / (TDMA_HBM_BCAST_GBPS * bw_sc * 1_000.0)
    st = (Step("tdma_hbm_bcast", Engine.DMA, tdma_u, (), tuple(ip_t), 0, tdma_bytes),)
    return make_candidate("tdma_hbm_bcast", op, tuple(ic), tuple(oc), st, 2)


def weight_mcast_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip_t: Sequence[int],
    src_b: int,
    m: Machine,
) -> list[CutCandidate]:
    """Emit 4x vs 2x weight multicast SRAM-write floor and tiny to_dm_view FIFO HoL modes."""
    ic_t, oc_t, ip_k = tuple(ic), tuple(oc), tuple(ip_t)
    out: list[CutCandidate] = []
    if ow := outcl_wave_modes(op, ic_t, oc_t, ip_k, src_b, m):
        out.extend(ow)
    elif (
        bool(op.attrs.get("allow_2x_multicast", False)) or int_attr(op, "multicast_factor", 0) >= 4
    ):
        fan_hi = max(4, int_attr(op, "multicast_factor", 4))
        sw_tbps = 1.22 * (m.stream_tbps / 1.40)
        u_hi = (src_b * fan_hi) / (sw_tbps * 1e6)
        u_2x = (src_b * 2) / (sw_tbps * 1e6)
        st_hi = (Step(f"mcast_w{fan_hi}x", Engine.DMA, u_hi, (), ip_k, 0, src_b),)
        st_2x = (Step("mcast_w2x", Engine.DMA, u_2x, (), ip_k, 0, src_b),)
        out.append(make_candidate(f"multicast_weight_{fan_hi}x", op, ic_t, oc_t, st_hi, 2))
        out.append(make_candidate("multicast_weight_2x", op, ic_t, oc_t, st_2x, 2))
    elif bool(op.attrs.get("allow_out_cluster", False)):
        fan_hi = max(2, int_attr(op, "multicast_factor", 2))
        sw_tbps = 1.22 * (m.stream_tbps / 1.40)
        st_hi = (
            Step(
                f"mcast_w{fan_hi}x",
                Engine.DMA,
                (src_b * fan_hi) / (sw_tbps * 1e6),
                (),
                ip_k,
                0,
                src_b,
            ),
        )
        st_1x = (Step("mcast_outcl", Engine.DMA, src_b / (sw_tbps * 1e6), (), ip_k, 0, src_b),)
        out.append(make_candidate(f"multicast_weight_{fan_hi}x", op, ic_t, oc_t, st_hi, 2))
        out.append(make_candidate("multicast_weight_outcl", op, ic_t, oc_t, st_1x, 2))
    if bool(op.attrs.get("sub_bcast1", False)) or "bcast1_slice1" in op.attrs:
        s0 = max(2, int_attr(op, "bcast1_slice0", int_attr(op, "slice0", 64)))
        s1 = max(1, int_attr(op, "bcast1_slice1", int_attr(op, "slice1", 4)))
        u_lo = sub_bcast_us(s1, m.broadcast1_start_us, m.clock_ghz)
        u_hi = sub_bcast_us(s0 * s1, m.broadcast1_start_us, m.clock_ghz)
        st_lo = (Step("sub_bc1_lo", Engine.SUB, u_lo, (), ip_k),)
        st_hi = (Step(f"sub_bc1_s0_{s0}", Engine.SUB, u_hi, (), ip_k),)
        out.append(make_candidate("sub_bcast1_s0_1", op, ic_t, oc_t, st_lo, 1))
        out.append(make_candidate(f"sub_bcast1_s0_{s0}", op, ic_t, oc_t, st_hi, 1))
    if "prefetch_window_us" in op.attrs:
        pre_u = max(1.0, float_attr(op, "prefetch_window_us", 42.0)) * (1.40 / m.stream_tbps)
        tu_u = max(1.0, float_attr(op, "tu_consumer_us", 31.0)) * (2.0 / m.clock_ghz)
        tiny_b = max(64, int_attr(op, "tiny_view_bytes", 512))
        tiny_u = laws.tdma(m, tiny_b, run_bytes=64)
        st_hol = (
            Step("wt_prefetch", Engine.DMA, pre_u, (), ip_k),
            Step("tiny_to_dm", Engine.DMA, tiny_u, (0,), ip_k),
            Step("tu_consumer", Engine.MAIN, tu_u, (1,), ()),
        )
        st_zdm = (
            Step("wt_prefetch", Engine.DMA, pre_u, (), ip_k),
            Step("tu_consumer", Engine.MAIN, tu_u, (), ip_k),
        )
        out.append(make_candidate("scale_tiny_to_dm_hol", op, ic_t, oc_t, st_hol, 2))
        out.append(make_candidate("scale_zero_dma_reshape", op, ic_t, oc_t, st_zdm, 2))
    if 0 < src_b <= MCAST_SMALL_MAX_BYTES and any(
        k in op.attrs for k in ("exact_slices", "target_slices", "exact_slice_mcast")
    ):
        full_sl = max(1, int_attr(op, "full_slices", m.slices_per_chip))
        act_sl = max(
            1, min(full_sl, int_attr(op, "exact_slices", int_attr(op, "target_slices", 64)))
        )
        base_u = src_b / (TDMA_HBM_BCAST_GBPS * (m.stream_tbps / 1.40) * 1_000.0)
        u_full = max(base_u, small_mcast_us(src_b, full_sl, m.clock_ghz))
        st_full = (Step(f"mcast_all{full_sl}", Engine.DMA, u_full, (), ip_k, 0, src_b),)
        out.append(make_candidate(f"multicast_small_all{full_sl}", op, ic_t, oc_t, st_full, 1))
        if act_sl < full_sl:
            u_act = max(base_u, small_mcast_us(src_b, act_sl, m.clock_ghz))
            st_act = (Step(f"mcast_exact{act_sl}", Engine.DMA, u_act, (), ip_k, 0, src_b),)
            out.append(make_candidate(f"multicast_small_exact{act_sl}", op, ic_t, oc_t, st_act, 1))
    return out


def iter_wave_modes(
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    ip_t: Sequence[int],
    tb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Price per-wave iterative DM/StoS loops vs single-wave 512-slice and dual-cluster routers."""
    ic_t, oc_t, ip_k = tuple(ic), tuple(oc), tuple(ip_t)
    clk = 2.0 / m.clock_ghz
    out: list[CutCandidate] = []
    if "iter_roundtrips" in op.attrs:
        waves = max(1, int_attr(op, "row_waves", 8))
        rts = max(1, int_attr(op, "iter_roundtrips", 38))
        stos_n = max(0, int_attr(op, "wave_stos_copies", 5))
        rt_u = rts * DM_ROUNDTRIP_US * clk
        w_stos = waves * stos_n * WAVE_STOS_SERIAL_US * clk
        w_rt = waves * rt_u
        st_rol = (
            (
                Step("iter_wave_stos", Engine.DMA, w_stos, (), ip_k),
                Step("iter_wave_rt", Engine.MAIN, w_rt, (0,), ip_k),
            )
            if stos_n > 0
            else (Step("iter_wave_rt", Engine.MAIN, w_rt, (), ip_k),)
        )
        out.append(make_candidate("iter_wave_rolled_stos", op, ic_t, oc_t, st_rol, 2))
        out.append(
            make_candidate(
                "iter_single_wave_512sl",
                op,
                ic_t,
                oc_t,
                (Step("iter_1wave_512", Engine.MAIN, rt_u, (), ip_k),),
                2,
            )
        )
    elif "wave_stos_copies" in op.attrs:
        stos_n = max(1, int_attr(op, "wave_stos_copies", 20))
        stos_u = stos_n * WAVE_STOS_SERIAL_US * clk
        fused_u = laws.ve(m, max(1, math.ceil(max(1, tb) / max(1, m.slices_per_chip))))
        out.append(
            make_candidate(
                "stos_wave_serialized",
                op,
                ic_t,
                oc_t,
                (Step("stos_wave_ser", Engine.DMA, stos_u, (), ip_k),),
                2,
            )
        )
        out.append(
            make_candidate(
                "dm_producer_fused_reduce",
                op,
                ic_t,
                oc_t,
                (Step("dm_fused_red", Engine.MAIN, fused_u, (), ip_k),),
                2,
            )
        )
    if "router_live_rows" in op.attrs or bool(op.attrs.get("dual_cluster_router", False)):
        live_r = max(1, int_attr(op, "router_live_rows", 512))
        base_w = max(1.0, float_attr(op, "router_wave_us", 48.0)) * clk
        u_1cl = math.ceil(live_r / 256) * base_w
        u_2cl = math.ceil(live_r / 512) * base_w
        out.append(
            make_candidate(
                "router_1cl_256sl",
                op,
                ic_t,
                oc_t,
                (Step("router_1cl", Engine.MAIN, u_1cl, (), ip_k),),
                1,
            )
        )
        out.append(
            make_candidate(
                "router_2cl_512sl",
                op,
                ic_t,
                oc_t,
                (Step("router_2cl", Engine.MAIN, u_2cl, (), ip_k),),
                2,
            )
        )
    if bool(op.attrs.get("packed_bf16_router", False)) or "router_topk" in op.attrs:
        exps = max(1, int_attr(op, "router_experts", 256))
        topk = max(1, int_attr(op, "router_topk", 8))
        if exps <= 256:
            scale = (topk / 8.0) * clk
            out.append(
                make_candidate(
                    "router_packed_bf16_topk",
                    op,
                    ic_t,
                    oc_t,
                    (Step("router_pk_bf16", Engine.MAIN, ROUTER_PACKED_US * scale, (), ip_k),),
                    2,
                )
            )
            out.append(
                make_candidate(
                    "router_unpacked_topk",
                    op,
                    ic_t,
                    oc_t,
                    (Step("router_unpk", Engine.MAIN, ROUTER_UNPACKED_US * scale, (), ip_k),),
                    2,
                )
            )
    return out
