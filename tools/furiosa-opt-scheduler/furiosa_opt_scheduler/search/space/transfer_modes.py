"""Active HBM-resident shape views, indirect gather saturation, strided DMA, and multicast BW."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...cost.timeline import SRAM_WRITE_TBPS
from ...ir import program as pr
from ...ir.program import Engine, Op, OpRole, Space, TensorSpec
from ...machine import kernel_laws as kl, laws
from ...machine.spec import Machine
from . import factorize as fac
from .collective import SpCollectiveSpec
from .contraction_hw import CandSink
from .cuts import CutCandidate, Step, make_candidate, make_tpl
from .fusion import build_io_cuts
from .loop_steps import SP_PAIRS, SliceWork, build_contraction_steps, build_io

INDIRECT_CURVE = ((256, 0.30), (512, 0.51), (2_048, 0.635), (16_384, 1.20))
INDIRECT_DESC_RATE: Final[float] = 1200.0
STRIDED_64B_TBPS: Final[float] = 0.287
WIDE_256B_TBPS: Final[float] = 1.30


def indirect_gather_us(m: Machine, gb: int, atom_b: int, descs: int = 0) -> float:
    """Price indirect DmaGather across (atom_bytes, descs) burst and descriptor-rate floors."""
    if gb <= 0:
        return m.gather_start_us
    ab = max(1, atom_b)
    tbps = INDIRECT_CURVE[-1][1]
    if ab <= INDIRECT_CURVE[0][0]:
        tbps = INDIRECT_CURVE[0][1] * (ab / INDIRECT_CURVE[0][0])
    else:
        for (x0, y0), (x1, y1) in zip(INDIRECT_CURVE, INDIRECT_CURVE[1:], strict=False):
            if ab <= x1:
                tbps = y0 + (y1 - y0) * ((ab - x0) / (x1 - x0))
                break
    eff_descs = descs if descs > 0 else max(1, math.ceil(gb / ab))
    desc_u = eff_descs / (INDIRECT_DESC_RATE * (m.clock_ghz / 2.0))
    bw_u = gb / (tbps * (m.gather_tbps / 1.005) * 1e6)
    return m.gather_start_us + max(bw_u, desc_u)


def attr_int(op: Op, key: str, default: int = 0) -> int:
    raw = op.attrs.get(key)
    return int(raw) if isinstance(raw, (int, float)) else default


def multicast_sram_us(m: Machine, src_b: int, fanout: int) -> float:
    """Price TDMA HBM-to-DM multicast SRAM write amplification (hbm_bytes * fanout / bw_sram)."""
    if src_b <= 0 or fanout <= 1:
        return 0.0
    sw_tbps = SRAM_WRITE_TBPS * (m.stream_tbps / 1.40)
    return (src_b * fanout) / (sw_tbps * 1e6)


def other_candidates(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    ip: Sequence[int],
    nb: int,
    m: Machine,
) -> Sequence[CutCandidate]:
    """Emit zero-cost HBM view/reshape candidates alongside DM and Sub fallbacks."""
    ip_t = tuple(ip)
    eng, us = (Engine.SYNC, m.sync_us) if op.role == OpRole.SYNC else (Engine.MAIN, m.tu_start_us)
    if op.role == OpRole.OTHER and any(
        t is not None and t.space == Space.HBM for t in (*ins, *outs)
    ):
        is_view = op.op_type in ("lowlevelreshape", "lowlevelslice")
        all_hbm = all(t is None or t.space in (Space.HBM, Space.UNKNOWN) for t in (*ins, *outs))
        if is_view or all_hbm or nb > m.dm_page_bytes:
            ic_n = tuple(
                make_tpl(t, t.space if (t and t.space != Space.UNKNOWN) else Space.HBM) for t in ins
            )
            oc_n = tuple(
                make_tpl(t, t.space if (t and t.space != Space.UNKNOWN) else Space.HBM)
                for t in outs
            )
            st_h = (Step("other_hbm", Engine.MAIN, 0.0 if is_view else us, (), ip_t),)
            c_hbm = make_candidate("other_hbm", op, ic_n, oc_n, st_h, 0)
            if is_view or nb > m.dm_page_bytes:
                return (c_hbm,)
            io_d = build_io_cuts(op, list(ins), list(outs), Space.DM)
            c_dm = make_candidate(
                "other_dm", op, io_d.in_cuts, io_d.out_cuts, (Step("other", eng, us, (), ip_t),), 1
            )
            return (c_hbm, c_dm)
    io = build_io_cuts(op, list(ins), list(outs), Space.DM)
    out = [
        make_candidate(
            f"{op.role.value}_dm",
            op,
            io.in_cuts,
            io.out_cuts,
            (Step(op.role.value, eng, us, (), ip_t),),
            1,
        )
    ]
    if op.op_type == "mb_join":
        ioh = build_io_cuts(op, list(ins), list(outs), Space.HBM)
        out.append(
            make_candidate(
                "mb_join_hbm", op, ioh.in_cuts, ioh.out_cuts, (Step("sync", eng, us, (), ip_t),), 1
            )
        )
    if op.role == OpRole.OTHER:
        psl = max(1, math.ceil(nb / m.slices_per_chip))
        st = (Step(f"{op.role.value}_sub", Engine.SUB, laws.ve(m, psl, sub=True), (), ip_t),)
        out.append(make_candidate(f"{op.role.value}_sub_dm", op, io.in_cuts, io.out_cuts, st, 1))
    return tuple(out)


def indirect_gather_modes(
    op: Op,
    ins: Sequence[TensorSpec | None],
    outs: Sequence[TensorSpec | None],
    ip: Sequence[int],
    gb: int,
    m: Machine,
) -> list[CutCandidate]:
    """Price indirect DmaGather (atom_bytes, descs) curve vs wider page gathers and row sharing."""
    has_ind = (
        "indirect_burst_bytes" in op.attrs
        or "indirect_atom_bytes" in op.attrs
        or "indirect_descs" in op.attrs
        or "rows_per_wave" in op.attrs
        or bool(op.attrs.get("by_byte_offsets", False))
    )
    if not has_ind or gb <= 0:
        return []
    ip_t = tuple(ip)
    ic_h = build_io_cuts(op, list(ins), list(outs), Space.HBM).in_cuts
    oc_d = build_io_cuts(op, list(ins), list(outs), Space.DM).out_cuts
    bb = max(1, attr_int(op, "indirect_burst_bytes", attr_int(op, "indirect_atom_bytes", 256)))
    descs = attr_int(op, "indirect_descs", 0)
    ind_u = indirect_gather_us(m, gb, bb, descs)
    out: list[CutCandidate] = [
        make_candidate(
            f"gather_indirect_{bb}b",
            op,
            ic_h,
            oc_d,
            (Step(f"g_ind_{bb}b", Engine.DMA, ind_u, (), ip_t, 0, gb),),
            2,
        )
    ]
    pg_attr = attr_int(op, "page_atom_bytes", 0)
    if (
        pg_attr > bb
        or attr_int(op, "page_entries", 0) >= 32
        or bool(op.attrs.get("allow_page_gather", False))
    ):
        pg_b = pg_attr if pg_attr > bb else (2_048 if bb <= 256 else 16_384)
        pg_u = indirect_gather_us(m, gb, pg_b, math.ceil(gb / pg_b))
        out.append(
            make_candidate(
                f"gather_page_{pg_b}b",
                op,
                ic_h,
                oc_d,
                (Step(f"g_pg_{pg_b}b", Engine.DMA, pg_u, (), ip_t, 0, gb),),
                2,
            )
        )
    rpw = attr_int(op, "rows_per_wave", 1)
    if rpw > 1:
        uniq_b = max(256, math.ceil(gb / rpw))
        ld_u = m.gather_start_us + uniq_b / (m.random_512b_paged_gather_tbps * 1e6)
        bcast_u = kl.dmn_broadcast_us(m, max(m.flit_bytes, uniq_b // 64), min(256, rpw))
        st_sh = (
            Step("g_shared_ld", Engine.DMA, ld_u, (), ip_t, 0, uniq_b),
            Step("g_shared_bc", Engine.MAIN, bcast_u, (0,), ()),
        )
        out.append(make_candidate("gather_row_shared", op, ic_h, oc_d, st_sh, 2))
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
    out = [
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
    return out


def emit_scale_restore(
    w: SliceWork,
    seen: set[str],
    cands: list[CutCandidate],
    sp_meta: dict[str, SpCollectiveSpec],
) -> None:
    """Emit slice-parallel restore/scale-mul candidates for K=1, N=1, G>1 Tu ops."""
    m, (gc, mc, _, _), (ab, wb, ob) = w.m, w.dims, w.nbs
    _, _, oeb = (pr.dtype_bytes(d) for d in w.dts)
    asl = min(m.slices_per_chip, max(1, gc * mc))
    io_m = build_io(w, fac.ContractionCuts((), (), ()), asl, asl, 256)
    tot_el = max(gc * mc, round(ob / max(0.5, oeb))) if ob > 0 else gc * mc
    mac_u = laws.fp4_restore(m, round(tot_el * (m.slices_per_chip / max(1, asl)))) + w.qus
    sub_u = (
        laws.sto_trf(m, max(0.05, (wb / max(1, asl)) / m.slab_bytes), stationary=True)
        if wb > 0
        else 0.0
    )
    wdb, wdu = (wb, laws.gather(m, wb)) if (w.whbm and wb > 0) else (0, 0.0)
    ost_u = laws.store(m, ob, 256, active_slices=asl) if ob > 0 else 0.0
    sink = CandSink(w, io_m, False, w.topo or w.tm.tag, cands, sp_meta)
    for asp, osp in SP_PAIRS:
        cn = f"scale_restore_g{gc}{w.ptag}_{asp.lower()}_{osp.lower()}_{w.tm.tag}_r{mc}"
        if cn in seen:
            continue
        seen.add(cn)
        au, adb = (laws.gather(m, ab), ab) if (asp == Space.HBM and ab > 0) else (0.0, 0)
        bch = build_contraction_steps(
            1, 1, wdu, wdb, au, adb, sub_u, mac_u, ost_u, ob, 0.0, osp, mc
        )
        sink.add(cn, bch, asp, osp, 2, 1, "scale_restore", ab, ob)
