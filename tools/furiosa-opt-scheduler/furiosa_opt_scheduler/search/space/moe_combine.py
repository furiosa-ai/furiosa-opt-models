"""Atomic ExpertCombine candidates: DM TDMA chip_shuffle, PDMA HBM shuffle, and SlotTable fold."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...cost.contention import write_64b_us
from ...ir.program import Engine, Op, Program, Space, dtype_bytes
from ...machine import laws, link_laws as ll, moe_laws as ml
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_tpl
from .moe_regimes import build_moe_cand, int_opt, live_rows_of

SLOTTABLE_SUSTAINED_TBPS: Final[float] = 1.053


def expert_combine_cands(op: Op, prog: Program, m: Machine, eff_c: int) -> Sequence[CutCandidate]:
    """Price DM TDMA chip_shuffle (256-row halves) vs PDMA HBM shuffle and single-chip DM fold."""
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ref = outs[0] if outs else (ins[0] if ins else None)
    live = live_rows_of(op, ref)
    hidden = max(256, int_opt(op, "hidden", 2048))
    experts = max(16, int_opt(op, "experts", 128))
    eb = dtype_bytes(ref.dtype) if ref else 2.0
    pay = ref.nbytes if (ref and ref.nbytes > 0) else max(256, round(live * hidden * eb))
    half_pay = max(256, round(min(live, 256) * hidden * eb))
    fold_u = ml.moe_dynamic_routing_us(m, live, experts, hidden, per_slice_scatter_bytes=256)
    fold_dm = max(
        laws.ve(m, max(1, math.ceil(pay / (m.slices_per_chip * eb)))), fold_u.fold_us * 0.25
    )
    ip = tuple(range(len(op.inputs)))
    dm_ic = [make_tpl(t, Space.DM) for t in ins]
    dm_oc = [make_tpl(t, Space.DM) for t in outs] or [make_tpl(None, Space.DM)]
    hbm_ic = [make_tpl(t, Space.HBM) for t in ins]
    hbm_oc = [make_tpl(t, Space.HBM) for t in outs] or [make_tpl(None, Space.HBM)]
    phase = str(op.attrs.get("phase", "")).lower()
    out: list[CutCandidate] = []
    if eff_c == 2 and half_pay <= m.tdma_shuffle_max_bytes:
        act_sl = min(m.slices_per_chip, max(1, half_pay // max(1, m.tdma_shuffle_min_slice_bytes)))
        ps = max(m.tdma_shuffle_min_slice_bytes, half_pay // max(1, act_sl))
        if ll.prefer_tdma_chip_shuffle(m, pay, per_slice_bytes=ps, tile_bytes=half_pay):
            tdma_u = ll.tdma_chip_shuffle(m, pay, per_slice_bytes=ps, tile_bytes=half_pay)
            st_t = (
                (Step("tdma_chip_shuffle_half", Engine.COLLECTIVE, tdma_u, (), ip, pay),)
                if phase == "begin"
                else (
                    Step("combine_fold_dm", Engine.MAIN, fold_dm, (), ip),
                    Step("tdma_chip_shuffle_half", Engine.COLLECTIVE, tdma_u, (0,), (), pay),
                )
            )
            out.append(
                build_moe_cand(
                    "combine_tdma_chip_shuffle_dm",
                    op,
                    dm_ic,
                    dm_oc,
                    st_t,
                    sram=3,
                    trf=0.0,
                    tile_rows=min(live, 256),
                    buf=2,
                    pkey="combine_tdma_chip_shuffle_dm",
                    code_bytes=40_960,
                )
            )
    if eff_c >= 2:
        pdma_u = ll.pdma_hbm_shuffle(m, pay, concurrent_hbm_traffic=True)
        st_p = (
            (Step("hbm_chip_shuffle", Engine.COLLECTIVE, pdma_u, (), ip, pay),)
            if phase == "begin"
            else (
                Step(
                    "combine_store_hbm",
                    Engine.DMA,
                    laws.store(m, pay, 256, active_slices=512),
                    (),
                    ip,
                    0,
                    pay,
                ),
                Step("hbm_chip_shuffle", Engine.COLLECTIVE, pdma_u, (0,), (), pay),
                Step("combine_ve_main", Engine.MAIN, fold_dm, (1,), ip),
            )
        )
        out.append(
            build_moe_cand(
                "combine_pdma_hbm_shuffle",
                op,
                hbm_ic if phase != "begin" else dm_ic,
                hbm_oc,
                st_p,
                sram=2,
                trf=0.0,
                tile_rows=min(live, 256),
                buf=1,
                pkey="combine_pdma_hbm_shuffle",
                code_bytes=49_152,
            )
        )
    else:
        out.append(
            build_moe_cand(
                "combine_dm_sub",
                op,
                dm_ic,
                dm_oc,
                (Step("combine_sub", Engine.SUB, fold_dm, (), ip),),
                sram=2,
                trf=0.0,
                tile_rows=min(live, 256),
                buf=1,
                pkey="combine_dm_sub",
                code_bytes=24_576,
            )
        )
        out.append(
            build_moe_cand(
                "combine_dm_main",
                op,
                dm_ic,
                dm_oc,
                (Step("combine_ve_main", Engine.MAIN, fold_dm, (), ip),),
                sram=2,
                trf=0.0,
                tile_rows=min(live, 256),
                buf=1,
                pkey="combine_dm_main",
                code_bytes=24_576,
            )
        )
    slot_b = int_opt(op, "slot_table_bytes", 0)
    c_slots = int_opt(op, "combine_slots", 0)
    if slot_b > 0 or c_slots > 0:
        sb = slot_b if slot_b > 0 else max(256, live * c_slots * hidden * 2)
        bw_u = sb / (SLOTTABLE_SUSTAINED_TBPS * (m.stream_tbps / 1.40) * 1e6)
        cliff_u = write_64b_us(128, m.slices_per_chip, m.stream_tbps) * max(1, live // 256)
        out.append(
            build_moe_cand(
                "combine_slottable_wide256",
                op,
                hbm_ic,
                hbm_oc,
                (Step("slottable_hbm_wide256", Engine.DMA, bw_u, (), ip, 0, sb),),
                sram=2,
                trf=0.0,
                tile_rows=min(live, 256),
                buf=2,
                pkey="combine_slottable_wide256",
                code_bytes=40_960,
            )
        )
        out.append(
            build_moe_cand(
                "combine_slottable_narrow128",
                op,
                hbm_ic,
                hbm_oc,
                (Step("slottable_hbm_narrow128", Engine.DMA, bw_u + cliff_u, (), ip, 0, sb),),
                sram=2,
                trf=0.0,
                tile_rows=min(live, 256),
                buf=1,
                pkey="combine_slottable_narrow128",
                code_bytes=40_960,
            )
        )
    return tuple(out)
