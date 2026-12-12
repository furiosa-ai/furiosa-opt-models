"""Silicon-calibrated attention and indexer cut generator (BF16/FP8 PV, b1/b2/b3 rotation)."""

from __future__ import annotations

import math
from typing import NamedTuple

from ...ir.program import Engine, Op, Program, ShapeTemplate, Space, TensorSpec
from ...machine import kernel_laws as kl, laws
from ...machine.spec import Machine
from .attend_modes import append_attend_store, emit_attend_active_modes, infer_attend_geom
from .attend_overlap import fixed_base_us
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl


class AttendDma(NamedTuple):
    total: float
    pro: float
    kv_b: int


def infer_attend_macs(
    op: Op, ins: list[TensorSpec | None], ot: TensorSpec | None, rows: int, kv_b: int
) -> int:
    if ot and ot.macs > 0:
        return ot.macs
    qd, ctx, _, causal = infer_attend_geom(op, ins, rows, kv_b)
    return max(1, (1 if causal else 2) * rows * qd * ctx)


def with_store(st: list[Step], su: float, ot: TensorSpec | None) -> tuple[Step, ...]:
    return tuple(append_attend_store(st, su, ot))


def piped_steps(
    tag: str,
    dma: AttendDma,
    mu: float,
    w: int,
    ip: tuple[int, ...],
    su: float,
    ot: TensorSpec | None,
) -> tuple[Step, ...]:
    if dma.total > 0 and w > 1:
        pb = math.ceil(dma.kv_b / w) if dma.kv_b > 0 else 0
        rem_u, rem_b = max(0.0, dma.total - dma.pro), max(0, dma.kv_b - pb)
        st = [
            Step("kv_gather_pro", Engine.DMA, dma.pro, (), ip, 0, pb),
            Step("kv_gather_hoist", Engine.DMA, rem_u, (0,), ip, 0, rem_b),
            Step(f"{tag}_body", Engine.MAIN, mu * (w - 1) / w, (0,), ip),
            Step(f"{tag}_tail", Engine.MAIN, mu / w, (1, 2), ip),
        ]
    else:
        st = (
            [Step("kv_gather", Engine.DMA, dma.total, (), ip, 0, dma.kv_b)] if dma.total > 0 else []
        )
        st.append(Step(tag, Engine.MAIN, mu, (0,) if st else (), ip))
    return with_store(st, su, ot)


def rot_steps(
    tag: str,
    dma: AttendDma,
    mu: float,
    w: int,
    ip: tuple[int, ...],
    su: float,
    ot: TensorSpec | None,
    tus: float,
) -> tuple[Step, ...]:
    pb = math.ceil(dma.kv_b / w) if dma.kv_b > 0 else 0
    mr = max(0.5 * mu, mu - (w - 1) * tus)
    t0 = mr / (2.0 * w)
    rem_u, rem_b = max(0.0, dma.total - dma.pro), max(0, dma.kv_b - pb)
    st = [
        Step("kv_gather_pro", Engine.DMA, dma.pro, (), ip, 0, pb),
        Step(f"{tag}_qk_pro", Engine.MAIN, t0, (0,), ip),
        Step("kv_gather_rot", Engine.DMA, rem_u, (0,), ip, 0, rem_b),
        Step(f"{tag}_qk_pv_rot", Engine.MAIN, max(0.1, mr - 2.0 * t0), (1,), ip),
        Step(f"{tag}_pv_tail", Engine.MAIN, t0, (2, 3), ip),
    ]
    return with_store(st, su, ot)


def attend_candidates(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip, ot = tuple(range(len(op.inputs))), (outs[0] if outs else None)
    rows = infer_rows(ot or (ins[0] if ins else None))
    kv_b = sum(t.nbytes for t in ins if t and t.space == Space.HBM)
    qt = ins[0] if ins else None
    qb = (
        qt.nbytes
        if (qt and qt.space == Space.DM and qt.dtype not in ("i32", "u32", "int32"))
        else 0
    )
    ob, ops_c = (ot.nbytes if ot else 0), infer_attend_macs(op, ins, ot, rows, kv_b)
    qd, ctx, kv_dim, causal = infer_attend_geom(op, ins, rows, kv_b)
    rest, rand = (ot.restore_elems if ot else 0), bool(op.attrs.get("random_512b", True))
    pkt_raw = op.attrs.get("out_packet_max", 64)
    pkt_max = int(pkt_raw) if isinstance(pkt_raw, (int, float)) else 64
    allow_fp8_pv = bool(op.attrs.get("allow_fp8_pv", True)) and pkt_max >= 64
    is_idx = bool(ot and ot.dtype in ("i32", "u32", "int32"))
    ic = tuple(make_tpl(t, Space.HBM if (t and t.space == Space.HBM) else Space.DM) for t in ins)
    v_cap = max(1, int(m.slices_per_chip * m.vrf_kib * 1024))
    vho = (
        max(1, math.ceil(rest / v_cap)) * (m.tu_start_us + m.sync_us + m.core_sync_us)
        if rest > 0
        else 0.0
    )
    res: list[CutCandidate] = []
    long_flash = not is_idx and qd < 16384 and rows >= 256 and ctx >= 512
    tr_opts = (32, 64, *(t for t in (512, 1024, 4096) if t <= rows)) if long_flash else (32, 64)
    for tr in tr_opts:
        w, er = max(1, math.ceil(rows / tr)), min(rows, tr)
        pad_r = (w * tr) / max(1, rows) if rows >= tr else 1.0
        ad = laws.attend_dma_cost(
            m, kv_b, qb, ob, rows, tr, ctx, qd, causal=causal, rand=rand, is_idx=is_idx
        )
        dma, blk_pg, pipe_w = AttendDma(ad.total, ad.pro, ad.kv_eff), ad.block_paged, ad.pipe_w
        pw = (
            laws.prefill_window_cost(m, rows, qd, ctx, ad.kv_eff)
            if (causal and not is_idx and rows >= 256 and ctx > 512)
            else None
        )
        ops_eff = round(ops_c * pad_r)
        te_rest = (
            laws.te_f8_transpose_us(m, math.ceil(rest / m.slices_per_chip), in_rows=8)
            if rest > 0
            else 0.0
        )
        for sp in (Space.DM, Space.HBM):
            oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
            su = laws.store(m, ob, 256, active_slices=512) if (sp == Space.HBM and ob > 0) else 0.0
            s = sp.lower()

            def emit(
                nm: str,
                st: tuple[Step, ...],
                sr: int,
                bf: int = 1,
                lm: str = "sequential",
                *,
                oc_cur: tuple[ShapeTemplate, ...] = oc,
                er_cur: int = er,
            ) -> None:
                res.append(
                    make_candidate(nm, op, ic, oc_cur, st, sr, 32.0, 8.0, er_cur, bf, "", "", lm)
                )

            if is_idx:
                mu = (
                    laws.mac(m, ops_eff, fp8=bool(ot and ot.fp8), tu_cmds=w)
                    + laws.fp4_restore(m, rest)
                    + te_rest
                    + vho
                )
                du_kv = (
                    laws.paged_kv_gather(
                        m, ad.kv_eff, math.ceil(ad.kv_eff / m.sram_page_bytes), random_512b=rand
                    )
                    if ad.kv_eff
                    else 0.0
                )
                st = [Step("kv_gather", Engine.DMA, du_kv, (), ip, 0, kv_b)] if du_kv > 0 else []
                st.append(Step("attend_idx", Engine.MAIN, mu, (0,) if st else (), ip))
                emit(f"attend_idx_t{tr}_{s}", with_store(st, su, ot), 4)
                continue
            qk, pv = ops_eff // 2, ops_eff - ops_eff // 2
            ve_bc = kl.attend_softmax_bcast_us(m, rows, qd, ctx, kv_dim, w, causal=causal)
            mac_b = laws.mac(m, qk, fp8=bool(ot and ot.fp8), tu_cmds=w) + laws.mac(m, pv, tu_cmds=w)
            pipe_n = max(2, w * max(1, math.ceil(ctx / 2048)))
            core_b = (
                max(mac_b, ve_bc) + min(mac_b, ve_bc) / pipe_n
                if (long_flash and tr >= 256)
                else mac_b + ve_bc
            )
            mb = core_b + laws.fp4_restore(m, rest) + te_rest + vho
            d_1w = AttendDma(
                dma.total + (pw.single_us if pw else 0.0),
                dma.pro + (pw.single_us / pipe_w if pw else 0.0),
                dma.kv_b,
            )
            s1 = (
                [Step("kv_gather", Engine.DMA, d_1w.total, (), ip, 0, kv_b)]
                if d_1w.total > 0
                else []
            )
            s1.append(Step("attend_bf16_pv", Engine.MAIN, mb, (0,) if s1 else (), ip))
            emit(f"attend_bf16_pv_t{tr}_{s}", with_store(s1, su, ot), 4)
            if (
                long_flash
                and not causal
                and tr >= 256
                and not bool(op.attrs.get("shared_prefix", False))
                and bool(op.attrs.get("allow_fixed_base", True))
            ):
                core_fb = fixed_base_us(m, rows, qd, ctx, kv_dim, w, mac_b)
                m_fb = core_fb + laws.fp4_restore(m, rest) + te_rest + vho
                d_fb = AttendDma(dma.total, dma.total / pipe_n, dma.kv_b)
                st_fb = piped_steps("attend_fixed_base", d_fb, m_fb, pipe_n, ip, su, ot)
                emit(
                    f"attend_fixed_base_t{tr}_{s}",
                    st_fb,
                    6 if d_fb.total > 0 else 4,
                    2 if d_fb.total > 0 else 1,
                    "fixed_base",
                )
            if pw is not None:
                d_mw_add = max(0.0, pw.multi_us - pw.merge_us)
                d_mw = AttendDma(dma.total + d_mw_add, dma.pro + d_mw_add / pipe_w, dma.kv_b)
                st_mw = piped_steps("attend_bf16_mw", d_mw, mb + pw.merge_us, pipe_w, ip, su, ot)
                emit(
                    f"attend_bf16_pv_mw_t{tr}_{s}", st_mw, 7 if pipe_w > 1 else 6, 2, "multi_window"
                )
            if d_1w.total > 0 and pipe_w > 1:
                b2_nm = f"attend_bf16_pv_{'k128_' if (blk_pg and w == 1) else ''}b2_t{tr}_{s}"
                emit(
                    b2_nm,
                    piped_steps("attend_bf16", d_1w, mb, pipe_w, ip, su, ot),
                    7,
                    2,
                    "tile_fused",
                )
            b3_ps = tuple(
                max(1, math.ceil(max(b, 1) / (w * m.slices_per_chip))) for b in (qb, kv_b, ob)
            )
            b3_slots = kl.sram_page_slots(m, b3_ps, buffering=3, back_edge_pages=1)
            if d_1w.total > 0 and w >= 3 and b3_slots.fits:
                emit(
                    f"attend_bf16_pv_b3_t{tr}_{s}",
                    rot_steps("attend_bf16", d_1w, mb, w, ip, su, ot, m.tu_start_us),
                    max(10, b3_slots.total_pages),
                    3,
                    "rotated_pipe",
                )
            if not allow_fp8_pv:
                continue
            te_q = laws.te_f8_transpose_us(
                m, math.ceil(max(qb, ob, 4096) / m.slices_per_chip), in_rows=8, tu_cmds=w
            )
            p2 = w * m.bank_conflict_512b_factor * (m.tu_start_us + m.core_sync_us)
            mac_f = laws.mac(m, qk, fp8=True, tu_cmds=w) + laws.mac(m, pv, fp8=True, tu_cmds=w)
            core_f = (
                max(mac_f, ve_bc) + min(mac_f, ve_bc) / pipe_n
                if (long_flash and tr >= 256)
                else mac_f + ve_bc
            )
            mf = core_f + laws.fp4_restore(m, rest) + te_rest + te_q + p2 + vho
            pp = dma.total > 0 and w > 1
            emit(
                f"attend_fp8_pv_ppc2_t{tr}_{s}",
                piped_steps("attend_fp8", dma, mf, w, ip, su, ot),
                6 if pp else 4,
                2 if pp else 1,
                "tile_fused" if pp else "sequential",
            )
            if dma.total > 0 and w >= 3 and m.sram_pages >= 9:
                emit(
                    f"attend_fp8_pv_ppc2_b3_t{tr}_{s}",
                    rot_steps("attend_fp8", dma, mf, w, ip, su, ot, m.tu_start_us),
                    9,
                    3,
                    "rotated_pipe",
                )
    emit_attend_active_modes(op, prog, m, res)
    return tuple(res)
