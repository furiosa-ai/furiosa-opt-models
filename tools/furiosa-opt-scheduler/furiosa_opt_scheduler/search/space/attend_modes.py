"""Active attention search-space builders: Shared-KV 2-phase TRF and narrow N=2 decode."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from ...ir.program import Engine, Op, Program, Space, TensorSpec, dtype_bytes
from ...machine import kernel_laws as kl, laws
from ...machine.spec import Machine
from .attend_paged import AttendGeom, emit_paged_attend
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl


class AttendShape(NamedTuple):
    qd: int
    ctx: int
    kv_dim: int
    causal: bool


def infer_attend_geom(
    op: Op, ins: Sequence[TensorSpec | None], rows: int, kv_b: int
) -> AttendShape:
    qt, qd = (ins[0] if ins else None), 4096
    if qt is not None:
        nr = [v for k, v in qt.axes.items() if k not in ("Rows", "B", "M", "D0")]
        if nr:
            qd = max(1, math.prod(nr))
        elif qt.nbytes > 0:
            qd = max(1, int(qt.nbytes / max(1.0, rows * dtype_bytes(qt.dtype))))
    kvt = ins[1] if len(ins) >= 2 else None
    kv_dim = kvt.axes.get("KV", 0) if kvt is not None else 0
    causal, ca = bool(op.attrs.get("causal", False)), op.attrs.get("ctx")
    if isinstance(ca, int) and ca > 0:
        ctx = ca
    elif kvt is not None and kvt.axes.get("Ctx", 0) > 0:
        ctx = kvt.axes["Ctx"]
    else:
        ctx = rows if (causal and kv_b == 0) else 512
    return AttendShape(qd, ctx, kv_dim, causal)


def append_attend_store(st: list[Step], su: float, ot: TensorSpec | None) -> Sequence[Step]:
    if su > 0.0 and ot is not None:
        st.append(Step("attend_store", Engine.DMA, su, (len(st) - 1,), (), 0, ot.nbytes))
    return tuple(st)


def emit_attend_active_modes(op: Op, prog: Program, m: Machine, res: list[CutCandidate]) -> None:
    """Emit shared-KV 2-phase TRF (prefill >= 64 rows) and narrow N=2 decode (<= 16 rows) cuts."""
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ip, ot = tuple(range(len(op.inputs))), (outs[0] if outs else None)
    if ot and ot.dtype in ("i32", "u32", "int32"):
        return
    rows = infer_rows(ot or (ins[0] if ins else None))
    kv_b = sum(t.nbytes for t in ins if t and t.space == Space.HBM)
    qt = ins[0] if ins else None
    qb = (
        qt.nbytes
        if (qt and qt.space == Space.DM and qt.dtype not in ("i32", "u32", "int32"))
        else 0
    )
    ob = ot.nbytes if ot else 0
    g_raw = infer_attend_geom(op, ins, rows, kv_b)
    qd, ctx, kv_dim, causal = int(g_raw[0]), int(g_raw[1]), int(g_raw[2]), bool(g_raw[3])
    if qd >= 16384:
        return
    ops_c = ot.macs if (ot and ot.macs > 0) else max(1, (1 if causal else 2) * rows * qd * ctx)
    rest, rand = (ot.restore_elems if ot else 0), bool(op.attrs.get("random_512b", True))
    v_cap = max(1, int(m.slices_per_chip * m.vrf_kib * 1024))
    vho = (
        max(1, math.ceil(rest / v_cap)) * (m.tu_start_us + m.sync_us + m.core_sync_us)
        if rest
        else 0.0
    )
    te_r = (
        laws.te_f8_transpose_us(m, math.ceil(rest / m.slices_per_chip), in_rows=8) if rest else 0.0
    )
    ic = tuple(make_tpl(t, Space.HBM if (t and t.space == Space.HBM) else Space.DM) for t in ins)
    qk, pv, fp8_o = ops_c // 2, ops_c - ops_c // 2, bool(ot and ot.fp8)
    geom = AttendGeom(rows, qd, ctx, kv_dim, causal, kv_b, qb, ob, ops_c, rest, rand, te_r, vho)
    emit_paged_attend(op, ins, outs, m, geom, res)

    if rows >= 64 and not rand and (causal or bool(op.attrs.get("shared_prefix", False))):
        rw_attr = op.attrs.get("rest_windows")
        rest_w = (
            max(0, int(rw_attr))
            if isinstance(rw_attr, (int, float))
            else max(0, math.ceil(ctx / 512) - 1)
        )
        win_n = rest_w + 1
        kv_du = (
            laws.paged_kv_gather(m, kv_b, 0, random_512b=False, block_paged=True)
            if kv_b > 0
            else 0.0
        )
        q_du = (m.gather_start_us + qb / (m.gather_tbps * 1e6)) if qb > 0 else 0.0
        o_du = (m.scatter_start_us + ob / (1e6 * m.burst_tbps)) if ob > 0 else 0.0
        dma_tot, dma_pro = kv_du + q_du + o_du, (kv_du + q_du + o_du) / win_n
        kv_sl = max(0.05, (max(kv_b, rows * max(1, kv_dim) * 2) / m.slices_per_chip) / m.slab_bytes)
        sub_u = laws.sto_trf(m, kv_sl, stationary=True)
        mac_u = laws.mac(m, qk, fp8=fp8_o, tu_cmds=win_n) + laws.mac(m, pv, tu_cmds=win_n)
        ve_sh = kl.attend_softmax_bcast_us(m, rows, qd, ctx, kv_dim, 1, causal=causal)
        shared_pfx = bool(op.attrs.get("shared_prefix", False))
        pipe_n = max(2, win_n * max(1, math.ceil(rows / 128)))
        core_sh = (
            max(mac_u, ve_sh) + min(mac_u, ve_sh) / pipe_n
            if (shared_pfx and rows >= 256)
            else mac_u + ve_sh
        )
        fold_u = (
            rest_w
            * laws.tdma(m, max(64, math.ceil(ob / m.slices_per_chip)), run_bytes=256)
            / pipe_n
            if (rest_w >= 1 and ob > 0 and shared_pfx)
            else 0.0
        )
        main_u = core_sh + fold_u + laws.fp4_restore(m, rest) + te_r + vho
        for sp in (Space.DM, Space.HBM):
            oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
            su = laws.store(m, ob, 256, active_slices=512) if (sp == Space.HBM and ob > 0) else 0.0
            pb = math.ceil(kv_b / win_n) if kv_b > 0 else 0
            st: list[Step] = []
            if dma_tot > 0.0 and win_n > 1:
                st.append(Step("shared_kv_pro", Engine.DMA, dma_pro, (), ip, 0, pb))
                st.append(
                    Step(
                        "shared_kv_body",
                        Engine.DMA,
                        max(0.0, dma_tot - dma_pro),
                        (0,),
                        ip,
                        0,
                        max(0, kv_b - pb),
                    )
                )
                st.append(Step("trf_load_2phase", Engine.SUB, sub_u, (0,), ip))
                st.append(
                    Step("shared_kv_main_body", Engine.MAIN, main_u * (win_n - 1) / win_n, (0,), ip)
                )
                st.append(Step("shared_kv_main_tail", Engine.MAIN, main_u / win_n, (1, 3), ip))
            else:
                if dma_tot > 0.0:
                    st.append(Step("shared_kv_gather", Engine.DMA, dma_tot, (), ip, 0, kv_b))
                st.append(Step("trf_load_2phase", Engine.SUB, sub_u, (0,) if st else (), ip))
                st.append(
                    Step("shared_kv_main", Engine.MAIN, main_u, (0,) if dma_tot > 0.0 else (), ip)
                )
            mw_t = "mw_" if rest_w >= 1 else ""
            res.append(
                make_candidate(
                    f"attend_shared_kv_2phase_trf_{mw_t}{sp.lower()}",
                    op,
                    ic,
                    oc,
                    tuple(append_attend_store(st, su, ot)),
                    6,
                    32.0,
                    8.0,
                    min(rows, 64),
                    2 if (dma_tot > 0.0 and win_n > 1) else 1,
                    "",
                    "",
                    "shared_kv_2phase_trf",
                )
            )

    if rows <= 16 and not causal:
        w = max(1, math.ceil(rows / 8))
        blk_pg = not rand and kv_b > 0 and ctx >= 256
        pipe_w = max(w, max(2, math.ceil(ctx / (128 if blk_pg else 512))))
        kv_pgs = math.ceil(kv_b / m.sram_page_bytes) if kv_b > 0 else 0
        du_kv = (
            laws.paged_kv_gather(m, kv_b, kv_pgs, random_512b=rand, block_paged=blk_pg)
            if kv_b > 0
            else 0.0
        )
        du_q = (m.gather_start_us + qb / (m.gather_tbps * 1e6)) if qb > 0 else 0.0
        du_o = (
            (m.scatter_start_us + min(rows, 8) * m.scatter_entry_us + ob / (1e6 * m.burst_tbps))
            if ob > 0
            else 0.0
        )
        pro_kv = (
            laws.paged_kv_gather(
                m,
                math.ceil(kv_b / pipe_w),
                math.ceil(kv_pgs / pipe_w),
                random_512b=rand,
                block_paged=blk_pg,
            )
            if kv_b > 0
            else 0.0
        )
        d_tot, d_pro = du_kv + du_q + du_o, pro_kv + (du_q + du_o) / pipe_w
        has_kv = 0 < kv_dim <= qd * 2
        if has_kv and kv_dim % 512 == 0 and qd % 256 == 0 and qd > kv_dim:
            hd = 256
        else:
            hd = 128 if (qd >= 128 and qd % 128 == 0) else max(64, qd)
        qh = max(1, qd // hd)
        split_k = max(1, m.slices_per_chip // max(1, rows * qh)) if ctx > 64 else 1
        kt = max(1, math.ceil(ctx / (64 * split_k)))
        tsteps = w * (kt + (math.ceil(math.log2(split_k)) if split_k > 1 else 0))
        sc_psl = max(1, math.ceil((rows * qh * ctx) / m.slices_per_chip))
        ve_n2 = (
            laws.ve(m, sc_psl * 4, tu_cmds=tsteps)
            + laws.ve(m, sc_psl * 2, sfu=True, tu_cmds=tsteps)
            + tsteps * laws.broadcast(m, 1, 8, 1, mode="tiles")
        )
        mac_n2 = laws.mac(m, qk, fp8=fp8_o, tu_cmds=w) + laws.mac(m, pv, tu_cmds=w)
        main_n2 = mac_n2 + ve_n2 + laws.fp4_restore(m, rest) + te_r + vho
        for sp in (Space.DM, Space.HBM):
            oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
            su = laws.store(m, ob, 256, active_slices=512) if (sp == Space.HBM and ob > 0) else 0.0
            pb = math.ceil(kv_b / pipe_w) if kv_b > 0 else 0
            st_n: list[Step] = []
            if d_tot > 0.0 and pipe_w > 1:
                st_n.append(Step("n2_kv_pro", Engine.DMA, d_pro, (), ip, 0, pb))
                st_n.append(
                    Step(
                        "n2_kv_hoist",
                        Engine.DMA,
                        max(0.0, d_tot - d_pro),
                        (0,),
                        ip,
                        0,
                        max(0, kv_b - pb),
                    )
                )
                st_n.append(
                    Step("n2_main_body", Engine.MAIN, main_n2 * (pipe_w - 1) / pipe_w, (0,), ip)
                )
                st_n.append(Step("n2_main_tail", Engine.MAIN, main_n2 / pipe_w, (1, 2), ip))
            else:
                if d_tot > 0.0:
                    st_n.append(Step("n2_kv_gather", Engine.DMA, d_tot, (), ip, 0, kv_b))
                st_n.append(Step("n2_main", Engine.MAIN, main_n2, (0,) if st_n else (), ip))
            k128_t = "k128_b2_" if (blk_pg and d_tot > 0.0 and pipe_w > 1) else ""
            res.append(
                make_candidate(
                    f"attend_narrow_decode_n2_{k128_t}{sp.lower()}",
                    op,
                    ic,
                    oc,
                    tuple(append_attend_store(st_n, su, ot)),
                    5 if (d_tot > 0.0 and pipe_w > 1) else 3,
                    16.0,
                    8.0,
                    min(rows, 8),
                    2 if (d_tot > 0.0 and pipe_w > 1) else 1,
                    "",
                    "",
                    "narrow_decode_n2",
                )
            )
