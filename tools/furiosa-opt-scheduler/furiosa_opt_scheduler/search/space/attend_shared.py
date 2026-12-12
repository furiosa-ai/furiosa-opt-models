"""Active 2-cluster shared-prefix multicast KV gather and 32-entry page sparse attention modes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...ir.program import Engine, Op, Program, ShapeTemplate, Space, TensorSpec, dtype_bytes
from ...machine import laws
from ...machine.spec import Machine
from .attend_overlap import emit_fold_overlap, emit_page_topk, emit_sub_attend, shared_fold_delta
from .burst_modes import float_attr, int_attr
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl
from .stos_modes import wave_pad_gather as wave_pad_gather
from .transfer_modes import indirect_gather_us

SHARED_MCAST_TBPS: Final[float] = 0.46
HETERO_GATHER_WIN_US: Final[float] = 397.5
LEAF_BRANCH_MAX_ROWS: Final[int] = 32
DIRECT_MCAST_TBPS: Final[float] = 1.63
MCAST_ROUNDTRIP_MULT: Final[float] = 2.25
DM_CONTEND_TBPS: Final[float] = 1.60
MCAST_OV_DM_TBPS: Final[float] = 0.74
SHARED_PAGE_WAVE_US: Final[float] = 137.57


SF_ATTRS = frozenset(
    {
        "direct_multicast_gather",
        "shared_fold_tile_rows",
        "shared_zerocopy_fold",
        "shared_page_waves",
        "shared_page_table",
        "attend_fold_windows",
        "fused_page_topk",
        "idx_scores_bytes",
        "sub_attend_blocks",
    }
)


def padded_wave_rows(live_rows: int, wave_rows: int) -> int:
    """Round live local rows up to minimum-wave height ceil(live / Rw) * Rw."""
    rw = max(1, wave_rows)
    return math.ceil(max(1, live_rows) / rw) * rw


def wave_pad_attend(op: Op, prog: Program, m: Machine) -> list[CutCandidate]:
    """Price minimum-wave padding, direct multicast gather, fused-fold, and shared-page KV."""
    wants_sf = any(k in op.attrs for k in SF_ATTRS)
    if "min_wave_rows" not in op.attrs and not wants_sf:
        return []
    from .attend_paged import PipeMode, emit_pipe_cands

    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ot = outs[0] if outs else None
    rows = infer_rows(ot or (ins[0] if ins else None))
    live = max(1, attr_int(op, "live_local_rows", rows))
    rw_hi = max(1, attr_int(op, "min_wave_rows", 128))
    kv_b = sum(t.nbytes for t in ins if t and t.space == Space.HBM)
    atom_b = attr_int(op, "page_atom_bytes", 16_384)
    qt, qd = (ins[0] if ins else None), 4096
    if qt is not None:
        nr = [v for k, v in qt.axes.items() if k not in ("Rows", "B", "M", "D0")]
        qd = (
            max(1, math.prod(nr))
            if nr
            else max(1, int(qt.nbytes / max(1.0, rows * dtype_bytes(qt.dtype))))
        )
    ctx = attr_int(op, "ctx", 512)
    base_macs = ot.macs if (ot and ot.macs > 0) else max(1, 2 * live * qd * ctx)
    fp8_o = bool(ot and ot.fp8)
    ic = tuple(make_tpl(t, Space.HBM if (t and t.space == Space.HBM) else Space.DM) for t in ins)
    if wants_sf and "min_wave_rows" not in op.attrs:
        res_sf: list[CutCandidate] = []
        qk, pv = base_macs // 2, base_macs - base_macs // 2
        if "attend_fold_windows" in op.attrs:
            emit_fold_overlap(op, ic, outs, m, kv_b, res_sf)
        emit_page_topk(op, ic, outs, m, kv_b, res_sf)
        emit_sub_attend(op, ic, outs, m, kv_b, res_sf)
        shared_fold_modes(
            op, ic, outs, m, rows=rows, kv_b=kv_b, qk=qk, pv=pv, fp8_o=fp8_o, res=res_sf
        )
        return res_sf
    specs = [(f"wave_pad_rw{rw_hi}", rw_hi, 0.0)]
    if (
        bool(op.attrs.get("allow_wave_branch", True))
        and live <= LEAF_BRANCH_MAX_ROWS
        and rw_hi > 32
    ):
        specs.append(("wave_branch_rw16", 16, m.branch_exit_drain_us))
        specs.append(("wave_branch_rw32", 32, m.branch_exit_drain_us))
    res: list[CutCandidate] = []
    for tag, rw, br_u in specs:
        pad_r = padded_wave_rows(live, rw)
        ratio, waves = pad_r / live, max(1, pad_r // rw)
        eff_kv = max(1, round(kv_b * ratio)) if kv_b > 0 else 0
        g_u = (
            waves * indirect_gather_us(m, math.ceil(eff_kv / waves), atom_b) if eff_kv > 0 else 0.0
        )
        eff_ops = round(base_macs * ratio)
        qk, pv = eff_ops // 2, eff_ops - eff_ops // 2
        main_u = laws.mac(m, qk, fp8=fp8_o, tu_cmds=waves) + laws.mac(m, pv, tu_cmds=waves) + br_u
        pipe_w = max(2, waves)
        pm = PipeMode(tag, f"rw{rw}", g_u, g_u / pipe_w, eff_kv, main_u, pipe_w, 4, 16.0, rw)
        emit_pipe_cands(op, ic, outs, m, pm, res)
    return res


def attr_int(op: Op, key: str, default: int) -> int:
    return max(1, int_attr(op, key, default))


def attr_float(op: Op, key: str, default: float) -> float:
    return max(0.0, float_attr(op, key, default))


def shared_fold_modes(
    op: Op,
    ic_t: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    *,
    rows: int,
    kv_b: int,
    qk: int,
    pv: int,
    fp8_o: bool,
    res: list[CutCandidate],
) -> None:
    """Emit direct multicast DmaGather, TileRows fused-fold crossover, and innermost-W page KV."""
    ip, ic_k = tuple(range(len(op.inputs))), tuple(ic_t)
    bw_sc, clk = m.stream_tbps / 1.40, 2.0 / m.clock_ghz
    want_dm = bool(op.attrs.get("direct_multicast_gather", False))
    want_ff = "shared_fold_tile_rows" in op.attrs or bool(
        op.attrs.get("shared_zerocopy_fold", False)
    )
    if want_dm or want_ff:
        wins = attr_int(op, "prefix_windows", 32)
        mcast = max(2, attr_int(op, "prefix_multicast", 32))
        win_b = attr_int(op, "window_bytes", kv_b // wins if kv_b > 0 else 1_048_576)
        dm_b = win_b * mcast
        dir_u = max(
            m.gather_start_us + win_b / (m.gather_tbps * 1e6),
            dm_b / (DIRECT_MCAST_TBPS * bw_sc * 1e6),
        )
        rt_u, comp_u = (
            dir_u * MCAST_ROUNDTRIP_MULT,
            max(1.0, attr_float(op, "compute_window_us", 69.0)) * clk,
        )
        cont_u = (dm_b / (DM_CONTEND_TBPS * bw_sc * 1e6)) if dm_b >= 16_777_216 else 0.0
        dir_ov = (
            max(dir_u, dm_b / (MCAST_OV_DM_TBPS * bw_sc * 1e6))
            if (mcast >= 16 and dm_b >= 16_777_216)
            else dir_u
        )
        for sp in (Space.DM, Space.HBM):
            oc, sfx = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),), sp.lower()
            if want_dm:
                d_tot = dir_u if wins == 1 else (dir_u + (wins - 1) * max(comp_u + cont_u, dir_ov))
                r_tot = (
                    rt_u
                    if wins == 1
                    else (rt_u + (wins - 1) * (max(comp_u + cont_u, rt_u) + 6.95 * clk))
                )
                for nm, u in (("shared_direct_mcast", d_tot), ("shared_hbm_roundtrip", r_tot)):
                    st = (Step(nm, Engine.DMA, u, (), ip, 0, wins * win_b),)
                    res.append(make_candidate(f"attend_{nm}_{sfx}", op, ic_k, oc, st, 6))
            if want_ff:
                tr = attr_int(op, "shared_fold_tile_rows", 1)
                zc = bool(
                    op.attrs.get("zerocopy_early_valt", False)
                    or op.attrs.get("shared_zerocopy_fold", False)
                )
                dm_b_ff = tr * attr_int(op, "kv_groups", 4) * attr_int(op, "head_dim", 256) * 24
                unf_u = wins * max(comp_u + cont_u, dir_ov)
                delta = shared_fold_delta(tr, dm_b_ff, zc) * clk
                fus_u = wins * max(comp_u + cont_u + delta, dir_ov)
                for nm, u, pg in (
                    ("shared_fused_fold", fus_u, 6),
                    ("shared_unfused_fold", unf_u, 5),
                ):
                    st_ff = (Step(nm, Engine.MAIN, u, (), ip),)
                    res.append(make_candidate(f"attend_{nm}_{sfx}", op, ic_k, oc, st_ff, pg))
    if "shared_page_waves" in op.attrs or bool(op.attrs.get("shared_page_table", False)):
        w_cnt = attr_int(op, "shared_page_waves", max(1, math.ceil(rows / 64)))
        g_sh = indirect_gather_us(m, max(1, kv_b), attr_int(op, "page_atom_bytes", 16_384))
        saved_u = w_cnt * SHARED_PAGE_WAVE_US / bw_sc
        base_m = laws.mac(m, qk, fp8=fp8_o, tu_cmds=w_cnt) + laws.mac(m, pv, tu_cmds=w_cnt)
        for sp in (Space.DM, Space.HBM):
            oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
            for nm, gu, pg in (
                ("shared_page_inner_w", g_sh, 5),
                ("per_row_outer_w", g_sh + saved_u, 4),
            ):
                st = (
                    Step(f"{nm}_g", Engine.DMA, gu, (), ip, 0, kv_b),
                    Step(f"{nm}_m", Engine.MAIN, base_m, (0,), ip),
                )
                res.append(make_candidate(f"attend_{nm}_{sp.lower()}", op, ic_k, oc, st, pg))


def emit_shared_prefix(
    op: Op,
    ic: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    *,
    rows: int,
    kv_b: int,
    qk: int,
    pv: int,
    fp8_o: bool,
    res: list[CutCandidate],
) -> None:
    """Emit 2-cluster shared-prefix multicast + 2-slot dbuf and 32-entry page gather modes."""
    from .attend_paged import PipeMode, emit_pipe_cands

    if kv_b > 0 and (bool(op.attrs.get("page_32", False)) or attr_int(op, "page_entries", 0) >= 32):
        base_m = laws.mac(m, qk, fp8=fp8_o, tu_cmds=1) + laws.mac(m, pv, tu_cmds=1)
        g_pg = indirect_gather_us(m, kv_b, 16_384)
        g_tk = indirect_gather_us(m, kv_b, 512)
        for nm, gu in (("page32_gather", g_pg), ("token_512b_gather", g_tk)):
            pm = PipeMode(nm, "pg32", gu, gu / 2.0, kv_b, base_m, 2, 4, 16.0, min(rows, 64))
            emit_pipe_cands(op, ic, outs, m, pm, res)

    if not any(
        k in op.attrs for k in ("shared_prefix_dbuf", "prefix_multicast", "shared_prefix_clusters")
    ):
        return
    wins = attr_int(op, "prefix_windows", 4)
    mcast = max(2, attr_int(op, "prefix_multicast", 8))
    win_b = attr_int(op, "window_bytes", kv_b // wins if kv_b > 0 else 2_097_152)
    bw_sc = m.stream_tbps / 1.40
    g_win = max(
        m.gather_start_us + win_b / (m.gather_tbps * 1e6),
        (win_b * mcast) / (SHARED_MCAST_TBPS * bw_sc * 1e6),
    )
    pa_u = max(1.0, attr_float(op, "phase_a_us", 55.0))
    tl_u = attr_float(op, "tail_us", 15.6)
    carry_u = 28.0 * (2.0 / m.clock_ghz) if attr_int(op, "packed_tiles", 0) >= 4 else 0.0
    het_u = wins * HETERO_GATHER_WIN_US * (win_b / 2_097_152.0) / bw_sc
    ip, ic_t = tuple(range(len(op.inputs))), tuple(ic)
    for sp in (Space.DM, Space.HBM):
        oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
        rem_w = wins - 1
        st_db = (
            Step("pfx_g_pro", Engine.DMA, g_win, (), ip, 0, win_b),
            Step("pfx_g_body", Engine.DMA, rem_w * g_win, (0,), ip, 0, rem_w * win_b),
            Step("pfx_pa_body", Engine.MAIN, rem_w * pa_u, (0,), ip),
            Step("pfx_tail", Engine.MAIN, pa_u + wins * tl_u, (1, 2), ip),
        )
        st_sr = (
            Step("pfx_ser_g", Engine.DMA, wins * g_win, (), ip, 0, wins * win_b),
            Step("pfx_ser_m", Engine.MAIN, wins * (pa_u + tl_u + carry_u), (0,), ip),
        )
        st_ht = (
            Step("pfx_het_g", Engine.DMA, het_u, (), ip, 0, wins * win_b),
            Step("pfx_het_m", Engine.MAIN, wins * (pa_u + tl_u), (0,), ip),
        )
        for nm, st_c, pg in (
            ("shared_pfx_dbuf", st_db, 6),
            ("shared_pfx_serial", st_sr, 4),
            ("hetero_pfx_gather", st_ht, 4),
        ):
            res.append(make_candidate(f"attend_{nm}_{sp.lower()}", op, ic_t, oc, st_c, pg))
