"""Active 2-cluster shared-prefix multicast KV gather and 32-entry page sparse attention modes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

from ...ir.program import Engine, Op, Program, ShapeTemplate, Space, TensorSpec, dtype_bytes
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, infer_rows, make_candidate, make_tpl
from .fusion import build_io_cuts
from .transfer_modes import indirect_gather_us

SHARED_MCAST_TBPS: Final[float] = 0.46
HETERO_GATHER_WIN_US: Final[float] = 397.5
LEAF_BRANCH_MAX_ROWS: Final[int] = 32


def padded_wave_rows(live_rows: int, wave_rows: int) -> int:
    """Round live local rows up to minimum-wave height ceil(live / Rw) * Rw."""
    rw = max(1, wave_rows)
    return math.ceil(max(1, live_rows) / rw) * rw


def wave_pad_attend(op: Op, prog: Program, m: Machine) -> list[CutCandidate]:
    """Price minimum-wave padding ceil(live/Rw)*Rw and leaf-local Rw=16/32 branches."""
    if "min_wave_rows" not in op.attrs:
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
    if (
        bool(op.attrs.get("allow_wave_branch", True))
        and live <= LEAF_BRANCH_MAX_ROWS
        and rw_hi > 32
    ):
        rws.append(("gather_wave_branch_rw16", 16, m.branch_exit_drain_us))
        rws.append(("gather_wave_branch_rw32", 32, m.branch_exit_drain_us))
    out: list[CutCandidate] = []
    for nm, rw, br_u in rws:
        pad_r = padded_wave_rows(live, rw)
        waves, eff_b = max(1, pad_r // rw), max(1, round(gb * (pad_r / live)))
        g_u = waves * indirect_gather_us(m, math.ceil(eff_b / waves), atom_b) + br_u
        out.append(
            make_candidate(
                nm, op, ic_h, oc_d, (Step(f"g_rw{rw}", Engine.DMA, g_u, (), ip_t, 0, eff_b),), 2
            )
        )
    return out


def attr_int(op: Op, key: str, default: int) -> int:
    raw = op.attrs.get(key, default)
    return max(1, int(raw) if isinstance(raw, (int, float)) else default)


def attr_float(op: Op, key: str, default: float) -> float:
    raw = op.attrs.get(key, default)
    return max(0.0, float(raw) if isinstance(raw, (int, float)) else default)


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
    het_u = wins * HETERO_GATHER_WIN_US * (win_b / 2_097_152.0) / bw_sc
    ip, ic_t = tuple(range(len(op.inputs))), tuple(ic)
    for sp in (Space.DM, Space.HBM):
        oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
        st_db = (
            Step("pfx_g_pro", Engine.DMA, g_win, (), ip, 0, win_b),
            Step(
                "pfx_g_body",
                Engine.DMA,
                (wins - 1) * g_win,
                (0,),
                ip,
                0,
                (wins - 1) * win_b,
            ),
            Step("pfx_pa_body", Engine.MAIN, (wins - 1) * pa_u, (0,), ip),
            Step("pfx_tail", Engine.MAIN, pa_u + wins * tl_u, (1, 2), ip),
        )
        st_sr = (
            Step("pfx_ser_g", Engine.DMA, wins * g_win, (), ip, 0, wins * win_b),
            Step("pfx_ser_m", Engine.MAIN, wins * (pa_u + tl_u), (0,), ip),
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
