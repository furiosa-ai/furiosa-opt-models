"""Active 2-cluster shared-prefix multicast KV gather and 32-entry page sparse attention modes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from ...ir.program import Engine, Op, ShapeTemplate, Space, TensorSpec
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate, make_tpl
from .transfer_modes import indirect_gather_us

SHARED_MCAST_TBPS: Final[float] = 0.46
HETERO_GATHER_WIN_US: Final[float] = 397.5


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
