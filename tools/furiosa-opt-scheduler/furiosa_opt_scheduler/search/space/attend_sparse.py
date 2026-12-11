"""Active sparse-block gather, small-operand TRF, packed GQA head-slots, and prefix sweep."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...ir.program import Op, ShapeTemplate, TensorSpec
from ...machine import laws, sparse_block_laws as sbl, switch_laws as swl, window_sweep_laws as wsl
from ...machine.spec import Machine
from .cuts import CutCandidate


def attr_int(op: Op, key: str, default: int) -> int:
    raw = op.attrs.get(key, default)
    return max(1, int(raw) if isinstance(raw, (int, float)) else default)


def emit_sparse_attend(
    op: Op,
    ic: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    *,
    rows: int,
    ctx: int,
    kv_dim: int,
    kv_b: int,
    qk: int,
    pv: int,
    fp8_o: bool,
    res: list[CutCandidate],
) -> None:
    """Emit block-paged gather, TRF small-operand, packed GQA head-slot, and prefix sweep modes."""
    from .attend_paged import PipeMode, emit_pipe_cands

    if "block_bytes" in op.attrs and "blocks" in op.attrs:
        bb, bl = attr_int(op, "block_bytes", 4096), attr_int(op, "blocks", 128)
        pool = sbl.block_paged_gather_bw_us(m, bb, bl, blocks_per_slice=2)
        sat = sbl.block_paged_gather_bw_us(m, bb, bl, blocks_per_slice=1, active_slices=512)
        base_m = laws.mac(m, qk, fp8=fp8_o, tu_cmds=1) + laws.mac(m, pv, tu_cmds=1)
        for nm, gu in (("block_pool_multi", pool.gather_us), ("block_fifo_sat", sat.gather_us)):
            pm = PipeMode(nm, "blk", gu, gu / 2.0, pool.total_bytes, base_m, 2, 4, 16.0, rows)
            emit_pipe_cands(op, ic, outs, m, pm, res)

    if bool(op.attrs.get("small_operand_trf", False)):
        st_n = attr_int(op, "trf_steps", 4)
        sm = sbl.trf_small_operand_attend_us(m, st_n, small_operand_in_trf=True)
        lg = sbl.trf_small_operand_attend_us(m, st_n, small_operand_in_trf=False)
        for nm, mu in (
            ("trf_small_op", sm.attend_compute_us),
            ("trf_kv_rolled", lg.attend_compute_us),
        ):
            pm = PipeMode(nm, "trf", 0.0, 0.0, 0, mu, 1, 4, 16.0, min(rows, 64))
            emit_pipe_cands(op, ic, outs, m, pm, res)

    if bool(op.attrs.get("pack_gqa_slots", False)):
        kvh = attr_int(op, "kv_heads", 2)
        grp = attr_int(op, "gqa_groups", 6)
        pf = max(2, attr_int(op, "pack_factor", 4))
        hd = max(64, kv_dim // kvh) if kv_dim > 0 else 256
        ps = max(2, math.ceil(ctx / 512))
        pk = swl.gqa_packed_head_slots_us(m, kvh, grp, hd, ps, pack_factor=pf, double_buffer=True)
        un = swl.gqa_packed_head_slots_us(m, kvh, grp, hd, ps, pack_factor=1, double_buffer=False)
        for nm, gc_u in (("gqa_packed_slots", pk), ("gqa_unpacked_slots", un)):
            pm = PipeMode(
                nm,
                "gqa",
                gc_u.gather_per_pass_us,
                gc_u.gather_per_pass_us / 2.0,
                kv_b,
                gc_u.tu_total_us,
                2,
                5,
                16.0,
                min(rows, 64),
            )
            emit_pipe_cands(op, ic, outs, m, pm, res)

    if "prefix_windows" in op.attrs:
        pw_n = attr_int(op, "prefix_windows", 4)
        fu = wsl.windowed_prefix_and_narrow_sweep_us(
            m, "shared_prefix_fused", pw_n, chunk_rows=rows
        )
        pr = wsl.windowed_prefix_and_narrow_sweep_us(
            m, "shared_prefix_per_row", pw_n, chunk_rows=rows
        )
        for nm, wc in (("prefix_fused", fu), ("prefix_per_row", pr)):
            pm = PipeMode(
                nm,
                "pfx",
                wc.per_window_dma_us * pw_n,
                wc.per_window_dma_us,
                kv_b,
                wc.per_window_main_us * pw_n,
                max(2, pw_n),
                4,
                16.0,
                min(rows, 64),
            )
            emit_pipe_cands(op, ic, outs, m, pm, res)
