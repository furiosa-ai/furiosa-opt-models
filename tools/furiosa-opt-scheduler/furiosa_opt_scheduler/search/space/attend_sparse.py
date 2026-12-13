"""Active sparse-block gather, small-operand TRF, packed GQA head-slots, and prefix sweep."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...ir.program import Engine, Op, ShapeTemplate, Space, TensorSpec
from ...machine import (
    kernel_laws as kl,
    laws,
    sparse_block_laws as sbl,
    switch_laws as swl,
    window_sweep_laws as wsl,
)
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate, make_tpl
from .stage_modes import conj_rot_modes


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

    emit_qw_decode(
        op, ic, outs, m, rows=rows, ctx=ctx, kv_b=kv_b, qk=qk, pv=pv, fp8_o=fp8_o, res=res
    )
    conj_rot_modes(op, ic, outs, m, rows=rows, res=res)
    emit_pe_intra(
        op,
        ic,
        outs,
        m,
        rows=rows,
        ctx=ctx,
        kv_dim=kv_dim,
        kv_b=kv_b,
        qk=qk,
        pv=pv,
        fp8_o=fp8_o,
        res=res,
    )


def emit_qw_decode(
    op: Op,
    ic: Sequence[ShapeTemplate],
    outs: Sequence[TensorSpec | None],
    m: Machine,
    *,
    rows: int,
    ctx: int,
    kv_b: int,
    qk: int,
    pv: int,
    fp8_o: bool,
    res: list[CutCandidate],
) -> None:
    if bool(op.attrs.get("causal", False)) or rows > 128:
        return
    if not (
        bool(op.attrs.get("qw_trf_decode", False))
        or bool(op.attrs.get("val_t_bank_conflict", False))
        or attr_int(op, "val_t_stride_bytes", 0) >= 256
    ):
        return
    from .attend_paged import PipeMode, emit_pipe_cands

    pipe_w = max(2, math.ceil(ctx / 512))
    kv_du = laws.paged_kv_gather(m, kv_b, 0, random_512b=False, block_paged=True) if kv_b else 0.0
    sc_psl = max(1, math.ceil((rows * ctx) / m.slices_per_chip))
    ve_u = laws.ve(m, sc_psl * 4, tu_cmds=pipe_w) + laws.ve(m, sc_psl * 2, sfu=True, tu_cmds=pipe_w)
    mac_u = laws.mac(m, qk, fp8=fp8_o, tu_cmds=pipe_w) + laws.mac(m, pv, fp8=fp8_o, tu_cmds=pipe_w)
    main_u = mac_u + ve_u
    pm = PipeMode(
        "qw_trf_decode",
        "qwtrf",
        kv_du,
        kv_du / pipe_w,
        kv_b,
        main_u,
        pipe_w,
        4,
        16.0,
        min(rows, 64),
    )
    emit_pipe_cands(op, ic, outs, m, pm, res)

    # Strided 256-B val_t triggers 16-bank Wait(Tdma) serialization and 2.5x TRF-fill stall.
    bc_dma = kv_du / max(0.1, m.bank_conflict_512b_factor)
    bc_main = main_u * 2.5
    ip, ic_t = tuple(range(len(op.inputs))), tuple(ic)
    ot, ob = (outs[0] if outs else None), (outs[0].nbytes if (outs and outs[0]) else 0)
    for sp in (Space.DM, Space.HBM):
        oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
        su = laws.store(m, ob, 256, active_slices=512) if (sp == Space.HBM and ob > 0) else 0.0
        st: list[Step] = [
            Step("val_t_gather", Engine.DMA, bc_dma, (), ip, 0, kv_b),
            Step("val_t_main", Engine.MAIN, bc_main, (0,), ip),
        ]
        if su > 0.0 and ot is not None:
            st.append(Step("attend_store", Engine.DMA, su, (1,), (), 0, ot.nbytes))
        res.append(
            make_candidate(
                f"attend_val_t_bank_conflict_{sp.lower()}",
                op,
                ic_t,
                oc,
                tuple(st),
                5,
                64.0,
                8.0,
                min(rows, 64),
                1,
                "",
                "",
                "val_t_bank_conflict",
            )
        )


def emit_pe_intra(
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
    if not bool(op.attrs.get("causal", False)) or rows < 64:
        return
    if not (bool(op.attrs.get("pe_intra", False)) or bool(op.attrs.get("intra_pe_flash", False))):
        return
    from .attend_paged import PipeMode, emit_pipe_cands

    tri_f = max(0.5, (ctx - 0.5 * min(rows, ctx)) / max(1, ctx))
    chunks = max(2, math.ceil(rows / 64))
    kv_eff = round(kv_b * tri_f) if kv_b > 0 else 0
    kv_du = (
        laws.paged_kv_gather(m, kv_eff, 0, random_512b=False, block_paged=True) if kv_eff else 0.0
    )
    sc_psl = max(1, math.ceil((rows * max(1, round(ctx * tri_f))) / m.slices_per_chip))
    ve_loc = laws.ve(m, sc_psl * 4, tu_cmds=chunks) + laws.ve(
        m, sc_psl * 2, sfu=True, tu_cmds=chunks
    )
    mac_u = laws.mac(m, round(qk * tri_f), fp8=fp8_o, tu_cmds=chunks) + laws.mac(
        m, round(pv * tri_f), fp8=fp8_o, tu_cmds=chunks
    )
    pm_in = PipeMode(
        "pe_intra", "pein", kv_du, kv_du / chunks, kv_eff, mac_u + ve_loc, chunks, 4, 16.0, 64
    )
    emit_pipe_cands(op, ic, outs, m, pm_in, res)

    xpe_u = kl.dmn_broadcast_us(m, max(m.flit_bytes, max(64, kv_dim) * 2), m.slices_per_chip // 2)
    pm_sh = PipeMode(
        "pe_sharded",
        "pesh",
        kv_du,
        kv_du / chunks,
        kv_eff,
        mac_u + ve_loc + chunks * xpe_u,
        chunks,
        5,
        32.0,
        64,
    )
    emit_pipe_cands(op, ic, outs, m, pm_sh, res)
