"""Loop-as-mapping candidate synthesis: axis binding, wave mode, prefix fusion, span loops."""

from __future__ import annotations

import math
from dataclasses import replace

from ...ir.program import Engine, Op, OpRole, Program, Space
from ...machine import laws
from ...machine.spec import Machine
from .cross_stage import (
    add_step_delta,
    emit_cross_stage_variants,
    int_attr,
    push_variant,
    scale_engine_steps,
)
from .cuts import CutCandidate, infer_rows
from .loop_fusion import pick_base


def emit_wave_and_axis_variants(
    op: Op, program: Program, bucket: list[CutCandidate], m: Machine
) -> None:
    base = pick_base(bucket, "", dm_out=False, dm_in=False)
    if base is None:
        return
    outs = [program.tensors.get(v) for v in op.outputs]
    ins = [program.tensors.get(v) for v in op.inputs]
    ot = outs[0] if outs else (ins[0] if ins else None)
    rows = op.shape.m if op.shape is not None else infer_rows(ot)
    nb = ot.nbytes if ot is not None else 0
    row_b = max(1, math.ceil(nb / max(1, rows))) if nb > 0 else 0
    wave_roles = (OpRole.PROJ, OpRole.VE, OpRole.NORM, OpRole.ADD)
    already_fused = "_fused" in base.name or "_in_dm_fold" in base.name
    if (
        not already_fused
        and op.role in wave_roles
        and 0 < rows <= m.slices_per_chip
        and row_b > 0
        and base.sram_pages + 1 <= m.sram_pages
    ):
        sw = laws.single_wave_residency_choice(
            m, rows, row_b, multi_tile_rows=max(16, min(64, base.tile_rows))
        )
        if sw.mode == "single_wave_resident" and (
            base.tile_rows < rows or bool(op.attrs.get("allow_single_wave", False))
        ):
            save = min(0.15 * base.engine_us(Engine.MAIN), m.sync_us + m.dm_prefix_ctrl_us)
            push_variant(
                bucket,
                base,
                "1w",
                steps=scale_engine_steps(base.steps, Engine.MAIN, save),
                tile_rows=rows,
                sram_pages=base.sram_pages + 1,
                loop_mode="single_wave_1w",
                loop_axis="1w",
            )
    if op.role != OpRole.PROJ or op.shape is None:
        return
    sh = op.shape
    if sh.groups == 1 and (
        (sh.k >= 2048 and sh.m <= 128) or bool(op.attrs.get("allow_kn_outer", False))
    ):
        save = min(0.08 * base.engine_us(Engine.MAIN), 2.0 * m.tu_start_us)
        push_variant(
            bucket,
            base,
            "kn",
            steps=scale_engine_steps(base.steps, Engine.MAIN, save),
            loop_mode="kn_outer",
            loop_axis="KN",
        )
    if base.engine_us(Engine.SUB) > 0.0 and base.engine_us(Engine.MAIN) > 0.0:
        ov = laws.main_sub_trf_overlap_us(
            m,
            base.engine_us(Engine.MAIN),
            base.engine_us(Engine.SUB),
            disjoint_trf_halves=True,
            main_before_sub=True,
        )
        if ov.overlapped:
            disj_st = [
                replace(s, trf_half=0)
                if s.engine == Engine.MAIN
                else (replace(s, trf_half=1) if s.engine == Engine.SUB else s)
                for s in base.steps
            ]
            push_variant(bucket, base, "trfd", steps=disj_st, loop_axis="trf_disjoint")
        if bool(op.attrs.get("emit_trf_conflict", False)):
            same_st = [
                replace(s, trf_half=0) if s.engine in (Engine.MAIN, Engine.SUB) else s
                for s in base.steps
            ]
            push_variant(bucket, base, "trfs", steps=same_st, loop_axis="trf_same")
    if sh.groups <= 1:
        return
    g_us = base.engine_us(Engine.DMA) / max(1, sh.groups)
    r_us = laws.fp4_restore(m, sh.k * sh.n) if sh.fp4 else 0.0
    c_us = max(0.1, base.engine_us(Engine.MAIN) / max(1, sh.groups) - r_us)
    eg = laws.early_gather_short_contraction_us(m, g_us, r_us, c_us, groups=sh.groups)
    if eg.prefer_early_gather:
        push_variant(bucket, base, "eg", loop_mode="early_gather", loop_axis="E")
        if bool(op.attrs.get("emit_delayed_gather", False)):
            dl_st = add_step_delta(base.steps, Engine.DMA, eg.spill_us)
            push_variant(
                bucket, base, "dg", steps=dl_st, loop_mode="delayed_gather", loop_axis="E_delayed"
            )
    fused_wb = int_attr(op, "fused_weight_bytes", 0)
    if fused_wb > 0:
        base_live = int_attr(op, "base_live_dm_bytes", 136 * 1024 * 1024)
        sep_wb = int_attr(op, "separate_weight_bytes", max(1, fused_wb // 2))
        out_b = int_attr(op, "scatter_out_bytes", max(1, nb))
        sums_b = int_attr(op, "scatter_sums_bytes", out_b)
        sc_u = laws.store(m, out_b, 256, active_slices=m.slices_per_chip)
        dm_tr = laws.dm_weight_scatter_tradeoff(
            m, base_live, sep_wb, fused_wb, out_bytes=out_b, sums_bytes=sums_b, scatter_us=sc_u
        )
        if dm_tr.separate_allows_overlap:
            push_variant(
                bucket, base, "sepw", loop_mode="separate_weight_overlap", loop_axis="E_sep_wbuf"
            )
        if dm_tr.fused_fits_serialized:
            pen = dm_tr.serialized_scatter_penalty_us
            f_st = add_step_delta(base.steps, Engine.DMA, pen) if pen > 0.0 else base.steps
            lm = "fused_weight_serial" if pen > 0.0 else "fused_weight_overlap"
            push_variant(bucket, base, "fusw", steps=f_st, loop_mode=lm, loop_axis="E_fused_wbuf")


def emit_prefix_and_span_variants(
    op: Op, program: Program, bucket: list[CutCandidate], m: Machine
) -> None:
    base = pick_base(bucket, "", dm_out=False, dm_in=False)
    if base is None:
        return
    ot = program.tensors.get(op.outputs[0]) if op.outputs else None
    rows = op.shape.m if op.shape is not None else infer_rows(ot)
    mt = int_attr(op, "micro_tiles", 0)
    already_fused = "_fused" in base.name or "_in_dm_fold" in base.name
    if (
        mt == 0
        and not already_fused
        and op.role in (OpRole.VE, OpRole.NORM, OpRole.ADD)
        and rows >= 256
    ):
        if base.engine_us(Engine.MAIN) > m.micro_tile_loop_overhead_us * 2.0:
            mt = min(8, max(2, math.ceil(rows / 64)))
    if mt >= 2:
        in_dm = all(t.space == Space.DM for t in base.in_cuts) if base.in_cuts else True
        pf = laws.outer_axis_prefix_fusion_us(m, mt, outer_axis_in_dm=in_dm)
        if pf.fusable and pf.saved_us > 0.0:
            save = min(pf.saved_us, 0.35 * base.engine_us(Engine.MAIN))
            push_variant(
                bucket,
                base,
                "pref",
                steps=scale_engine_steps(base.steps, Engine.MAIN, save),
                loop_mode="outer_axis_prefix",
                loop_axis="outer_prefix",
                code_bytes=max(0, base.code_bytes - pf.code_bytes_saved),
            )
    rounds = int_attr(op, "span_rounds", 0)
    if rounds == 0 and op.role == OpRole.ATTEND:
        rounds = max(1, math.ceil(rows / max(1, base.tile_rows)))
    if rounds >= 2:
        r_us = max(0.5, base.cp_us() / rounds)
        sp = laws.span_loop_fallback_choice(m, rounds, r_us, r_us)
        u_code = int_attr(op, "span_unroll_code_bytes", sp.code_bytes_saved)
        r_code = int_attr(op, "span_rolled_code_bytes", 0)
        eo_save = min(0.06 * base.engine_us(Engine.MAIN), m.loop_barrier_drain_us)
        push_variant(
            bucket,
            base,
            "eo",
            steps=scale_engine_steps(base.steps, Engine.MAIN, eo_save),
            loop_mode="unified_even_odd",
            loop_axis="even_odd",
            code_bytes=u_code,
        )
        push_variant(
            bucket,
            base,
            "ser",
            steps=add_step_delta(base.steps, Engine.MAIN, max(0.1, sp.saved_us * 0.25)),
            loop_mode="serial_fallback",
            loop_axis="serial",
            code_bytes=r_code,
        )
    trips, ucode = int_attr(op, "unroll_trips", 0), int_attr(op, "unroll_code_bytes", 0)
    if trips >= 2 and ucode > 0:
        rcode = int_attr(op, "rolled_code_bytes", 0)
        gain = min(0.60 * base.engine_us(Engine.MAIN), (trips - 1) * m.loop_barrier_drain_us)
        push_variant(
            bucket,
            base,
            "unr",
            steps=scale_engine_steps(base.steps, Engine.MAIN, gain),
            loop_mode="unrolled_hot",
            loop_axis="unrolled",
            code_bytes=ucode,
        )
        push_variant(
            bucket, base, "rol", loop_mode="rolled_cold", loop_axis="rolled", code_bytes=rcode
        )
    if op.role == OpRole.ATTEND and rounds >= 3 and base.sram_pages + 2 <= m.sram_pages:
        g_r, c_r = base.engine_us(Engine.DMA) / rounds, base.engine_us(Engine.MAIN) / rounds
        eb = laws.early_gather_round_us(
            m, g_r, 0.0, c_r, issue_mode="early_before_restore", rounds=rounds
        )
        pp = laws.early_gather_round_us(
            m, g_r, 0.0, c_r, issue_mode="two_ahead_pingpong", rounds=rounds
        )
        if pp.total_us < eb.total_us and base.engine_us(Engine.DMA) > 0.0:
            saved = min(0.15 * base.engine_us(Engine.DMA), eb.total_us - pp.total_us)
            push_variant(
                bucket,
                base,
                "pp2",
                steps=scale_engine_steps(base.steps, Engine.DMA, saved),
                sram_pages=min(m.sram_pages, base.sram_pages + 2),
                buffering=3,
                loop_mode="two_ahead_pingpong",
                loop_axis="pingpong2",
            )


def add_loop_mapping_candidates(
    program: Program, raw_map: dict[str, list[CutCandidate]], m: Machine
) -> None:
    """Populate unified Axis-1+6 loop-as-mapping and cross-stage candidates."""
    for op in program.all_ops():
        if op.name not in raw_map or not raw_map[op.name]:
            continue
        emit_wave_and_axis_variants(op, program, raw_map[op.name], m)
        emit_prefix_and_span_variants(op, program, raw_map[op.name], m)
    emit_cross_stage_variants(program, raw_map, m)
