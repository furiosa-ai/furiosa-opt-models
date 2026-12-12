"""Five hardware-justified MoE GroupedExpertFfn regimes priced from machine/moe_laws.py."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ...ir.program import (
    AxisCut,
    ContractionShape,
    Engine,
    Op,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from ...machine import laws, moe_laws as ml
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, infer_rows, make_tpl


class MoeRegime(StrEnum):
    SLICE_R1 = "moe_r1_slice_parallel"
    DIRECT_R8 = "moe_r8_direct_few"
    WAVE_R64 = "moe_r64_wave_b16"
    WAVE_R256 = "moe_r256_wave_b32"
    HYBRID_R512 = "moe_r512_hybrid_arena"


@dataclass(frozen=True, slots=True)
class RegimeProfile:
    regime: MoeRegime
    active_slices: int
    tile_rows: int
    sram_pages: int
    code_bytes: int
    dma_us: float
    mac_us: float
    weight_bytes: int
    setup_us: float
    cuts: Sequence[AxisCut]


def int_opt(op: Op, key: str, default: int) -> int:
    raw = op.attrs.get(key)
    return int(raw) if isinstance(raw, (int, float)) else default


def live_rows_of(op: Op, ref: TensorSpec | None) -> int:
    raw = op.attrs.get("live_rows")
    if isinstance(raw, (int, float)) and int(raw) > 0:
        return int(raw)
    return op.shape.m if op.shape is not None else infer_rows(ref)


def expected_active(experts: int, top_k: int, rows: int) -> int:
    k = min(max(1, top_k), max(1, experts))
    prob = 1.0 - (1.0 - k / max(1, experts)) ** max(1, rows)
    return min(experts, max(1, round(experts * prob)))


def pow2_div(val: int, cap: int) -> int:
    f = 1
    while f * 2 <= cap and val >= f * 2 and val % (f * 2) == 0:
        f *= 2
    return f


def build_moe_cand(
    name: str,
    op: Op,
    ic: Sequence[ShapeTemplate],
    oc: Sequence[ShapeTemplate],
    steps: Sequence[Step],
    *,
    sram: int,
    trf: float,
    tile_rows: int,
    buf: int,
    pkey: str,
    code_bytes: int,
    lmode: str = "sequential",
) -> CutCandidate:
    ost = (max(0, len(steps) - 1),) * len(oc)
    return CutCandidate(
        name, op.name, tuple(ic), tuple(oc), tuple(steps), ost, sram, trf, 4.0,
        tile_rows, buf, pkey, "", "generated", lmode, code_bytes,
    )


def regime_cuts(hidden: int, time_f: int, pe_cap: int, sl_cap: int) -> Sequence[AxisCut]:
    """Build exact divisible (time, cluster, pe, slice) AxisCuts on Hidden."""
    out: list[AxisCut] = []
    rem = hidden
    tf = pow2_div(rem, time_f) if time_f > 1 else 1
    if tf > 1:
        out.append(AxisCut("Hidden", tf, "time"))
        rem //= tf
    cf = pow2_div(rem, 2)
    if cf > 1:
        out.append(AxisCut("Hidden", cf, "cluster"))
        rem //= cf
    pf = pow2_div(rem, pe_cap)
    if pf > 1:
        out.append(AxisCut("Hidden", pf, "pe"))
        rem //= pf
    sf = pow2_div(rem, sl_cap)
    if sf > 1:
        out.append(AxisCut("Hidden", sf, "slice"))
    return tuple(out)


def regime_profiles(
    m: Machine, sh: ContractionShape, live: int, top_k: int, total_wb: int, act_ov: int
) -> Sequence[RegimeProfile]:
    """Price all 5 hardware-justified MoE execution regimes from machine/moe_laws.py."""
    experts, hidden, inter = sh.groups, sh.k, sh.n
    web = 0.5 if sh.fp4 else (1.0 if sh.fp8 else 2.0)
    fp8, mult = sh.fp8 or sh.fp4, 3
    tk_b, in_d = min(ml.COMPACT_EXPERT_MAX_OUTER, hidden), min(ml.COMPACT_EXPERT_MAX_INNER, inter)
    act_e = min(experts, max(1, act_ov)) if act_ov > 0 else expected_active(experts, top_k, live)

    e1 = min(experts, max(1, top_k))
    w1 = max(1, round(total_wb * e1 / max(1, experts)))
    dma1 = live * ml.grouped_weight_us(m, w1, groups=e1, kc=hidden, nc=inter, web=web)
    mac1 = live * (
        laws.mac(m, e1 * hidden * inter * mult, fp8=fp8, fp32=sh.fp32, tu_cmds=max(1, e1 // 2))
        + ml.SmallMoe.launch_us(m, e1 * 2) + m.sync_us * 3.0
    )

    t8 = max(1, math.ceil(live / 8))
    e8 = act_e if live <= 8 else expected_active(experts, top_k, 8)
    w8 = max(1, round(total_wb * e8 / max(1, experts)))
    dma8 = t8 * ml.grouped_weight_us(m, w8, groups=e8, kc=hidden, nc=inter, web=web)
    slot_pad = 8 // min(8, live)
    mac8 = t8 * (
        laws.mac(
            m, e8 * 8 * hidden * inter * mult * 2 * slot_pad,
            fp8=fp8, fp32=sh.fp32, tu_cmds=max(2, math.ceil(e8 / 2)),
        ) + ml.SmallMoe.launch_us(m, e8 + 16) + m.sync_us * 8.0
    )

    t64 = max(1, math.ceil(live / 64))
    e64 = act_e if live <= 64 else expected_active(experts, top_k, 64)
    w64 = max(1, round(total_wb * e64 / max(1, experts)))
    dma64 = t64 * ml.grouped_weight_us(m, w64, groups=e64, kc=hidden, nc=inter, web=web)
    dyn64 = ml.moe_dynamic_routing_us(
        m, 64, experts, hidden, per_slice_scatter_bytes=256,
        tile_k_bytes=tk_b, expert_inner_dim=in_d,
    )
    setup64 = t64 * (dyn64.compaction_us + m.sync_us * 24.0 + m.tu_start_us * 20.0)
    if t64 > 1:
        setup64 += (t64 - 1) * (m.sync_us * 16.0 + m.tu_start_us * 24.0)
    mac64 = t64 * (
        laws.mac(
            m, max(1, e64 * max(16, min(64, live)) * hidden * inter * mult // 8),
            fp8=fp8, fp32=sh.fp32, tu_cmds=max(4, math.ceil(e64 / 4)),
        ) + ml.SmallMoe.launch_us(m, max(16, e64 // 2)) + m.sync_us * 12.0
    )

    t256 = max(1, math.ceil(live / 256))
    e256 = act_e if live <= 256 else expected_active(experts, top_k, 256)
    w256 = max(1, round(total_wb * e256 / max(1, experts)))
    dma256 = t256 * ml.grouped_weight_us(m, w256, groups=e256, kc=hidden, nc=inter, web=web)
    dyn256 = ml.moe_dynamic_routing_us(
        m, 256, experts, hidden, per_slice_scatter_bytes=256,
        tile_k_bytes=tk_b, expert_inner_dim=in_d,
    )
    setup256 = t256 * (dyn256.compaction_us + m.sync_us * 32.0)
    mac256 = t256 * (
        laws.mac(
            m, max(1, round(live / t256)) * top_k * hidden * inter * mult
            + max(1, e256 * 32 * hidden * inter * mult // 16),
            fp8=fp8, fp32=sh.fp32, tu_cmds=max(8, math.ceil(e256 / 16)),
        ) + m.sync_us * 16.0
    )

    t512 = max(1, math.ceil(live / 512))
    w512 = max(1, round(total_wb * act_e / max(1, experts)))
    dma512 = t512 * ml.grouped_weight_us(m, w512, groups=act_e, kc=hidden, nc=inter, web=web)
    arena_u = t512 * (
        dyn256.compaction_us + (experts * m.tu_start_us * 0.25 + 12.8 * m.sync_us) * 1.6
        + m.sync_us * 40.0
    )
    mac512 = t512 * (
        laws.mac(
            m, max(1, round(live / t512)) * top_k * hidden * inter * mult,
            fp8=fp8, fp32=sh.fp32, tu_cmds=max(8, math.ceil(act_e / 16)),
        ) + m.sync_us * 20.0
    )

    return (
        RegimeProfile(
            MoeRegime.SLICE_R1, 512, 1, 4, 98_304, dma1, mac1, w1 * live, 0.0,
            regime_cuts(hidden, 1, 4, 64),
        ),
        RegimeProfile(
            MoeRegime.DIRECT_R8, 256, 8, 4, 114_688, dma8, mac8, w8 * t8, 0.0,
            regime_cuts(hidden, 1, 2, 16),
        ),
        RegimeProfile(
            MoeRegime.WAVE_R64, 512, 16, 6, 131_072, dma64, mac64, w64 * t64, setup64,
            regime_cuts(hidden, 1, 4, 16),
        ),
        RegimeProfile(
            MoeRegime.WAVE_R256, 512, 32, 8, 147_456, dma256, mac256, w256 * t256, setup256,
            regime_cuts(hidden, 2, 4, 8),
        ),
        RegimeProfile(
            MoeRegime.HYBRID_R512, 512, 256, 10, 163_840, dma512, mac512, w512 * t512, arena_u,
            regime_cuts(hidden, 4, 2, 8),
        ),
    )


def expert_ffn_cands(op: Op, prog: Program, m: Machine, eff_c: int) -> Sequence[CutCandidate]:
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    act_ts, out_ts = (ins[0] if ins else None), (outs[0] if outs else (ins[0] if ins else None))
    live = live_rows_of(op, act_ts)
    sh = op.shape or ContractionShape(
        live, int_opt(op, "hidden", 2048), int_opt(op, "inter", 512),
        groups=max(2, int_opt(op, "experts", 256)), fp8=True,
    )
    web = 0.5 if sh.fp4 else (1.0 if sh.fp8 else 2.0)
    w_ts = next((t for t in ins if t is not None and t.weight_bytes > 0), None)
    tot_wb = (
        w_ts.weight_bytes
        if w_ts is not None
        else max(1, math.ceil(sh.groups * sh.k * sh.n * web * 3 / max(1, eff_c)))
    )
    top_k, act_ov = max(1, int_opt(op, "top_k", 8)), int_opt(op, "active_experts", 0)
    a_dims = tuple(act_ts.axes.items()) if (act_ts and act_ts.axes) else ()
    if not a_dims:
        a_dims = (("Rows", sh.m), ("Hidden", sh.k))
    o_dims = tuple(out_ts.axes.items()) if (out_ts and out_ts.axes) else a_dims
    a_nb = act_ts.nbytes if (act_ts and act_ts.nbytes > 0) else sh.m * sh.k * 2
    o_nb = out_ts.nbytes if (out_ts and out_ts.nbytes > 0) else a_nb
    cands: list[CutCandidate] = []
    for p in regime_profiles(m, sh, live, top_k, tot_wb, act_ov):
        ct, asl = tuple(p.cuts), p.active_slices
        act_tpl = ShapeTemplate(Space.DM, "bf16", a_dims, ct, asl, 256, False, a_nb)
        out_tpl = ShapeTemplate(Space.DM, "bf16", o_dims, ct, asl, 256, False, o_nb)
        ic = [act_tpl]
        for t in ins[1:]:
            ic.append(make_tpl(t, Space.HBM if (t and t.weight_bytes > 0) else Space.DM))
        oc = [out_tpl, *(make_tpl(t, Space.DM) for t in outs[1:])]
        ip = tuple(range(len(ic)))
        wp = tuple(i for i, t in enumerate(ins) if t is not None and t.weight_bytes > 0) or ip
        wb0, tag = max(1, math.ceil(p.weight_bytes * 0.15)), p.regime.value
        steps: list[Step] = []
        bd: list[int] = []
        if p.setup_us > 0.0:
            steps.append(Step(f"{tag}_setup", Engine.SUB, p.setup_us, (), ip))
            bd.append(0)
        d0 = len(steps)
        steps.append(Step(f"{tag}_wdma_pro", Engine.DMA, 0.15 * p.dma_us, tuple(bd), wp, 0, wb0))
        w_rem = max(0, p.weight_bytes - wb0)
        steps.append(Step(f"{tag}_wdma_body", Engine.DMA, 0.85 * p.dma_us, (d0,), wp, 0, w_rem))
        steps.append(Step(f"{tag}_mac_body", Engine.MAIN, 0.85 * p.mac_us, (d0,), ip))
        steps.append(Step(f"{tag}_mac_tail", Engine.MAIN, 0.15 * p.mac_us, (d0 + 1, d0 + 2), ip))
        cands.append(
            build_moe_cand(
                f"{tag}_r{live}", op, ic, oc, steps,
                sram=p.sram_pages, trf=float(m.trf_half_kib),
                tile_rows=p.tile_rows, buf=2, pkey=tag,
                code_bytes=p.code_bytes, lmode=tag,
            )
        )
    return tuple(cands)
