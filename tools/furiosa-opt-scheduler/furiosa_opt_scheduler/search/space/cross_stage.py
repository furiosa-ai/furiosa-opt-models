"""Cross-stage loop-boundary fusion, keys_r(0) hoist, and wave-0 pre-land synthesis."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from ...ir.program import Engine, Op, OpRole, Program, Space
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, infer_rows
from .loop_fusion import pick_base
from .loop_steps import pipe_cut, split_proj


def int_attr(op: Op, key: str, default: int) -> int:
    raw = op.attrs.get(key, default)
    return int(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else default


def append_unique(bucket: list[CutCandidate], cand: CutCandidate) -> None:
    if all(existing.name != cand.name for existing in bucket):
        bucket.append(cand)


def push_variant(
    bucket: list[CutCandidate],
    base: CutCandidate,
    sfx: str,
    *,
    steps: Sequence[Step] | None = None,
    tile_rows: int | None = None,
    sram_pages: int | None = None,
    buffering: int | None = None,
    loop_mode: str | None = None,
    loop_axis: str = "",
    code_bytes: int | None = None,
) -> None:
    cand = replace(
        base,
        name=f"{base.name}_{sfx}",
        steps=tuple(steps) if steps is not None else base.steps,
        tile_rows=base.tile_rows if tile_rows is None else tile_rows,
        sram_pages=base.sram_pages if sram_pages is None else sram_pages,
        buffering=base.buffering if buffering is None else buffering,
        policy_key=f"{base.policy_key}_{sfx}",
        loop_mode=base.loop_mode if loop_mode is None else loop_mode,
        loop_axis=loop_axis or base.loop_axis,
        code_bytes=base.code_bytes if code_bytes is None else code_bytes,
    )
    append_unique(bucket, cand)


def scale_engine_steps(
    steps: Sequence[Step], target: Engine, saved_us: float, *, floor_us: float = 0.05
) -> Sequence[Step]:
    tot = sum(s.us for s in steps if s.engine == target)
    if tot <= floor_us or saved_us <= 0.0:
        return tuple(steps)
    ratio = max(floor_us / tot, (tot - saved_us) / tot)
    return tuple(replace(s, us=s.us * ratio) if s.engine == target else s for s in steps)


def add_step_delta(
    steps: Sequence[Step], target: Engine, delta_us: float, *, name_prefix: str = ""
) -> Sequence[Step]:
    if delta_us <= 0.0:
        return tuple(steps)
    idx = next(
        (
            i
            for i, s in enumerate(steps)
            if s.engine == target and (not name_prefix or s.name.startswith(name_prefix))
        ),
        -1,
    )
    if idx < 0:
        return tuple(steps)
    return tuple(replace(s, us=s.us + delta_us) if i == idx else s for i, s in enumerate(steps))


def emit_cross_stage_variants(
    program: Program, raw_map: dict[str, list[CutCandidate]], m: Machine
) -> None:
    """Synthesize cross-stage boundary fusion, keys_r(0) hoist, and wave-0 pre-land pairs."""
    ext_outs = set(program.outputs)
    for run in program.op_runs():
        if len(run) < 2:
            continue
        cons: dict[int, list[Op]] = {}
        for o in run:
            for v in o.inputs:
                cons.setdefault(v, []).append(o)
        for u in run:
            if not u.outputs or u.outputs[0] in ext_outs:
                continue
            cs = cons.get(u.outputs[0], ())
            if len(cs) != 1 or not cs[0].inputs or cs[0].inputs[0] != u.outputs[0]:
                continue
            v = cs[0]
            if bool(u.attrs.get("cross_stage_blocked", False)):
                continue
            ot_u = program.tensors.get(u.outputs[0])
            u_rows = u.shape.m if u.shape is not None else infer_rows(ot_u)
            if u_rows < 256 and not bool(u.attrs.get("allow_cross_stage", False)):
                continue
            bu = pick_base(raw_map[u.name], "", dm_out=True, dm_in=False)
            bv = pick_base(raw_map[v.name], "", dm_out=False, dm_in=True)
            if bu is None or bv is None or not bu.out_cuts or not bv.in_cuts:
                continue
            if u.role in (OpRole.PROJ, OpRole.ADD) and v.role in (
                OpRole.VE,
                OpRole.NORM,
                OpRole.ADD,
            ):
                pc = pipe_cut(bu.out_cuts[0], 1, 1, space=Space.DM, axis="CrossStage")
                save = min(0.20 * bv.engine_us(Engine.MAIN), m.dm_prefix_ctrl_us + m.sync_us)
                append_unique(
                    raw_map[u.name],
                    replace(
                        bu,
                        name=f"{bu.name}_csf",
                        out_cuts=(pc, *bu.out_cuts[1:]),
                        policy_key=f"{bu.policy_key}_csf",
                        loop_mode="cross_stage_fuse",
                        loop_axis="cross_stage",
                    ),
                )
                append_unique(
                    raw_map[v.name],
                    replace(
                        bv,
                        name=f"{bv.name}_csf",
                        in_cuts=(pc, *bv.in_cuts[1:]),
                        steps=tuple(scale_engine_steps(bv.steps, Engine.MAIN, save)),
                        policy_key=f"{bv.policy_key}_csf",
                        loop_mode="cross_stage_fuse",
                        loop_axis="cross_stage",
                    ),
                )
            elif u.role in (OpRole.PROJ, OpRole.VE, OpRole.NORM) and v.role == OpRole.ATTEND:
                if bv.engine_us(Engine.DMA) <= 0.0:
                    continue
                pc = pipe_cut(bu.out_cuts[0], 1, 1, space=Space.DM, axis="CrossHoist")
                hoist_st = tuple(
                    replace(s, input_ports=()) if (i == 0 and s.engine == Engine.DMA) else s
                    for i, s in enumerate(bv.steps)
                )
                append_unique(
                    raw_map[u.name],
                    replace(
                        bu,
                        name=f"{bu.name}_csh",
                        out_cuts=(pc, *bu.out_cuts[1:]),
                        policy_key=f"{bu.policy_key}_csh",
                        loop_mode="cross_stage_hoist",
                        loop_axis="cross_stage",
                    ),
                )
                append_unique(
                    raw_map[v.name],
                    replace(
                        bv,
                        name=f"{bv.name}_csh",
                        in_cuts=(pc, *bv.in_cuts[1:]),
                        steps=hoist_st,
                        policy_key=f"{bv.policy_key}_csh",
                        loop_mode="cross_stage_hoist",
                        loop_axis="cross_stage",
                    ),
                )
            elif u.role == OpRole.ATTEND and v.role == OpRole.PROJ:
                att_pool = [
                    c
                    for c in raw_map[u.name]
                    if len(c.steps) >= 3
                    and c.out_cuts
                    and c.out_cuts[0].space == Space.DM
                    and all(ax.level != "time" for ax in c.out_cuts[0].cuts)
                ]
                bu_w = (
                    min(att_pool, key=lambda c: (c.cp_us(), c.sram_pages, c.name))
                    if att_pool
                    else bu
                )
                if len(bu_w.steps) < 3:
                    continue
                ot = program.tensors.get(u.outputs[0])
                w = max(2, math.ceil(infer_rows(ot) / max(1, bu_w.tile_rows)))
                if bu_w.sram_pages + 1 > m.sram_pages or bv.sram_pages + 1 > m.sram_pages:
                    continue
                pc = pipe_cut(bu_w.out_cuts[0], 2, w, space=Space.DM, axis="WavePreland")
                early_i = next(
                    (i for i, s in enumerate(bu_w.steps) if s.engine == Engine.MAIN),
                    len(bu_w.steps) - 1,
                )
                v_sc = split_proj(
                    bv, w, False, min(0.05 * bv.engine_us(Engine.MAIN), m.tu_start_us)
                )
                append_unique(
                    raw_map[u.name],
                    replace(
                        bu_w,
                        name=f"{bu_w.name}_w0p",
                        out_cuts=(pc, *bu_w.out_cuts[1:]),
                        output_steps=(early_i,) * len(bu_w.out_cuts),
                        sram_pages=bu_w.sram_pages + 1,
                        buffering=max(2, bu_w.buffering),
                        policy_key=f"{bu_w.policy_key}_w0p",
                        loop_mode="wave0_preland",
                        loop_axis="cross_stage",
                    ),
                )
                append_unique(
                    raw_map[v.name],
                    replace(
                        bv,
                        name=f"{bv.name}_w0p",
                        in_cuts=(pc, *bv.in_cuts[1:]),
                        steps=v_sc.steps,
                        output_steps=(v_sc.out_idx,) * len(bv.out_cuts),
                        sram_pages=bv.sram_pages + 1,
                        buffering=max(2, bv.buffering),
                        policy_key=f"{bv.policy_key}_w0p",
                        loop_mode="wave0_preland",
                        loop_axis="cross_stage",
                    ),
                )
