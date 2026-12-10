"""Lower solved Program + CutCandidates into furiosa-opt-core ScheduleIr."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from ...ir.program import (
    AxisCut,
    Engine as IrEngine,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    SsaError,
)
from ..space.cuts import CutCandidate, infer_rows
from .schedule_ir import (
    BeginStmt,
    ConvertStmt,
    RunStmt,
    ScheduleContext,
    ScheduleIr,
    ScheduleMapping,
    ScheduleParam,
    ScheduleQuant,
    ScheduleStmt,
    ScheduleTransfer,
    sanitize_ident,
)

BRIDGE_TO_TRANSFER: dict[str, ScheduleTransfer] = {
    "noop": "Noop",
    "switch": "Switch",
    "switchmain": "Switch",
    "switchsub": "Switch",
    "directtu": "Switch",
    "packedp2": "Switch",
    "twostepswitch": "Switch",
    "tdma": "Tdma",
    "sramtdma": "Tdma",
    "dmagather": "Tdma",
    "dmastore": "Tdma",
    "pdma": "Pdma",
    "collective": "Pdma",
    "hbm": "Hbm",
    "hbmrepack": "Hbm",
}


def collect_level_cuts(templates: Sequence[ShapeTemplate], level: str) -> list[AxisCut]:
    by_axis: dict[str, AxisCut] = {}
    for tpl in templates:
        for cut in tpl.cuts:
            prev = by_axis.get(cut.axis)
            if cut.level == level and (prev is None or cut.factor > prev.factor):
                by_axis[cut.axis] = cut
    return list(by_axis.values())


def mapping_levels(tpl: ShapeTemplate, tile_rows: int) -> list[str]:
    active = max(1, min(512, tpl.active_slices))
    chip = max(1, math.prod((c.factor for c in collect_level_cuts((tpl,), "chip")), start=1))
    cl_p = math.prod((c.factor for c in collect_level_cuts((tpl,), "cluster")), start=1)
    pe = max(1, min(4, math.prod((c.factor for c in collect_level_cuts((tpl,), "pe")), start=1)))
    sl = max(1, math.prod((c.factor for c in collect_level_cuts((tpl,), "slice")), start=1))
    cluster = 2 if (cl_p >= 2 or active > 256) else 1
    slices = min(512 // cluster, max(1, pe * sl))
    return [
        str(max(1, tile_rows)),
        str(chip),
        str(cluster),
        str(slices),
        str(max(1, tpl.run_bytes)),
    ]


def op_context_and_quant(op: Op, cand: CutCandidate) -> tuple[ScheduleContext, ScheduleQuant]:
    engs = {s.engine for s in cand.steps}
    if IrEngine.MAIN in engs:
        ctx: ScheduleContext = "Main"
    elif IrEngine.SUB in engs:
        ctx = "Sub"
    elif IrEngine.COLLECTIVE in engs or op.role == OpRole.PCIE:
        ctx = "Pdma"
    else:
        ctx = "Tdma" if IrEngine.DMA in engs else "Main"
    ref = cand.in_cuts[1] if len(cand.in_cuts) >= 2 else (cand.in_cuts[0] if cand.in_cuts else None)
    dt, sh = ref.dtype.lower().strip() if ref else "bf16", op.shape
    if (sh and sh.fp4) or dt in ("fp4", "f4", "e2m1"):
        quant: ScheduleQuant = "Nvfp4"
    elif (sh and sh.fp8) or dt in ("fp8", "f8", "e4m3", "e5m2"):
        quant = "Fp8"
    else:
        quant = "Bf16"
    return ctx, quant


def edge_transfer(
    op_name: str,
    n_inputs: int,
    edge_bridges: Mapping[str, str],
    in_tpls: Sequence[ShapeTemplate],
    out_tpl: ShapeTemplate,
) -> ScheduleTransfer:
    for port in range(n_inputs):
        raw = edge_bridges.get(f"{op_name}:{port}")
        if raw is not None:
            key = raw.strip().lower().replace("_", "").replace("-", "")
            if key in BRIDGE_TO_TRANSFER and BRIDGE_TO_TRANSFER[key] != "Noop":
                return BRIDGE_TO_TRANSFER[key]
    out_ch = max(1, math.prod((c.factor for c in collect_level_cuts((out_tpl,), "chip")), start=1))
    for src in in_tpls:
        if src.canonical_key() == out_tpl.canonical_key():
            continue
        src_ch = max(1, math.prod((c.factor for c in collect_level_cuts((src,), "chip")), start=1))
        if src_ch != out_ch:
            return "Pdma"
        if Space.HBM in (src.space, out_tpl.space):
            return "Hbm" if src.space != out_tpl.space else "Tdma"
        return "Switch" if src.space == out_tpl.space == Space.DM else "Tdma"
    return "Noop"


def lower_program_to_schedule_ir(
    program: Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    *,
    op_order: Sequence[str] | None = None,
    edge_bridges: Mapping[str, str] | None = None,
) -> ScheduleIr:
    by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
    bridges = edge_bridges or {}
    rank = {nm: i for i, nm in enumerate(op_order or ())}
    ordered = sorted(program.active_ops(), key=lambda o: rank.get(o.name, len(rank)))
    mappings: list[ScheduleMapping] = []
    map_idx: dict[object, str] = {}
    env_name: dict[int, str] = {}
    env_tpl: dict[int, ShapeTemplate] = {}
    env_map: dict[int, str] = {}
    params: list[ScheduleParam] = []
    used_names: set[str] = set()

    def intern_map(tpl: ShapeTemplate, tile_rows: int) -> str:
        lvls = mapping_levels(tpl, tile_rows)
        key = tuple(lvls)
        if key not in map_idx:
            name = f"Map{len(mappings)}"
            map_idx[key] = name
            mappings.append(
                ScheduleMapping(
                    name=name,
                    sequence=lvls[0],
                    chip=lvls[1],
                    cluster=lvls[2],
                    slice=lvls[3],
                    in_slice=lvls[4],
                )
            )
        return map_idx[key]

    def fresh(raw: str, pfx: str) -> str:
        base = sanitize_ident(raw, pfx)
        nm, k = base, 1
        while nm in used_names:
            nm, k = f"{base}_{k}", k + 1
        used_names.add(nm)
        return nm

    for vid in program.inputs:
        ts = program.tensors.get(vid)
        p_name = fresh(ts.name if ts is not None else f"in_{vid}", "in")
        tpl = (
            ShapeTemplate(
                ts.space, ts.dtype, tuple(ts.axes.items()), (), 512, 256, False, ts.nbytes or None
            )
            if ts is not None
            else ShapeTemplate(Space.HBM)
        )
        params.append(ScheduleParam(name=p_name, ty="Tensor"))
        env_name[vid], env_tpl[vid], env_map[vid] = p_name, tpl, intern_map(tpl, infer_rows(ts))

    stmts: list[ScheduleStmt] = []
    for op in ordered:
        if (cand := by_op.get(op.name, {}).get(chosen.get(op.name, ""))) is None:
            raise SsaError(f"missing chosen candidate for op {op.name!r}")
        tr = max(1, cand.tile_rows)
        out_tpl = cand.out_cuts[0] if cand.out_cuts else ShapeTemplate(Space.DM)
        in_tpls = [env_tpl[v] for v in op.inputs if v in env_tpl]
        ctx, quant = op_context_and_quant(op, cand)
        xfer = edge_transfer(op.name, len(op.inputs), bridges, in_tpls, out_tpl)
        args: list[str] = []
        for p, vid in enumerate(op.inputs):
            aname = env_name.get(vid, f"v{vid}")
            if vid in env_map and p < len(cand.in_cuts):
                dst_m = intern_map(cand.in_cuts[p], tr)
                if env_map[vid] != dst_m and xfer != "Noop":
                    cname = fresh(f"{aname}_c", "c")
                    stmts.append(
                        ConvertStmt(
                            bind=cname,
                            from_map=env_map[vid],
                            to_map=dst_m,
                            transfer=xfer,
                            arg=aname,
                        )
                    )
                    aname = cname
            args.append(aname)
        bind = fresh(op.name, "op")
        path = ".".join(sanitize_ident(seg, "op") for seg in op.name.split("."))
        stmts.append(
            RunStmt(
                bind=bind,
                path=path,
                context=ctx,
                transfer=xfer,
                quantization=quant,
                state_expr="&mut *state",
                args=args,
            )
        )
        for port, vid in enumerate(op.outputs):
            ot = cand.out_cuts[port] if port < len(cand.out_cuts) else out_tpl
            env_name[vid], env_tpl[vid], env_map[vid] = bind, ot, intern_map(ot, tr)
    res_name = next((env_name[v] for v in reversed(program.outputs) if v in env_name), "")
    if not res_name and stmts and isinstance(stmts[-1], (RunStmt, ConvertStmt, BeginStmt)):
        res_name = stmts[-1].bind
    return ScheduleIr(
        fn_name=sanitize_ident(program.name, "run"),
        model_type="Model",
        state_type="State",
        params=params,
        mappings=mappings,
        stmts=stmts,
        result=res_name,
    )
