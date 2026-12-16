"""Builds a declarative `Program` by composing loop analysis, normalized choices, and laws."""

from __future__ import annotations

from dataclasses import replace
from itertools import chain

from ...cost import floor
from ...ir import work
from ...ir.schedule import Branch, Each, ScheduleIr, Step
from ...ir.schedule import layout as ly
from ...ir.schedule import method as sm
from ...ir.visa import VisaIr
from ...machine import Machine
from . import boundary, branch, emit, loops, tiling
from . import choices as ch_mod
from .law import RESOURCE_LABELS
from .model import (
    Axis,
    BuildOptions,
    Envelope,
    Objective,
    Operation,
    OperationId,
    Parameters,
    Program,
    Target,
    Tensor,
    TensorId,
    TensorUse,
    Variables,
    resolve_target,
)
from .precedence import InnerShiftGraph, inner_shift_ops

__all__ = ["build"]


def build(
    schedule: ScheduleIr,
    visa: VisaIr,
    envelope: Envelope,
    target: Machine | Target,
    options: BuildOptions | None = None,
) -> Program:
    """Builds dense `Parameters`, `Variables`, algebraic `laws`, and `Objective` from VISA IR."""
    opts = options or BuildOptions()
    resolved = resolve_target(target)
    layouts = {t.name: t for t in schedule.tensors}
    orig_axes: frozenset[str] = frozenset()
    lifted_origins: dict[str, tuple[Each, int]] = {}
    if opts.floor_schedule is not None:
        orig_sites, _, orig_tiled = loops.collect_sites(
            opts.floor_schedule.body,
            opts.floor_schedule.counts,
            {t.name: t for t in opts.floor_schedule.tensors},
        )
        visa = visa.join([site.run for site in orig_sites])
        orig_axes = frozenset(e.axis for e in orig_tiled)
        lifted_origins = {
            s.run.named: (orig_tiled[s.tiled_id], len(orig_tiled))
            for s in orig_sites
            if s.tiled_id is not None
        }
    sites, has_loop, tiled = loops.collect_sites(schedule.body, schedule.counts, layouts)
    split_axes: frozenset[str] = (
        frozenset(e.axis for e in tiled) - orig_axes
        if opts.floor_schedule is not None
        else frozenset()
    )
    visa = visa.join([site.run for site in sites])
    sites.sort(key=lambda site: (site.run.named, site.run.bind))

    names: list[str] = []
    tids: dict[str, TensorId] = {}
    producers: dict[str, int] = {}
    for i, site in enumerate(sites):
        for out_name in site.run.all_outputs():
            if out_name not in tids:
                tids[out_name] = TensorId(len(names))
                names.append(out_name)
            producers[out_name] = i
    bind_out = {site.run.bind: site.run.output for site in sites}
    all_loops: list[Each] = []

    def collect_loops(steps: tuple[Step, ...]) -> None:
        for step in steps:
            if isinstance(step, Each):
                all_loops.append(step)
                collect_loops(step.body)
            elif isinstance(step, Branch):
                collect_loops(step.then_body)
                collect_loops(step.else_body)

    collect_loops(schedule.body)
    loop_alias = {k: v[0] for k, v in branch.each_aliases(all_loops).items() if v}

    def resolve_operand(name: str) -> str:
        if name in producers:
            return name
        cur, seen_nm = name, set[str]()
        while cur in loop_alias and cur not in seen_nm:
            seen_nm.add(cur)
            cur = loop_alias[cur]
        if cur in producers:
            return cur
        mapped = bind_out.get(cur)
        return mapped if mapped is not None and mapped in producers else name

    for site in sites:
        for operand in site.run.operands:
            op_name = resolve_operand(operand.name)
            if op_name not in tids:
                tids[op_name] = TensorId(len(names))
                names.append(op_name)

    consumers: list[list[OperationId]] = [[] for _ in names]
    op_list: list[Operation] = []
    for i, site in enumerate(sites):
        run = site.run
        items = visa.by_origin(run.named) or visa.by_origin(run.bind)
        inputs = tuple(TensorUse(tids[resolve_operand(o.name)], o.access) for o in run.operands)
        for use in inputs:
            consumers[int(use.tensor)].append(OperationId(i))
        out_t = layouts.get(run.output)
        out_scaled = any(f"{nm}_scales" in layouts for nm in run.all_outputs())
        in_scaled = any(
            f"{o.name}_scales" in layouts or f"{resolve_operand(o.name)}_scales" in layouts
            for o in run.operands
        )
        dual_ok = not out_scaled and not in_scaled and isinstance(out_t, ly.DmTensor | ly.TrfTensor)
        has_dpe = any(isinstance(item, work.Dpe) for item in items)
        units = sm.legal_op_units(
            run.op_kind, run.method, has_dpe=has_dpe, allow_dual_transfer=dual_ok
        )
        op_list.append(
            Operation(
                OperationId(i),
                run.named,
                run.op,
                run.axes,
                inputs,
                tids[run.output],
                units,
                run.role,
            )  # fmt: skip
        )
    c_bounds = {k: max(1, b) for ax, nm, b in schedule.counts if b is not None for k in (ax, nm)}
    in_shifts = inner_shift_ops(
        sites,
        InnerShiftGraph(
            producers, consumers, tids, resolve_operand, envelope, len(tiled), c_bounds
        ),
    )
    operations = tuple(
        replace(op, inner_shift=(i in in_shifts), tiled_id=sites[i].tiled_id)
        for i, op in enumerate(op_list)
    )
    tensors = tuple(
        Tensor(
            id=TensorId(i),
            name=name,
            producer=OperationId(producers.get(name, -1)),
            consumers=tuple(consumers[i]),
            axes=(),
            elem_bits=layouts[name].scalar.bits if name in layouts else 16,
            recurrent=has_loop
            and producers.get(name, -1) >= 0
            and OperationId(producers[name]) in consumers[i],
        )
        for i, name in enumerate(names)
    )

    raw_shapes = envelope.corners()
    floor_sched = opts.floor_schedule or schedule
    shapes = tuple(
        (sh, floor(floor_sched, visa, sh, resolved.machine, single_period=True))
        for sh in raw_shapes
    )
    axes = tuple(
        Axis(name=entry.axis, capacity=max(1, entry.span.stop - 1)) for entry in envelope.axes
    )
    tile_env = opts.tile_envelope or envelope
    pe = resolved.machine.chip.cluster.pe
    narrow = pe.tu.te.narrow_rows
    t_lim = tiling.TileLimits(
        pe.sram.vrf_usable, resolved.compiler.slice_dm_limit(resolved.machine), pe.tu.te.reduce_rows
    )
    tile_opts = tuple(
        tiling.prune_vrf_tiles(
            e, loops.tile_candidates(e, tile_env, len(tiled), narrow, layouts), visa, t_lim, layouts
        )
        for e in tiled
    )
    domain = ch_mod.ChoiceDomain(
        tiled, tile_opts, raw_shapes, envelope, resolved.machine, has_loop,
        c_bounds, resolved.compiler, split_axes, lifted_origins,
    )  # fmt: skip
    op_choices = ch_mod.build_choices(sites, operations, visa, layouts, domain)
    params = Parameters(
        operations, tensors, axes, RESOURCE_LABELS, op_choices, shapes,
        resolved.machine, resolved.compiler,
    )  # fmt: skip
    if edge_xfers := boundary.build_edge_transfers(params, layouts):
        params = replace(params, edge_transfers=edge_xfers)
    laws = tuple(
        chain(
            emit.allowed_laws(sites, op_choices, tile_opts),
            emit.duration_laws(op_choices, len(shapes)),
            emit.precedence_laws(params, sites, visa),
            emit.capacity_laws(params, sites, resolved.compiler, visa),
        )
    )
    tile_domains = tuple((each.axis, tile_opts[k]) for k, each in enumerate(tiled)) or tuple(
        (axis.name, (1,)) for axis in axes
    )
    shift_max = max((ch.shift_max for chs in op_choices for ch in chs), default=0)
    return Program(
        params,
        Variables(tile_domains=tile_domains, shift_max=shift_max),
        laws,
        Objective(shapes, opts.corner_targets, opts.metric, opts.layers),
    )
