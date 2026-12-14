"""Builds a declarative `Program` by composing loop analysis, normalized choices, and laws."""

from __future__ import annotations

from itertools import chain

from ...cost import floor
from ...ir import work
from ...ir.schedule import Branch, Each, Index, Run, ScheduleIr, Step, Tu
from ...ir.visa import VisaIr
from ...machine import Machine
from . import choices as ch_mod
from . import emit, loops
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
    if opts.floor_schedule is not None:
        orig_sites, _, _ = loops.collect_sites(
            opts.floor_schedule.body,
            opts.floor_schedule.counts,
            {t.name: t for t in opts.floor_schedule.tensors},
        )
        visa = visa.join([site.run for site in orig_sites])
    sites, has_loop, tiled = loops.collect_sites(schedule.body, schedule.counts, layouts)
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
    loop_alias: dict[str, str] = {}

    def collect_aliases(steps: tuple[Step, ...]) -> None:
        for step in steps:
            if isinstance(step, Each):
                if step.bind and step.result and step.bind != step.result:
                    loop_alias[step.bind] = step.result
                collect_aliases(step.body)
            elif isinstance(step, Branch):
                collect_aliases(step.then_body)
                collect_aliases(step.else_body)

    collect_aliases(schedule.body)

    def resolve_operand(name: str) -> str:
        if name in producers:
            return name
        cur, seen_nm = name, set[str]()
        while cur in loop_alias and cur not in seen_nm:
            seen_nm.add(cur)
            cur = loop_alias[cur]
        return cur if cur in producers else name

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
        has_comp = any(isinstance(item, work.Dpe | work.Ve) for item in items)
        units = (
            (Tu.MAIN, Tu.SUB)
            if (not (run.dma is not None and run.tu is None) and has_comp)
            else (run.tu,)
            if (run.dma is None and run.tu is not None)
            else (Tu.MAIN,)
        )
        op_list.append(
            Operation(
                id=OperationId(i),
                named=run.named,
                op=run.op,
                axes=run.axes,
                inputs=inputs,
                output=tids[run.output],
                legal_units=units,
                role=run.role,
            )
        )
    c_bounds = {k: max(1, b) for ax, nm, b in schedule.counts if b is not None for k in (ax, nm)}

    def loop_locals(each: Each) -> frozenset[str]:
        def walk(body: tuple[Step, ...]) -> set[str]:
            found: set[str] = set()
            for step in body:
                if isinstance(step, Run):
                    found.add(step.bind)
                    found.update(step.all_outputs())
                elif isinstance(step, Each):
                    if step.bind:
                        found.add(step.bind)
                    found.update(walk(step.body))
                else:
                    found.update(walk(step.then_body))
                    found.update(walk(step.else_body))
            return found

        toks = each.carry.replace("(", " ").replace(")", " ").replace(",", " ").split()
        return frozenset(walk(each.body) | {t for t in toks if t and t != "_"})

    def is_inner_shift(op_idx: int) -> bool:
        site = sites[op_idx]
        run = site.run
        enc = site.enclosing
        if not enc:
            return False
        inner = enc[-1]
        if len(enc) < 2 and not run.operands:
            return False
        if run not in inner.body or run.bind == inner.result or run.output == inner.result:
            return False
        if not any(isinstance(c, Index) and c.var == inner.var for c in run.position):
            return False
        if any(o.name in loop_locals(inner) for o in run.operands):
            return False
        out_cons = [int(c) for out in run.all_outputs() for c in consumers[int(tids[out])]]
        if not out_cons or not all(inner in sites[c].enclosing for c in out_cons):
            return False
        if inner.tile is not None and inner.tile > 0:
            return loops.max_extent(inner, envelope, len(tiled), c_bounds) > inner.tile
        return c_bounds.get(inner.count, c_bounds.get(inner.axis, 2)) >= 2

    operations = tuple(
        Operation(
            id=op.id,
            named=op.named,
            op=op.op,
            axes=op.axes,
            inputs=op.inputs,
            output=op.output,
            legal_units=op.legal_units,
            role=op.role,
            inner_shift=is_inner_shift(i),
        )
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
        (shape, floor(floor_sched, visa, shape, resolved.machine)) for shape in raw_shapes
    )
    axes = tuple(
        Axis(name=entry.axis, capacity=max(1, entry.span.stop - 1)) for entry in envelope.axes
    )
    tile_env = opts.tile_envelope or envelope
    tile_opts = tuple(loops.tile_candidates(each, tile_env, len(tiled)) for each in tiled)
    domain = ch_mod.ChoiceDomain(
        tiled=tiled,
        tile_opts=tile_opts,
        shapes=raw_shapes,
        envelope=envelope,
        machine=resolved.machine,
        has_loop=has_loop,
        count_bounds=c_bounds,
        dm_limit=resolved.compiler.dm_limit(resolved.machine),
    )
    op_choices = ch_mod.build_choices(sites, operations, visa, layouts, domain)
    params = Parameters(
        operations=operations,
        tensors=tensors,
        axes=axes,
        resources=RESOURCE_LABELS,
        choices=op_choices,
        shapes=shapes,
        machine=resolved.machine,
    )
    laws = tuple(
        chain(
            emit.allowed_laws(sites, op_choices, tile_opts),
            emit.duration_laws(op_choices, len(shapes)),
            emit.precedence_laws(params, sites, visa),
            emit.capacity_laws(params, sites, resolved.compiler),
        )
    )
    tile_domains = tuple((each.axis, tile_opts[k]) for k, each in enumerate(tiled)) or tuple(
        (axis.name, (1,)) for axis in axes
    )
    shift_max = max((ch.shift_max for chs in op_choices for ch in chs), default=0)
    return Program(
        parameters=params,
        variables=Variables(tile_domains=tile_domains, shift_max=shift_max),
        laws=laws,
        objective=Objective(
            shape_floors=shapes,
            corner_targets=opts.corner_targets,
            metric=opts.metric,
            layers=opts.layers,
        ),
    )
