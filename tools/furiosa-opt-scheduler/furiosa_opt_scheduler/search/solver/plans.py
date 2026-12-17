"""Per-operation `RunPlan` construction and downward shift-closed loop shift analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ...ir.schedule import At, Each, Index, Run, ScheduleIr, Step
from ...ir.schedule.format import strip_pipeline_suffix
from ...ir.schedule.lower import collect_locals, collect_uses, unpack_names
from ...ir.schedule.order import StepMeta
from ..program import Assignment, Choice, Program

__all__ = [
    "PlanMap",
    "RunPlan",
    "build_plans",
    "can_pingpong",
    "find_each",
    "flat_runs",
    "hoist_candidates",
    "hoisted_set",
    "is_shifted_each",
    "lookup_plan",
    "loop_shifts",
    "step_meta_map",
]


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Per-operation lowering metadata derived from a solved `Assignment`."""

    choice: Choice
    shift: int
    start: int
    dual_unit: bool
    inner_shift: bool = False
    end: int = 0


PlanMap = Mapping[tuple[str, str], RunPlan]


def build_plans(program: Program, assignment: Assignment) -> dict[tuple[str, str], RunPlan]:
    """Builds `(named, output) -> RunPlan` lookup table from `(program, assignment)`."""
    plans: dict[tuple[str, str], RunPlan] = {}
    last_st = assignment.shapes[-1] if assignment.shapes else None
    for dec in assignment.operations:
        op = program.parameters.operations[dec.operation]
        out_name = program.parameters.tensors[int(op.output)].name
        ch = program.parameters.choices[dec.operation][int(dec.choice)]
        st = last_st.starts[dec.operation].to_ticks() if last_st else 0
        en = last_st.ends[dec.operation].to_ticks() if last_st else 0
        plan = RunPlan(ch, dec.shift, st, len(op.legal_units) == 2, op.inner_shift, en)
        plans[(op.named, out_name)] = plan
        plans.setdefault((op.named, ""), plan)
    return plans


def lookup_plan(plans: PlanMap, run: Run) -> RunPlan | None:
    """Finds the `RunPlan` for `run`, stripping pipeline stage tags from its output name."""
    return plans.get((run.named, strip_pipeline_suffix(run.output))) or plans.get((run.named, ""))


def find_each(schedule: ScheduleIr, axis: str, var: str, index: int = 0) -> Each | None:
    """Finds the `index`-th `Each(axis, var)` currently live in `schedule.body`."""
    seen = [0]

    def walk(steps: tuple[Step, ...]) -> Each | None:
        for s in steps:
            if isinstance(s, Each):
                if s.axis == axis and s.var == var:
                    if seen[0] == index:
                        return s
                    seen[0] += 1
                if (hit := walk(s.body)) is not None:
                    return hit
            elif (
                not isinstance(s, Run)
                and (hit := walk(s.then_body) or walk(s.else_body)) is not None
            ):
                return hit
        return None

    return walk(schedule.body)


def is_shifted_each(step: Each, plans: PlanMap) -> bool:
    """Returns `True` iff nested `step` shifts as an atomic unit along its enclosing outer loop."""
    runs: list[Run] = []

    def collect(body: tuple[Step, ...]) -> None:
        for s in body:
            if isinstance(s, Run):
                runs.append(s)
            elif isinstance(s, Each):
                collect(s.body)
            else:
                collect(s.then_body)
                collect(s.else_body)

    collect(step.body)
    outer_p = [p for r in runs if (p := lookup_plan(plans, r)) is not None and not p.inner_shift]
    return bool(outer_p) and all(p.shift > 0 for p in outer_p)


def loop_shifts(each: Each, plans: PlanMap, is_outer: bool) -> tuple[tuple[str, int], ...]:
    """Computes downward shift-closed `(bind, offset)` pairs for direct children of `each`."""
    cand: dict[str, int] = {}
    name_owner: dict[str, str] = {}
    nodes: list[tuple[str, tuple[str, ...], frozenset[str]]] = []
    shifted_each_inits: set[str] = set()
    for s in each.body:
        if isinstance(s, Run):
            defs = tuple(dict.fromkeys((s.bind, *s.all_outputs())))
            nodes.append((s.bind, defs, frozenset(o.name for o in s.operands)))
            p = lookup_plan(plans, s)
            already_peeled = any(isinstance(c, At) for c in s.position)
            if p is not None and p.shift > 0 and not already_peeled:
                ref_var = any(isinstance(c, Index) and c.var == each.var for c in s.position)
                ok = (
                    (p.inner_shift or is_outer)
                    if each.tile is not None
                    else (is_outer or p.inner_shift or ref_var)
                )
                if ok:
                    cand[s.bind] = p.shift
                    for nm in defs:
                        name_owner[nm] = s.bind
            elif (
                s.synthesized_dst and len(s.operands) == 1 and not already_peeled
                and (ow := name_owner.get(s.operands[0].name)) in cand
            ):  # fmt: skip
                cand[s.bind] = cand[ow]
                for nm in defs:
                    name_owner[nm] = s.bind
        elif isinstance(s, Each):
            b_toks = unpack_names(s.bind)
            if s.bind:
                nodes.append((s.bind, b_toks, collect_uses((s,))))
            if is_outer and s.bind and s.tile is None and is_shifted_each(s, plans):
                cand[s.bind] = 1
                shifted_each_inits.update(unpack_names(s.init))
                for tok in b_toks:
                    name_owner[tok] = s.bind
    if shifted_each_inits:
        for s in each.body:
            if isinstance(s, Run) and s.bind not in cand and s.bind in shifted_each_inits:
                cand[s.bind] = 1
                for nm in (s.bind, *s.all_outputs()):
                    name_owner[nm] = s.bind
    if not cand:
        return ()
    carry_toks = frozenset(unpack_names(each.carry))
    local_defs = frozenset(d for _, defs, _ in nodes for d in defs) - carry_toks
    changed = True
    while changed:
        changed = False
        for bind, _, uses in nodes:
            if bind in cand and any(
                u in local_defs and name_owner.get(u) not in cand for u in uses
            ):
                cand.pop(bind, None)
                changed = True
    return tuple(
        (s.bind, cand[s.bind])
        for s in each.body
        if isinstance(s, Run | Each) and s.bind and s.bind in cand
    )


def hoisted_set(steps: tuple[Step, ...], plans: PlanMap) -> frozenset[str]:
    """Returns bindings of direct `Run`s in `steps` whose `Choice` selects hoisting."""
    return frozenset(
        s.bind
        for s in steps
        if isinstance(s, Run) and (p := lookup_plan(plans, s)) is not None and p.choice.hoisted
    )


def hoist_candidates(each: Each, plans: PlanMap, has_outer_untiled: bool) -> tuple[str, ...]:
    """Returns bindings of invariant direct `Run`s eligible to hoist out of tiled `each`."""
    b_defs = {nm for x in each.body if isinstance(x, Run) for nm in (x.bind, *x.all_outputs())}
    out: list[str] = []
    for ch_s in each.body:
        if not isinstance(ch_s, Run) or (p := lookup_plan(plans, ch_s)) is None:
            continue
        out_sh = has_outer_untiled and p.shift > 0 and not p.inner_shift
        inv = each.axis not in {ax for ax, _ in ch_s.axes} and not any(
            o.name in (b_defs - {ch_s.bind, *ch_s.all_outputs()}) for o in ch_s.operands
        )
        if (p.choice.hoisted or out_sh) and inv:
            out.append(ch_s.bind)
    return tuple(out)


def can_pingpong(
    each: Each,
    specs: tuple[tuple[str, int], ...],
    plans: PlanMap,
    count_bounds: Mapping[str, int],
    is_outer: bool,
) -> bool:
    """Returns `True` iff inner untiled `each` qualifies for 2-slot TRF ping-pong unrolling."""
    cnt_b = count_bounds.get(each.count)
    if is_outer or each.tile is not None or cnt_b is None or cnt_b < 2 or cnt_b % 2 != 0:
        return False
    b_runs = {x.bind: x for x in each.body if isinstance(x, Run)}
    l_sc = collect_locals(each.body) | frozenset(unpack_names(each.carry))
    return all(
        off == 1
        and (r := b_runs.get(b)) is not None
        and len(r.all_outputs()) <= 1
        and not any(o.name in l_sc for o in r.operands)
        for b, off in specs
    ) and any(
        (p := lookup_plan(plans, b_runs[b])) is not None
        and (p.choice.trf_live_to_consumers or any(c.trf > 0 for c in p.choice.costs))
        for b, _ in specs
    )


def flat_runs(steps: tuple[Step, ...]) -> list[Run]:
    """Flattens all `Run` nodes in tree pre-order across nested `Each` and `Branch` arms."""
    return [
        r
        for s in steps
        for r in (
            (s,)
            if isinstance(s, Run)
            else flat_runs(s.body)
            if isinstance(s, Each)
            else (*flat_runs(s.then_body), *flat_runs(s.else_body))
        )
    ]


def step_meta_map(plans: PlanMap, assignment: Assignment) -> dict[tuple[str, str], StepMeta]:
    """Builds `StepMeta` ordering metadata with outer-loop modulo period for shifted runs."""
    per_t = assignment.shapes[-1].period.to_ticks() if assignment.shapes else 0
    return {
        k: StepMeta(p.start, p.end, p.shift, 0 if p.inner_shift else per_t)
        for k, p in plans.items()
    }
