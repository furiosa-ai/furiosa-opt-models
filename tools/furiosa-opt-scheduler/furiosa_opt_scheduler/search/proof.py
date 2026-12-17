"""Solver-free forward proof-carrying realization equivalence and `Violation` monoid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..ir import schedule as sc
from ..ir.schedule import format as fmt
from ..ir.schedule import rewrite as rw
from ..ir.schedule.transfer_rules import same_layout
from ..result import Err
from . import program as pg
from .program import projection as pj

__all__ = ["Violation", "Violations", "check_counts", "check_realization"]


@dataclass(frozen=True, slots=True)
class Violation:
    """Single counterexample identifying why a certificate failed certification."""

    reason: str
    site: str


@dataclass(frozen=True, slots=True)
class Violations:
    """`Monoid` accumulating independent proof-check violations."""

    items: tuple[Violation, ...] = ()

    @property
    def messages(self) -> tuple[str, ...]:
        return tuple(f"{violation.site}: {violation.reason}" for violation in self.items)

    def combine(self, other: Violations) -> Violations:
        return Violations(self.items + other.items)

    @staticmethod
    def one(reason: str, site: str) -> Violations:
        return Violations((Violation(reason, site),))


def check_counts(
    schedule: sc.ScheduleIr, base: sc.ScheduleIr | None = None,
    splits: Sequence[pg.AxisSplit] = (),
) -> Violations:  # fmt: skip
    """Verifies unique count declarations and `Each`/`CountLe` count matches."""
    viols, seen_n, seen_p = list[Violation](), set[str](), set[tuple[str, str]]()
    for decl in schedule.counts:
        if decl.name in seen_n or (decl.axis, decl.name) in seen_p:
            viols.append(Violation(f"duplicate count {decl.name!r}", f"scope.count.{decl.axis}"))
        seen_n.add(decl.name)
        seen_p.add((decl.axis, decl.name))
    declared = frozenset(seen_p)

    def walk(steps: tuple[sc.Step, ...]) -> None:
        for step in steps:
            if isinstance(step, sc.Each):
                if (step.axis, step.count) not in declared:
                    msg = f"undeclared loop count {step.count!r} on axis {step.axis!r}"
                    viols.append(Violation(msg, f"scope.count.{step.axis}"))
                walk(step.body)
            elif isinstance(step, sc.Branch):
                gd = step.effective_guard
                if isinstance(gd, sc.CountLe) and gd.count and (gd.axis, gd.count) not in declared:
                    msg = f"undeclared branch count {gd.count!r} on axis {gd.axis!r}"
                    viols.append(Violation(msg, f"scope.count.{gd.axis}"))
                walk((*step.then_body, *step.else_body))

    walk(schedule.body)
    if base is not None:
        sym_ext: dict[str, int] = {}
        for t in base.tensors:
            for sym, sz in t.axis_sizes().items():
                sym_ext[sym] = max(sym_ext.get(sym, 0), sz)
        allowed = set(base.counts) | {
            sc.CountDecl(sp.axis, sp.count, sym_ext.get(sp.axis)) for sp in splits
        }
        got = set(schedule.counts)
        for decl in base.counts:
            if decl not in got:
                viols.append(Violation(f"missing count {decl.name!r}", f"scope.count.{decl.axis}"))
        for decl in schedule.counts:
            if decl not in allowed:
                viols.append(Violation(f"unapproved {decl.name!r}", f"scope.count.{decl.axis}"))
    return Violations(tuple(viols))


def check_realization(
    prog: pg.Program, assign: pg.Assignment, emitted: sc.ScheduleIr,
    source: sc.ScheduleIr | None = None, derivation: Sequence[rw.Rewrite] = (),
) -> Violations:  # fmt: skip
    """Proves `emitted` via solver-free forward `Derivation` replay and `Assignment` checks."""
    src, viols = (source if source is not None else emitted), list[Violation]()
    if emitted.family != src.family or emitted.chips != src.chips:
        viols.append(Violation("schedule header (family/chips) mutated", "realization.header"))
    bounds = {ax.name: ax.capacity for ax in prog.parameters.axes}
    replayed = rw.replay(src, derivation, prog.parameters.machine, bounds=bounds)
    if isinstance(replayed, Err):
        return Violations.one(replayed.error.reason, f"derivation.{replayed.error.rule}")
    expected = replayed.value
    got_t, exp_t = {t.name: t for t in emitted.tensors}, {t.name: t for t in expected.tensors}
    alias_map: dict[str, str] = {}

    def norm(steps: tuple[sc.Step, ...]) -> tuple[sc.Step, ...]:
        out: list[sc.Step] = []
        for s in steps:
            if isinstance(s, sc.Run) and s.dst_tensor:
                base = s.output if s.output in exp_t else fmt.strip_pipeline_suffix(s.output)
                if s.dst_tensor != base and s.dst_tensor in got_t and base in exp_t:
                    alias_map[base] = s.dst_tensor
                out.append(s.model_copy(update={"dst_tensor": None}))
            elif isinstance(s, sc.Each):
                out.append(s.model_copy(update={"body": norm(s.body)}))
            elif isinstance(s, sc.Branch):
                tb, eb = norm(s.then_body), norm(s.else_body)
                out.append(s.model_copy(update={"then_body": tb, "else_body": eb}))
            else:
                out.append(s)
        return tuple(out)

    if norm(emitted.body) != norm(expected.body):
        viols.append(Violation("emitted body diverges from derivation replay", "realization.body"))

    def flat_runs(steps: tuple[sc.Step, ...]) -> list[sc.Run]:
        return [
            r for s in steps for r in (
                (s,) if isinstance(s, sc.Run) else flat_runs(s.body) if isinstance(s, sc.Each)
                else (*flat_runs(s.then_body), *flat_runs(s.else_body))
            )
        ]  # fmt: skip

    exp_runs = flat_runs(expected.body)
    for r in exp_runs:
        base_r = r.output if r.output in exp_t else fmt.strip_pipeline_suffix(r.output)
        name = r.dst_tensor or base_r
        if r.synthesized_dst and (et := exp_t.get(name)) is not None:
            gt = got_t.get(alias_map.get(name, name))
            if gt is not None and gt.name != name:
                gt = gt.model_copy(update={"name": name})
            if gt != et:
                viols.append(Violation(f"tensor {name!r} diverges", f"realization.tensor.{name}"))

    op_map: dict[tuple[str, str], tuple[pg.Choice, int, bool, bool]] = {}
    for dec in assign.operations:
        op = prog.parameters.operations[dec.operation]
        out_name = prog.parameters.tensors[int(op.output)].name
        ch = prog.parameters.choices[dec.operation][int(dec.choice)]
        info = (ch, dec.shift, len(op.legal_units) == 2, op.inner_shift)
        op_map[(op.named, out_name)] = info
        op_map.setdefault((op.named, ""), info)

    def lookup(run: sc.Run) -> tuple[pg.Choice, int, bool, bool] | None:
        return op_map.get((run.named, fmt.strip_pipeline_suffix(run.output))) or op_map.get(
            (run.named, "")
        )

    src_runs = {r.bind: r for r in flat_runs(src.body)}
    exp_by_named: dict[str, list[sc.Run]] = {}
    for r in exp_runs:
        exp_by_named.setdefault(r.named, []).append(r)

    orig_layouts, prot = {t.name: t for t in src.tensors}, pj.protected_tensors(src)
    mc_routes = {
        fmt.strip_pipeline_suffix(r.bind)
        for r in derivation
        if isinstance(r, rw.Route) and isinstance(r.method, sc.HbmMulticastMethod)
    }
    sh_binds, rm_binds, ins_edges = dict[str, int](), set[str](), set[tuple[str, str]]()
    valid_tiles = {c.tile for c, _, _, _ in op_map.values() if c.tile > 1}

    def add_v(reason: str, site: str) -> None:
        viols.append(Violation(reason, site))

    for rule in derivation:
        match rule:
            case rw.ModuloShift():
                for b, off in rule.shifts or ((rule.bind, rule.offset),):
                    sh_binds[b] = off
                    if (sr := src_runs.get(b)) and (info := lookup(sr)) and info[1] != off:
                        add_v(f"shift {off} != {info[1]} on {b!r}", f"realization.shift.{b}")
            case rw.PingPong():
                for b in rule.binds or (rule.bind,):
                    sh_binds[b] = 1
                    if (sr := src_runs.get(b)) and (info := lookup(sr)) and info[1] != 1:
                        add_v(f"pingpong shift mismatch on {b!r}", f"realization.shift.{b}")
            case rw.Hoist(bind=b, store=st):
                if (
                    (sr := src_runs.get(b)) and (info := lookup(sr))
                    and not (info[0].hoisted or (info[1] > 0 and not info[3]))
                ):  # fmt: skip
                    add_v(f"unassigned hoist {b!r}", f"realization.hoist.{b}")
                if st and (ss := src_runs.get(st)) and (si := lookup(ss)) and not si[0].hoisted:
                    add_v(f"unassigned store hoist {st!r}", f"realization.hoist.{st}")
            case rw.Tile(axis=ax, factor=fac) if valid_tiles and fac not in valid_tiles:
                add_v(f"tile {fac} not in assignment", f"realization.tile.{ax}")
            case rw.RemoveTransfer(bind=b):
                rm_binds.add(b)
                sr = src_runs.get(b)
                info = lookup(sr) if sr is not None else None
                if info is None or not pg.boundary.is_identity_choice(info[0]):
                    add_v(f"unassigned remove_transfer {b!r}", f"realization.remove.{b}")
            case rw.InsertTransfer(producer=p, consumer=c):
                ins_edges.add((p, c))
            case _:
                pass

    for r in src_runs.values():
        if (info := lookup(r)) is None:
            continue
        ch, sh, dual, _ = info
        if r.bind in rm_binds:
            if any(er.bind == r.bind for er in exp_runs):
                add_v(f"removed transfer {r.bind!r} still present", f"realization.remove.{r.bind}")
            continue
        if pg.boundary.is_identity_choice(ch):
            add_v(f"identity transfer {r.bind!r} not removed", f"realization.remove.{r.bind}")
            continue
        new_t = pj.choose_tensor(ch, orig_layouts.get(r.output), prot)
        if new_t is not None and exp_t.get(r.output) != new_t:
            add_v(f"residency mismatch on {r.output!r}", f"realization.tensor.{r.output}")
        if pj.needs_hbm_multicast(r, ch, orig_layouts):
            if r.bind not in mc_routes:
                add_v(f"missing HbmMulticast on {r.bind!r}", f"realization.route.{r.bind}")
        else:
            exp_m = pj.choose_method(r, ch, dual)
            for er in exp_by_named.get(r.named, ()):
                if er.method != exp_m and (dual or not isinstance(exp_m, sc.DirectMethod)):
                    add_v(f"method mismatch on {r.bind!r}", f"realization.route.{r.bind}")
        in_loop = any(
            isinstance(st, sc.Each) and any(x.bind == r.bind for x in flat_runs(st.body))
            for st in expected.body
        )
        if sh > 0 and not r.operands and r.bind not in sh_binds and in_loop:
            add_v(f"shift={sh} unrealized on {r.bind!r}", f"realization.shift.{r.bind}")

    active_edges = pg.boundary.active_edge_transfers(prog, assign, orig_layouts)
    for op_u, op_v, base_nm, dst_t, _ in active_edges:
        if (cur_src := exp_t.get(base_nm)) is None or same_layout(cur_src, dst_t):
            continue
        pb = {r.bind for r in src_runs.values() if r.named == op_u.named and r.bind not in rm_binds}
        cb = {r.bind for r in src_runs.values() if r.named == op_v.named and r.bind not in rm_binds}
        if pb and cb and not any((p, c) in ins_edges for p in pb for c in cb):
            msg = f"missing InsertTransfer {op_u.named!r}->{op_v.named!r}"
            add_v(msg, f"realization.edge.{base_nm}")
    return Violations(tuple(viols))
