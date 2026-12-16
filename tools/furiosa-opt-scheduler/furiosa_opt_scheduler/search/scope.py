"""Lexical scope, SSA def-before-use, and carry memory-space checks on `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce

from ..ir.schedule import Branch, Each, Index, IndexEq, Run, ScheduleIr, Step
from ..ir.schedule import layout as ly
from ..ir.work import MemorySpace
from .cover import Violations, check_realization
from .program.model import AxisSplit
from .realize.carry import check_counts, check_pipelined_carries
from .solver.synthesize.project import SKIP_TOKS, unpack_names

__all__ = ["Violations", "check_counts", "check_realization", "check_scope"]

SYNTH_SUFFIXES = ("_next", "_init", "_last")


@dataclass(frozen=True, slots=True)
class ScopeEnv:
    """Immutable lexical environment threading bound loop vars, SSA names, and residencies."""

    loops: frozenset[str]
    bound: frozenset[str]
    mem: Mapping[str, MemorySpace]


@dataclass(frozen=True, slots=True)
class ScopeChecker:
    """Immutable lexical-scope, SSA, and carry-residency verifier for one `ScheduleIr`."""

    all_defs: frozenset[str]
    next_bases: frozenset[str]
    tensor_mem: Mapping[str, MemorySpace]
    allowed_carry: frozenset[tuple[str, MemorySpace, MemorySpace]] = frozenset()

    @staticmethod
    def layout_mem(tensor: ly.Tensor) -> MemorySpace | None:
        match tensor:
            case ly.HbmTensor():
                return MemorySpace.HBM
            case ly.DmTensor() | ly.DpeTensor():
                return MemorySpace.DM
            case ly.TrfTensor():
                return MemorySpace.TRF
            case ly.VrfTensor():
                return MemorySpace.VRF
            case ly.SpmTensor():
                return MemorySpace.SPM

    @staticmethod
    def collect_defs(steps: tuple[Step, ...]) -> frozenset[str]:
        found: set[str] = set()
        for s in steps:
            if isinstance(s, Run):
                found.update(s.lhs_names())
            elif isinstance(s, Each):
                found.update(unpack_names(s.bind))
                found.update(ScopeChecker.collect_defs(s.body))
            else:
                found.update(ScopeChecker.collect_defs((*s.then_body, *s.else_body)))
        return frozenset(found)

    @staticmethod
    def free_inputs(steps: tuple[Step, ...], bound: frozenset[str] = frozenset()) -> frozenset[str]:
        cur, free = set(bound), set[str]()
        for s in steps:
            if isinstance(s, Run):
                skip = cur | SKIP_TOKS
                free.update(o.name for o in s.operands if o.name not in skip)
                cur.update(s.lhs_names())
            elif isinstance(s, Each):
                raw_init = s.init if s.init is not None else s.carry
                free.update(tok for tok in unpack_names(raw_init) if tok not in cur)
                inner = frozenset(cur) | frozenset(unpack_names(s.carry))
                free.update(ScopeChecker.free_inputs(s.body, inner))
                body_bound = inner | ScopeChecker.collect_defs(s.body)
                free.update(tok for tok in unpack_names(s.result) if tok not in body_bound)
                cur.update(unpack_names(s.bind))
            else:
                free.update(ScopeChecker.free_inputs(s.then_body, frozenset(cur)))
                free.update(ScopeChecker.free_inputs(s.else_body, frozenset(cur)))
        return frozenset(free)

    @staticmethod
    def raw_slots(text: str | None) -> tuple[str, ...]:
        if not text:
            return ()
        return tuple(tok for tok in text.translate(str.maketrans("(),", "   ")).split() if tok)

    @classmethod
    def of(cls, schedule: ScheduleIr, base: ScheduleIr | None = None) -> ScopeChecker:
        defs = cls.collect_defs(schedule.body)
        bases = frozenset(
            d.removesuffix(suf) for d in defs for suf in SYNTH_SUFFIXES if d.endswith(suf)
        )
        tmem = {
            t.name: m
            for t in (*(base.tensors if base is not None else ()), *schedule.tensors)
            if (m := cls.layout_mem(t)) is not None
        }
        allowed: set[tuple[str, MemorySpace, MemorySpace]] = set()
        if base is not None:
            b_chk = cls(cls.collect_defs(base.body), frozenset(), tmem)
            b_free = cls.free_inputs(base.body)
            b_env = ScopeEnv(frozenset(), b_free, {k: tmem[k] for k in b_free if k in tmem})
            b_viols, _ = b_chk.walk(base.body, b_env)
            for v in b_viols.items:
                if v.site.startswith("scope.carry."):
                    axis = v.site.removeprefix("scope.carry.")
                    for im in MemorySpace:
                        for rm in MemorySpace:
                            if f"({im}) vs" in v.reason and f"({rm})" in v.reason:
                                allowed.add((axis, im, rm))
        return cls(defs, bases, tmem, frozenset(allowed))

    def memory(self, name: str, env: Mapping[str, MemorySpace]) -> MemorySpace | None:
        if name in SKIP_TOKS:
            return None
        if (direct := env.get(name) or self.tensor_mem.get(name)) is not None:
            return direct
        for suf in SYNTH_SUFFIXES:
            if name.endswith(suf):
                return self.tensor_mem.get(name.removesuffix(suf))
            if f"{suf}_" in name:
                return self.tensor_mem.get(name.split(f"{suf}_", 1)[0])
        return None

    def is_unbound(self, name: str, bound: frozenset[str]) -> bool:
        return name not in bound and name not in SKIP_TOKS

    def check_run(self, step: Run, env: ScopeEnv) -> tuple[Violations, ScopeEnv]:
        viols = [
            Violations.one(
                f"unbound loop var {c.var!r} in run {step.bind!r}", f"scope.loop.{step.bind}"
            )
            for c in step.position
            if isinstance(c, Index) and c.var not in env.loops
        ]
        viols.extend(
            Violations.one(
                f"unbound operand {o.name!r} in run {step.bind!r}", f"scope.ssa.{step.bind}"
            )
            for o in step.operands
            if self.is_unbound(o.name, env.bound)
        )
        defined = step.lhs_names()
        nxt_mem = dict(env.mem)
        out_m = self.memory(step.output, env.mem) or self.memory(step.bind, env.mem)
        for nm in defined:
            if (m := self.memory(nm, env.mem) or out_m) is not None:
                nxt_mem[nm] = m
        nxt = ScopeEnv(env.loops, env.bound | frozenset(defined), nxt_mem)
        return reduce(Violations.combine, viols, Violations()), nxt

    def check_each(self, step: Each, env: ScopeEnv) -> tuple[Violations, ScopeEnv]:
        raw_init = step.init if step.init is not None else step.carry
        violations = [
            Violations.one(f"unbound init {tok!r} in each {step.axis}", f"scope.init.{step.axis}")
            for tok in unpack_names(raw_init) if self.is_unbound(tok, env.bound)
        ]  # fmt: skip
        init_slots, carry_slots = self.raw_slots(raw_init), self.raw_slots(step.carry)
        body_mem = dict(env.mem)
        for init_tok, carry_tok in zip(init_slots, carry_slots, strict=False):
            if carry_tok not in SKIP_TOKS and (mem := self.memory(init_tok, env.mem)) is not None:
                body_mem[carry_tok] = mem
        body_env = ScopeEnv(
            env.loops | {step.var}, env.bound | frozenset(unpack_names(step.carry)), body_mem
        )
        body_violations, end_env = self.walk(step.body, body_env)
        violations.append(body_violations)
        violations.extend(
            Violations.one(f"unbound result {t!r} in each {step.axis}", f"scope.result.{step.axis}")
            for t in unpack_names(step.result) if self.is_unbound(t, end_env.bound)
        )  # fmt: skip
        res_slots = self.raw_slots(step.result)
        if pipe_v := check_pipelined_carries(step, init_slots, carry_slots, res_slots):
            violations.append(Violations(tuple(pipe_v)))
        for init_tok, res_tok in zip(init_slots, res_slots, strict=False):
            init_mem, res_mem = self.memory(init_tok, env.mem), self.memory(res_tok, end_env.mem)
            if (
                init_mem is not None and res_mem is not None and init_mem != res_mem
                and (step.axis, init_mem, res_mem) not in self.allowed_carry
            ):  # fmt: skip
                msg = f"carry residency mismatch: {init_tok} ({init_mem}) vs {res_tok} ({res_mem})"
                violations.append(Violations.one(msg, f"scope.carry.{step.axis}"))
        next_mem = dict(env.mem)
        for bind_tok, src_tok in zip(
            self.raw_slots(step.bind), res_slots or init_slots, strict=False
        ):
            if bind_tok not in SKIP_TOKS and (mem := self.memory(src_tok, end_env.mem)) is not None:
                next_mem[bind_tok] = mem
        next_env = ScopeEnv(env.loops, env.bound | frozenset(unpack_names(step.bind)), next_mem)
        return reduce(Violations.combine, violations, Violations()), next_env

    def walk(self, steps: tuple[Step, ...], env: ScopeEnv) -> tuple[Violations, ScopeEnv]:
        acc, current = Violations(), env
        for step in steps:
            match step:
                case Run():
                    step_violations, current = self.check_run(step, current)
                    acc = acc.combine(step_violations)
                case Each():
                    step_violations, current = self.check_each(step, current)
                    acc = acc.combine(step_violations)
                case Branch():
                    gd = step.effective_guard
                    if isinstance(gd, IndexEq) and gd.var not in current.loops:
                        msg = f"unbound guard var {gd.var!r} in branch {step.axis}"
                        acc = acc.combine(Violations.one(msg, f"scope.branch.{step.axis}"))
                    then_violations, _ = self.walk(step.then_body, current)
                    else_violations, _ = self.walk(step.else_body, current)
                    acc = acc.combine(then_violations).combine(else_violations)
        return acc, current


def check_scope(
    schedule: ScheduleIr,
    base: ScheduleIr | None = None,
    splits: Sequence[AxisSplit] = (),
    *,
    include_counts: bool = True,
) -> Violations:
    """Checks lexical loop vars, counts, SSA def-before-use, and carry consistency."""
    checker = ScopeChecker.of(schedule, base)
    base_free = ScopeChecker.free_inputs(base.body) if base is not None else frozenset[str]()
    base_defs = ScopeChecker.collect_defs(base.body) if base is not None else frozenset[str]()
    blocked = checker.all_defs | checker.next_bases | base_defs
    seed = base_free | frozenset(t.name for t in schedule.tensors if t.name not in blocked)
    env = ScopeEnv(
        frozenset(), seed, {nm: checker.tensor_mem[nm] for nm in seed if nm in checker.tensor_mem}
    )
    violations, _ = checker.walk(schedule.body, env)
    if include_counts:
        violations = violations.combine(check_counts(schedule, base, splits))
    return violations
