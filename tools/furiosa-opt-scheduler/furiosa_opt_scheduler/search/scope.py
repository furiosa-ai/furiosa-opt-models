"""Lexical scope, SSA def-before-use, and carry memory-space checks on `ScheduleIr`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import reduce

from ..ir.schedule import Branch, Each, Index, Run, ScheduleIr, Step
from ..ir.schedule import layout as ly
from ..ir.work import MemorySpace
from .cover import Violation
from .solver.synthesize.project import SKIP_TOKS, unpack_names

__all__ = ["Violations", "check_scope"]

SYNTH_SUFFIXES = ("_next", "_init", "_last")


@dataclass(frozen=True, slots=True)
class Violations:
    """`Monoid` accumulating independent proof-check violations."""

    items: tuple[Violation, ...] = ()

    @property
    def messages(self) -> tuple[str, ...]:
        return tuple(f"{v.site}: {v.reason}" for v in self.items)

    def combine(self, other: Violations) -> Violations:
        return Violations(self.items + other.items)

    @staticmethod
    def one(reason: str, site: str) -> Violations:
        return Violations((Violation(reason, site),))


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
                found.update((s.bind, *s.all_outputs()))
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
                cur.update((s.bind, *s.all_outputs()))
            elif isinstance(s, Each):
                raw_init = s.init if s.init is not None else s.carry
                free.update(tok for tok in unpack_names(raw_init) if tok not in cur)
                inner = frozenset(cur) | frozenset(unpack_names(s.carry))
                free.update(ScopeChecker.free_inputs(s.body, inner))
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
        bases = frozenset(d.removesuffix("_next") for d in defs if d.endswith("_next"))
        tmem = {
            t.name: m
            for t in (*schedule.tensors, *(base.tensors if base is not None else ()))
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
        if name in bound or name in SKIP_TOKS:
            return False
        return (
            name in self.all_defs
            or name in self.next_bases
            or any(name.endswith(s) or f"{s}_" in name for s in SYNTH_SUFFIXES)
        )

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
        defined = (step.bind, *step.all_outputs())
        nxt_mem = dict(env.mem)
        out_m = self.memory(step.output, env.mem) or self.memory(step.bind, env.mem)
        for nm in defined:
            if (m := self.memory(nm, env.mem) or out_m) is not None:
                nxt_mem[nm] = m
        nxt = ScopeEnv(env.loops, env.bound | frozenset(defined), nxt_mem)
        return reduce(Violations.combine, viols, Violations()), nxt

    def check_each(self, step: Each, env: ScopeEnv) -> tuple[Violations, ScopeEnv]:
        raw_init = step.init if step.init is not None else step.carry
        viols = [
            Violations.one(f"unbound init {tok!r} in each {step.axis}", f"scope.init.{step.axis}")
            for tok in unpack_names(raw_init)
            if self.is_unbound(tok, env.bound)
        ]
        init_slots, carry_slots = self.raw_slots(raw_init), self.raw_slots(step.carry)
        body_mem = dict(env.mem)
        for i_tok, c_tok in zip(init_slots, carry_slots, strict=False):
            if c_tok not in SKIP_TOKS and (im := self.memory(i_tok, env.mem)) is not None:
                body_mem[c_tok] = im
        body_env = ScopeEnv(
            env.loops | {step.var}, env.bound | frozenset(unpack_names(step.carry)), body_mem
        )
        body_v, end_env = self.walk(step.body, body_env)
        viols.append(body_v)
        viols.extend(
            Violations.one(
                f"unbound result {tok!r} in each {step.axis}", f"scope.result.{step.axis}"
            )
            for tok in unpack_names(step.result)
            if self.is_unbound(tok, end_env.bound)
        )
        res_slots = self.raw_slots(step.result)
        for i_tok, r_tok in zip(init_slots, res_slots, strict=False):
            im, rm = self.memory(i_tok, env.mem), self.memory(r_tok, end_env.mem)
            if (
                im is not None
                and rm is not None
                and im != rm
                and (step.axis, im, rm) not in self.allowed_carry
            ):
                msg = f"carry residency mismatch: {i_tok} ({im}) vs {r_tok} ({rm})"
                viols.append(Violations.one(msg, f"scope.carry.{step.axis}"))
        nxt_mem = dict(env.mem)
        for b_tok, s_tok in zip(self.raw_slots(step.bind), res_slots or init_slots, strict=False):
            if b_tok not in SKIP_TOKS and (sm := self.memory(s_tok, end_env.mem)) is not None:
                nxt_mem[b_tok] = sm
        nxt = ScopeEnv(env.loops, env.bound | frozenset(unpack_names(step.bind)), nxt_mem)
        return reduce(Violations.combine, viols, Violations()), nxt

    def walk(self, steps: tuple[Step, ...], env: ScopeEnv) -> tuple[Violations, ScopeEnv]:
        acc, cur = Violations(), env
        for step in steps:
            match step:
                case Run():
                    v, cur = self.check_run(step, cur)
                    acc = acc.combine(v)
                case Each():
                    v, cur = self.check_each(step, cur)
                    acc = acc.combine(v)
                case Branch():
                    tv, _ = self.walk(step.then_body, cur)
                    ev, _ = self.walk(step.else_body, cur)
                    acc = acc.combine(tv).combine(ev)
        return acc, cur


def check_scope(schedule: ScheduleIr, base: ScheduleIr | None = None) -> Violations:
    """Checks lexical loop vars, SSA def-before-use, and carry memory-space consistency."""
    checker = ScopeChecker.of(schedule, base)
    base_free: frozenset[str] = (
        ScopeChecker.free_inputs(base.body) if base is not None else frozenset()
    )
    seed = base_free | frozenset(
        t.name for t in schedule.tensors
        if t.name not in checker.all_defs and t.name not in checker.next_bases
    )  # fmt: skip
    env = ScopeEnv(
        frozenset(), seed, {nm: checker.tensor_mem[nm] for nm in seed if nm in checker.tensor_mem}
    )
    viols, _ = checker.walk(schedule.body, env)
    return viols
