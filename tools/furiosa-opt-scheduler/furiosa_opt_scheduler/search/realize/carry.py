"""Pipelined `Each` carry-slot SSA producer and `counts` declaration integrity checks."""

from __future__ import annotations

from collections.abc import Sequence

from ...ir import schedule as sc
from ..program.model import AxisSplit
from ..program.spacetime.plans import symbol_extents
from ..solver.synthesize.project import unpack_names
from .collect import Violation, Violations
from .header import RealizeContext, match_suffix, operand_matches

__all__ = ["check_counts", "check_each_carries", "check_pipelined_carries"]

ZERO_INITS = frozenset({"Default::default", "Carry::zero"})


def raw_slots(text: str | None) -> tuple[str, ...]:
    """Splits a tuple/scalar carry expression into positional tokens preserving `_`."""
    if not text:
        return ()
    return tuple(tok for tok in text.translate(str.maketrans("(),", "   ")).split() if tok)


def check_each_carries(
    emitted_eaches: Sequence[sc.Each],
    src_eaches: Sequence[sc.Each],
    ctx: RealizeContext,
) -> list[Violation]:
    """Verifies positional `init/carry/result/bind` parity for original loop carry slots."""
    violations: list[Violation] = []
    by_key: dict[tuple[str, str], list[sc.Each]] = {}
    for se in src_eaches:
        by_key.setdefault((se.axis, se.count), []).append(se)

    def matches_source(ee: sc.Each, se: sc.Each) -> bool:
        got_i = raw_slots(ee.init if ee.init is not None else ee.carry)
        got_c, got_r, got_b = raw_slots(ee.carry), raw_slots(ee.result), raw_slots(ee.bind)
        if not se.has_init_carry:
            return not (se.result is not None and ee.result is None and ee.has_carry)
        si_s = raw_slots(se.init if se.init is not None else se.carry)
        sc_s, sr_s, sb_s = raw_slots(se.carry), raw_slots(se.result or se.carry), raw_slots(se.bind)
        if not sc_s:
            return True
        if (
            not ee.has_init_carry
            or ee.result is None
            or len(got_c) < len(sc_s)
            or len(got_r) != len(got_c)
            or len(got_i) != len(got_c)
            or (got_b and len(got_b) != len(got_c))
        ):
            return False
        for k in range(len(sc_s)):
            i_ok = (si_s[k] in ZERO_INITS and got_i[k] in ZERO_INITS) or operand_matches(
                got_i[k], si_s[k], ctx.aliases
            )
            stale = sr_s[k] != sc_s[k] and got_r[k] == got_c[k]
            r_ok = not stale and operand_matches(got_r[k], sr_s[k], ctx.aliases)
            b_ok = True
            if got_b and got_b[k] != "_":
                exp_b = sb_s[k] if k < len(sb_s) else sr_s[k]
                b_ok = match_suffix(got_b[k], exp_b) is not None
            if not (i_ok and r_ok and b_ok):
                return False
        return True

    for ee in emitted_eaches:
        cands = by_key.get((ee.axis, ee.count))
        if not cands:
            continue
        if not any(matches_source(ee, se) for se in cands):
            msg = f"loop carry mismatch on {ee.axis}: bind={ee.bind!r} result={ee.result!r}"
            violations.append(Violation(msg, f"realization.carry.{ee.axis}"))
    return violations


def check_pipelined_carries(
    step: sc.Each,
    init_slots: tuple[str, ...],
    carry_slots: tuple[str, ...],
    res_slots: tuple[str, ...],
) -> list[Violation]:
    """Verifies exact positional `init/carry/result/bind` SSA contracts for `Each` carry slots."""
    site = f"scope.carry.{step.axis}"
    bind_slots = raw_slots(step.bind)
    if carry_slots:
        if not res_slots:
            return [Violation(f"missing loop result for carry on {step.axis}", site)]
        if len(res_slots) != len(carry_slots):
            return [Violation(f"carry/result slot arity mismatch on {step.axis}", site)]
        if init_slots and len(init_slots) != len(carry_slots):
            return [Violation(f"init/carry slot arity mismatch on {step.axis}", site)]
        if bind_slots and len(bind_slots) != len(carry_slots):
            return [Violation(f"bind/carry slot arity mismatch on {step.axis}", site)]

    def has_shift(steps: tuple[sc.Step, ...]) -> bool:
        for s in steps:
            if isinstance(s, sc.Run):
                if any(
                    isinstance(c, sc.Index) and c.var == step.var and c.shift > 0
                    for c in s.position
                ):
                    return True
            elif isinstance(s, sc.Each):
                if has_shift(s.body):
                    return True
            elif has_shift(s.then_body) or has_shift(s.else_body):
                return True
        return False

    def shifted_defs(body: tuple[sc.Step, ...]) -> frozenset[str]:
        found: set[str] = set()
        for child in body:
            if isinstance(child, sc.Run):
                if any(
                    isinstance(c, sc.Index) and c.var == step.var and c.shift > 0
                    for c in child.position
                ):
                    found.update(child.lhs_names())
            elif isinstance(child, sc.Each):
                if has_shift(child.body):
                    found.update(unpack_names(child.bind))
            else:
                found.update(shifted_defs(child.then_body))
                found.update(shifted_defs(child.else_body))
        return frozenset(found)

    body_defs, carry_set = shifted_defs(step.body), frozenset(carry_slots)
    viols: list[Violation] = []
    for idx, (init_tok, carry_tok, res_tok) in enumerate(
        zip(init_slots, carry_slots, res_slots, strict=False)
    ):
        multi: tuple[str, int] | None = None
        if f"{carry_tok}_p1" in carry_set:
            multi = (carry_tok, 0)
        elif "_p" in carry_tok:
            base_c, suf_c = carry_tok.rsplit("_p", 1)
            if suf_c.isdigit() and base_c in carry_set:
                multi = (base_c, int(suf_c))
        base = multi[0] if multi is not None else carry_tok
        nxt_def = next(
            (d for d in body_defs if d == f"{base}_next" or d.startswith(f"{base}_next_")),
            None,
        )
        if nxt_def is None:
            continue
        rem = nxt_def.removeprefix(f"{base}_next")
        if multi is not None:
            stage_k = multi[1]
            exp_inits = (f"{base}_init_{stage_k}{rem}", f"{base}_init_{stage_k}_next")
            nxt_p = f"{base}_p{stage_k + 1}"
            exp_res = nxt_p if nxt_p in carry_set else nxt_def
            exp_binds = (
                f"{base}_last_{stage_k}",
                f"{base}_last_{stage_k}{rem}",
                f"{base}_last",
                base,
            )
        else:
            exp_inits = (f"{base}_init{rem}", f"{base}_init_next", f"{base}_init_0{rem}")
            exp_res = nxt_def
            exp_binds = (f"{base}_last", f"{base}_last{rem}", base, f"{base}_b")
        if init_tok not in exp_inits:
            viols.append(
                Violation(f"pipelined carry {carry_tok!r} init {init_tok!r} invalid", site)
            )
        if res_tok != exp_res:
            msg = f"pipelined carry {carry_tok!r} result {res_tok!r} != {exp_res!r}"
            viols.append(Violation(msg, site))
        bind_tok = bind_slots[idx] if idx < len(bind_slots) else None
        if bind_tok is not None and bind_tok != "_" and bind_tok not in exp_binds:
            viols.append(
                Violation(f"pipelined carry {carry_tok!r} bind {bind_tok!r} invalid", site)
            )
    return viols


def check_counts(
    schedule: sc.ScheduleIr,
    base: sc.ScheduleIr | None = None,
    splits: Sequence[AxisSplit] = (),
) -> Violations:
    """Verifies unique count declarations and `Each`/`CountLe` count matches."""
    viols: list[Violation] = []
    seen_names: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for decl in schedule.counts:
        if decl.name in seen_names or (decl.axis, decl.name) in seen_pairs:
            msg = f"duplicate count {decl.name!r} on axis {decl.axis!r}"
            viols.append(Violation(msg, f"scope.count.{decl.axis}"))
        seen_names.add(decl.name)
        seen_pairs.add((decl.axis, decl.name))
    declared = frozenset(seen_pairs)

    def walk(steps: tuple[sc.Step, ...]) -> None:
        for step in steps:
            if isinstance(step, sc.Each):
                if (step.axis, step.count) not in declared:
                    msg = f"undeclared loop count {step.count!r} on axis {step.axis!r}"
                    viols.append(Violation(msg, f"scope.count.{step.axis}"))
                walk(step.body)
            elif isinstance(step, sc.Branch):
                gd = step.effective_guard
                if (
                    isinstance(gd, sc.CountLe)
                    and gd.count is not None
                    and (gd.axis, gd.count) not in declared
                ):
                    msg = f"undeclared branch count {gd.count!r} on axis {gd.axis!r}"
                    viols.append(Violation(msg, f"scope.count.{gd.axis}"))
                walk(step.then_body)
                walk(step.else_body)

    walk(schedule.body)
    if base is not None:
        sym_ext = symbol_extents(base.tensors)
        allowed = set(base.counts) | {
            sc.CountDecl(sp.axis, sp.count, sym_ext.get(sp.axis)) for sp in splits
        }
        got_counts = set(schedule.counts)
        for decl in base.counts:
            if decl not in got_counts:
                msg = f"missing source count {decl.name!r} on axis {decl.axis!r}"
                viols.append(Violation(msg, f"scope.count.{decl.axis}"))
        for decl in schedule.counts:
            if decl not in allowed:
                msg = f"unapproved count {decl.name!r} on axis {decl.axis!r}"
                viols.append(Violation(msg, f"scope.count.{decl.axis}"))
    return Violations(tuple(viols))
