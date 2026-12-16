"""Pipeline stage operand binding, prologue/epilogue multisets, and loop carry-slot checks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product

from ...ir import schedule as sc
from .collect import LoopFrame, RealizedRun, Violation
from .header import OpExpectation, RealizeContext, match_operand_tags, match_suffix

__all__ = [
    "FramePair", "PathMatch", "StageContext", "check_operand_stages",
    "required_epilogues", "required_prologues",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class FramePair:
    """Matched `(emitted, source)` enclosing loop frames plus ping-pong indicator."""

    got: LoopFrame
    src: LoopFrame
    is_pp: bool


@dataclass(frozen=True, slots=True)
class PathMatch:
    """Result of aligning an emitted run's loop stack against a source run's loop stack."""

    pairs: tuple[FramePair, ...]
    dropped: tuple[LoopFrame, ...]
    elided_vars: frozenset[str]
    pp_count: int


@dataclass(frozen=True, slots=True)
class StageContext:
    """Matched loop frames and dropped-loop `At` steps for one realized run."""

    pairs: tuple[FramePair, ...]
    dropped: tuple[LoopFrame, ...]
    dropped_ats: Mapping[str, int]


def check_operand_stages(
    entry: RealizedRun,
    src: RealizedRun,
    stage: StageContext,
    op_exp: OpExpectation,
    ctx: RealizeContext,
) -> Violation | None:
    """Verifies output and operand stage bindings (prologue/steady/epilogue and `_p{k}`)."""
    named = op_exp.named
    pos_sh = {p.var: p.shift for p in entry.run.position if isinstance(p, sc.Index)}
    src_sh = {p.var: p.shift for p in src.run.position if isinstance(p, sc.Index)}
    has_epi_drop = any(step < 0 for step in stage.dropped_ats.values())
    has_pro_drop = any(step >= 0 for step in stage.dropped_ats.values())
    has_kept_shift = any(
        pos_sh.get(fp.got.var, 0) > src_sh.get(fp.src.var, 0) for fp in stage.pairs
    )
    has_pp = any(fp.is_pp for fp in stage.pairs)
    out_tags: set[str] = set()
    if has_pro_drop:
        out_tags.add("init")
    if has_epi_drop:
        out_tags.add("last")
    if has_kept_shift:
        out_tags.add("next")
    if has_pp:
        out_tags.update(("a", "b"))
    allow_digits = has_pro_drop or has_epi_drop
    out_pairs = (
        tuple(zip(entry.run.outputs, src.run.outputs, strict=True))
        if entry.run.outputs
        else ((entry.run.bind, src.run.bind),)
    )
    for idx, (go_nm, so_nm) in enumerate(out_pairs):
        tags_o = match_suffix(go_nm, so_nm)
        if tags_o is None and so_nm.endswith("_next"):
            tags_o = match_suffix(go_nm, so_nm.removesuffix("_next"))
        if tags_o is None or any(
            t not in out_tags and not (allow_digits and t.isdigit()) for t in tags_o
        ):
            msg = f"output stage mismatch for {named!r}[{idx}]: {go_nm!r} vs {so_nm!r}"
            return Violation(msg, f"realization.outputs.{named}")

    eff_ops = op_exp.mc_operands.get(entry.run.bind, entry.run.operands)
    for idx, (go, so) in enumerate(zip(eff_ops, src.run.operands, strict=True)):
        matched = match_operand_tags(go.name, so.name, ctx.aliases)
        if matched is None:
            msg = f"operand mismatch for {named!r}[{idx}]: {go.name!r} != {so.name!r}"
            return Violation(msg, f"realization.operands.{named}")
        base, tags = matched
        has_init, has_next, has_last = "init" in tags, "next" in tags, "last" in tags
        p_tags = frozenset(t for t in tags if len(t) >= 2 and t[0] == "p" and t[1:].isdigit())
        allowed_p: set[str] = set()
        kept_same_shift = False
        shifted_any = any(
            (lp2 := ctx.loop_plans.get(p.src.tree_path)) is not None and so.name in lp2.shifted_ops
            for p in stage.pairs
        )
        for fp in stage.pairs:
            lp = ctx.loop_plans.get(fp.src.tree_path)
            if lp is None:
                continue
            if so.name in lp.shifted_ops:
                s_p, s_c = lp.shifted_ops[so.name], pos_sh.get(fp.got.var, 0)
                if fp.is_pp:
                    bad_a = entry.run.bind.endswith("_a") and (
                        has_init or has_next or has_last or "b" in tags
                    )
                    bad_b = entry.run.bind.endswith("_b") and (
                        "b" not in tags or has_init or has_next or has_last
                    )
                    if bad_a or bad_b:
                        msg = f"ping-pong stage mismatch for {named!r}[{idx}]: {go.name!r}"
                        return Violation(msg, f"realization.operands.{named}")
                elif s_c == s_p:
                    kept_same_shift = True
                    bad_init = has_init and not has_pro_drop
                    bad_last = has_last and not has_epi_drop
                    if not has_next or bad_init or bad_last:
                        msg = f"steady stage mismatch for {named!r}[{idx}]: {go.name!r}"
                        return Violation(msg, f"realization.operands.{named}")
                else:
                    if 0 < s_c < s_p:
                        allowed_p.add(f"p{s_c}")
                    bad_p = (s_c == 0 and bool(p_tags)) or (
                        s_c > 0 and (s_c >= s_p or f"p{s_c}" not in p_tags)
                    )
                    if has_init or has_next or has_last or bad_p:
                        msg = f"carry stage mismatch for {named!r}[{idx}]: {go.name!r}"
                        return Violation(msg, f"realization.operands.{named}")
            elif (
                not shifted_any
                and so.name in lp.local_defs
                and not stage.dropped
                and (has_init or has_next or has_last)
            ):
                child_drain = (
                    has_last
                    and not has_init
                    and not has_next
                    and any(
                        cl.drain > 0 and base in cl.local_defs
                        for cp, cl in ctx.loop_plans.items()
                        if len(cp) > len(fp.src.tree_path)
                        and cp[: len(fp.src.tree_path)] == fp.src.tree_path
                    )
                )
                if not child_drain:
                    msg = f"local stage mismatch for {named!r}[{idx}]: {go.name!r}"
                    return Violation(msg, f"realization.operands.{named}")
        if not p_tags.issubset(allowed_p):
            msg = f"invalid pipeline depth suffix for {named!r}[{idx}]: {go.name!r}"
            return Violation(msg, f"realization.operands.{named}")
        for df in stage.dropped:
            at_step = stage.dropped_ats.get(df.var)
            lp = ctx.loop_plans.get(df.tree_path)
            if at_step is None or lp is None:
                continue
            is_local_prod = so.name in lp.shifted_ops or (
                so.name in lp.local_defs and so.name not in lp.carry_names
            )
            if at_step >= 0:
                if is_local_prod and (
                    (not has_init and not p_tags) or has_last or (has_next and not kept_same_shift)
                ):
                    msg = f"prologue stage mismatch for {named!r}[{idx}]: {go.name!r}"
                    return Violation(msg, f"realization.operands.{named}")
            elif op_exp.hoisted:
                if has_init or has_next:
                    msg = f"hoisted epilogue stage mismatch for {named!r}[{idx}]: {go.name!r}"
                    return Violation(msg, f"realization.operands.{named}")
            elif is_local_prod:
                if not has_last or has_init or (has_next and not kept_same_shift):
                    msg = f"epilogue stage mismatch for {named!r}[{idx}]: {go.name!r}"
                    return Violation(msg, f"realization.operands.{named}")
            elif so.name in lp.carry_names and (
                has_init
                or has_next
                or (lp.carry_binds and base not in lp.carry_binds and not has_last)
            ):
                msg = f"epilogue carry stage mismatch for {named!r}[{idx}]: {go.name!r}"
                return Violation(msg, f"realization.operands.{named}")
    return None


def required_epilogues(
    steady_matched: Sequence[tuple[RealizedRun, RealizedRun, PathMatch]],
) -> Counter[tuple[int, ...]]:
    """Computes exact required negative `At(step)` epilogue stage multiset from `expected_drain`."""
    req: Counter[tuple[int, ...]] = Counter()
    for entry, _, pm in steady_matched:
        pos_sh = {p.var: p.shift for p in entry.run.position if isinstance(p, sc.Index)}
        opts = [
            (None, *range(-(drain - op_sh), 0))
            if (drain := fp.src.drain) > (op_sh := pos_sh.get(fp.got.var, 0))
            else (None,)
            for fp in pm.pairs
        ]
        for combo in product(*opts):
            if negs := tuple(step for step in combo if step is not None):
                req[negs] += 1
    return req


def required_prologues(
    steady_matched: Sequence[tuple[RealizedRun, RealizedRun, PathMatch]],
    op_exp: OpExpectation,
) -> Counter[tuple[int, ...]]:
    """Computes exact required non-negative `At(step)` prologue stage multiset for shifted ops."""
    req: Counter[tuple[int, ...]] = Counter()
    for entry, src, pm in steady_matched:
        pos_sh = {p.var: p.shift for p in entry.run.position if isinstance(p, sc.Index)}
        src_sh = {p.var: p.shift for p in src.run.position if isinstance(p, sc.Index)}
        opts: list[tuple[int | None, ...]] = []
        for fp in pm.pairs:
            if fp.is_pp:
                is_pp_pro = (
                    op_exp.shift > 0 and op_exp.inner_shift and entry.run.bind.endswith("_b")
                )
                opts.append((None, 0) if is_pp_pro else (None,))
            else:
                delta = pos_sh.get(fp.got.var, 0) - src_sh.get(fp.src.var, 0)
                opts.append((None, *range(0, delta)) if delta > 0 else (None,))
        for combo in product(*opts):
            if pros := tuple(step for step in combo if step is not None):
                req[pros] += 1
    return req
