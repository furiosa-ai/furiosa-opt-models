"""Opaque-DM ConvertStmt alias folding and in-place accumulator/carry promotion."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, assert_never

from . import schedule_ir as si
from .schedule_verify import branch_writes, collect_idents, extract_root_idents, strip_mut

IDENT_ONLY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
IDENT_OR_REF_RE: Final[re.Pattern[str]] = re.compile(r"&?[A-Za-z_][A-Za-z0-9_]*\b")
MAX_FOLD_PASSES: Final[int] = 4


@dataclass(frozen=True, slots=True)
class FoldScope:
    live_after: frozenset[str] = frozenset()
    in_branch: bool = False
    keep_self: frozenset[str] = frozenset()


EMPTY_SCOPE: Final[FoldScope] = FoldScope()


def rewrite_alias(expr: str, aliases: Mapping[str, str]) -> str:
    """Substitute variable aliases while collapsing duplicate leading `&`."""
    if not aliases or not expr:
        return expr

    def sub_one(match: re.Match[str]) -> str:
        raw, start, end = match.group(0), match.start(), match.end()
        has_ref = raw.startswith("&")
        tok = raw[1:] if has_ref else raw
        if tok not in aliases:
            return raw
        if not has_ref and start > 0 and expr[start - 1] == ".":
            return raw
        if not has_ref and start >= 2 and expr[start - 2 : start] == "::":
            return raw
        if expr[end : end + 2] == "::":
            return raw
        rep = aliases[tok]
        return (rep if rep.startswith("&") else f"&{rep}") if has_ref else rep

    return IDENT_OR_REF_RE.sub(sub_one, expr)


def collect_mutated(stmts: Sequence[si.ScheduleStmt]) -> set[str]:
    """Collect variable names assigned or mutably borrowed anywhere in `stmts`."""
    mutated: set[str] = set()
    for st in stmts:
        match st:
            case si.RunStmt():
                if st.assign:
                    mutated.add(strip_mut(st.bind)[0])
                for expr in (st.state_expr, *st.args):
                    if expr.startswith("&mut "):
                        mutated.update(extract_root_idents(expr[5:]))
            case si.ConvertStmt():
                if st.assign:
                    mutated.add(strip_mut(st.bind)[0])
            case si.BeginStmt():
                pass
            case si.ForStmt():
                mutated.update(collect_mutated(st.body))
            case si.BranchStmt():
                mutated.update(collect_mutated(st.then_body), collect_mutated(st.else_body))
            case unreachable:
                assert_never(unreachable)
    return mutated


def stmt_touches(st: si.ScheduleStmt, targets: frozenset[str]) -> bool:
    """Return whether `st` reads, binds, or mutates any identifier in `targets`."""
    if targets & collect_idents([st]) or targets & collect_mutated([st]):
        return True
    match st:
        case si.RunStmt() | si.ConvertStmt():
            return strip_mut(st.bind)[0] in targets
        case si.BeginStmt():
            return bool({strip_mut(st.bind)[0], strip_mut(st.state_bind)[0]} & targets)
        case si.ForStmt():
            return st.var in targets or any(stmt_touches(c, targets) for c in st.body)
        case si.BranchStmt():
            return any(stmt_touches(c, targets) for c in (*st.then_body, *st.else_body))
        case unreachable:
            assert_never(unreachable)


def is_invariant_mut(
    name: str, init: str, stmts: Sequence[si.ScheduleStmt], *, is_read: bool = True
) -> bool:
    """Return whether mutable binding `name = init` never diverges from `init` in `stmts`."""
    roots = frozenset(extract_root_idents(init)) if is_read else frozenset()
    if roots & collect_mutated(stmts):
        return False
    stack = list(stmts)
    while stack:
        st = stack.pop()
        match st:
            case si.RunStmt():
                b_nm = strip_mut(st.bind)[0]
                if (st.assign and b_nm == name) or (not st.assign and b_nm in roots):
                    return False
                for ex in (st.state_expr, *st.args):
                    if ex.startswith("&mut ") and name in extract_root_idents(ex[5:]):
                        return False
            case si.ConvertStmt():
                b_nm = strip_mut(st.bind)[0]
                if (st.assign and b_nm == name and st.arg not in (name, init)) or (
                    not st.assign and b_nm in roots
                ):
                    return False
            case si.BeginStmt():
                if {strip_mut(st.bind)[0], strip_mut(st.state_bind)[0]} & roots:
                    return False
            case si.ForStmt():
                if st.var in roots:
                    return False
                stack.extend(st.body)
            case si.BranchStmt():
                stack.extend((*st.then_body, *st.else_body))
            case unreachable:
                assert_never(unreachable)
    return True


def can_reuse_target(
    slot: str,
    target: str,
    rest: Sequence[si.ScheduleStmt],
    aliases: Mapping[str, str],
    sc: FoldScope,
) -> bool:
    """Return whether `mut slot = target; ...; target = slot` can reuse `target` directly."""
    tgt_set = frozenset((target,))
    for idx, st in enumerate(rest):
        if isinstance(st, si.ConvertStmt) and st.assign and st.arg == slot:
            dst = aliases.get(strip_mut(st.bind)[0], strip_mut(st.bind)[0])
            if dst == target:
                if slot in sc.live_after or slot in collect_idents(rest[idx + 1 :]):
                    return False
                return not sc.in_branch or slot in branch_writes(rest[:idx])
        if stmt_touches(st, tgt_set):
            return False
    return False


def promote_run(out: list[si.ScheduleStmt], arg: str, assign_tgt: str | None = None) -> bool:
    """Promote an earlier non-assign RunStmt binding `arg` to `mut arg` or `assign_tgt = ...`."""
    watch = frozenset((assign_tgt, arg)) if assign_tgt is not None else frozenset()
    for back in range(len(out) - 1, -1, -1):
        prev = out[back]
        if isinstance(prev, si.RunStmt) and not prev.assign:
            p_nm, p_mut = strip_mut(prev.bind)
            if p_nm == arg:
                if assign_tgt is not None:
                    out[back] = prev.model_copy(update={"bind": assign_tgt, "assign": True})
                elif not p_mut:
                    out[back] = prev.model_copy(update={"bind": f"mut {p_nm}"})
                return True
        if watch and stmt_touches(prev, watch):
            return False
    return False


def fold_branch(
    st: si.BranchStmt, aliases: dict[str, str], rest_live: frozenset[str]
) -> si.BranchStmt:
    """Fold both arms of a branch while preserving symmetric join-variable writes."""
    arm_sc = FoldScope(rest_live, in_branch=True)
    tf = fold_stmts(st.then_body, dict(aliases), arm_sc)
    ef = fold_stmts(st.else_body, dict(aliases), arm_sc)
    tw, ew = branch_writes(tf), branch_writes(ef)
    if diff := (tw ^ ew):
        for orig, cur, is_then in ((st.then_body, tw, True), (st.else_body, ew, False)):
            if keep := (diff - cur) & {aliases.get(v, v) for v in branch_writes(orig)}:
                re = fold_stmts(orig, dict(aliases), FoldScope(rest_live, True, frozenset(keep)))
                if is_then:
                    tf = re
                else:
                    ef = re
    upd = {"cond": rewrite_alias(st.cond, aliases), "then_body": tf, "else_body": ef}
    return st.model_copy(update=upd)


def fold_stmts(
    stmts: Sequence[si.ScheduleStmt],
    aliases: dict[str, str],
    scope: FoldScope = EMPTY_SCOPE,
) -> list[si.ScheduleStmt]:
    """Fold ConvertStmt aliases and promote RunStmt accumulators and carry writes."""
    out: list[si.ScheduleStmt] = []
    for idx, st in enumerate(stmts):
        rest = stmts[idx + 1 :]
        rest_live = scope.live_after | collect_idents(rest)
        match st:
            case si.ConvertStmt():
                arg = rewrite_alias(st.arg, aliases)
                name, is_mut = strip_mut(st.bind)
                if st.assign:
                    tgt = aliases.get(name, name)
                    if tgt == arg and tgt not in scope.keep_self:
                        continue
                    if (
                        IDENT_ONLY_RE.fullmatch(arg)
                        and arg not in rest_live
                        and promote_run(out, arg, tgt)
                    ):
                        continue
                    upd: dict[str, object] = {
                        "bind": tgt,
                        "from_map": st.to_map,
                        "transfer": "Noop",
                        "arg": arg,
                    }
                    out.append(st.model_copy(update=upd))
                    continue
                if not is_mut or is_invariant_mut(name, arg, rest, is_read=name in rest_live):
                    aliases[name] = arg
                    continue
                if IDENT_ONLY_RE.fullmatch(arg) and (
                    can_reuse_target(name, arg, rest, aliases, scope)
                    or (arg not in rest_live and promote_run(out, arg))
                ):
                    aliases[name] = arg
                    continue
                noop: dict[str, object] = {"from_map": st.to_map, "transfer": "Noop", "arg": arg}
                out.append(st.model_copy(update=noop))
            case si.RunStmt():
                name, _ = strip_mut(st.bind)
                upd = {
                    "state_expr": rewrite_alias(st.state_expr, aliases),
                    "args": [rewrite_alias(a, aliases) for a in st.args],
                }
                if st.assign:
                    upd["bind"] = aliases.get(name, name)
                else:
                    aliases.pop(name, None)
                out.append(st.model_copy(update=upd))
            case si.BeginStmt():
                b_args = [rewrite_alias(a, aliases) for a in st.args]
                out.append(st.model_copy(update={"args": b_args}))
                aliases.pop(strip_mut(st.bind)[0], None)
                aliases.pop(strip_mut(st.state_bind)[0], None)
            case si.ForStmt():
                child = dict(aliases)
                child.pop(st.var, None)
                body = fold_stmts(st.body, child, FoldScope(rest_live))
                f_upd = {"bound": rewrite_alias(st.bound, aliases), "body": body}
                out.append(st.model_copy(update=f_upd))
            case si.BranchStmt():
                out.append(fold_branch(st, aliases, rest_live))
            case unreachable:
                assert_never(unreachable)
    return out


def fold_opaque_dm_converts(spec: si.ScheduleIr) -> si.ScheduleIr:
    """Fold leaf-internal ConvertStmt aliases for opaque DM-staging leaf modules."""
    cur_stmts, cur_res = list(spec.stmts), spec.result
    for _ in range(MAX_FOLD_PASSES):
        aliases: dict[str, str] = {}
        live_res = frozenset(extract_root_idents(cur_res)) if cur_res else frozenset()
        new_stmts = fold_stmts(cur_stmts, aliases, FoldScope(live_res))
        new_res = rewrite_alias(cur_res, aliases) if cur_res else cur_res
        if new_stmts == cur_stmts and new_res == cur_res:
            break
        cur_stmts, cur_res = new_stmts, new_res
    return si.prune_unused_mappings(spec.model_copy(update={"stmts": cur_stmts, "result": cur_res}))
