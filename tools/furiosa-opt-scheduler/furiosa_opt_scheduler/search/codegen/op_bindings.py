"""Declarative per-op bindings and opaque-DM ConvertStmt folding for ScheduleIr."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, assert_never

from . import schedule_ir as si
from .schedule_verify import strip_mut

IDENT_ONLY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
IDENT_OR_REF_RE: Final[re.Pattern[str]] = re.compile(r"&?[A-Za-z_][A-Za-z0-9_]*\b")


@dataclass(frozen=True, slots=True)
class OpBinding:
    """Declarative per-op auxiliary arguments and mutable state expression override."""

    extra_args: Sequence[str] = ()
    state_expr: str | None = None
    begin_args: Sequence[str] | None = None


def merge_args(base: Sequence[str], extra: Sequence[str]) -> list[str]:
    out, seen = list(base), set(base)
    for arg in extra:
        if arg and arg not in seen:
            seen.add(arg)
            out.append(arg)
    return out


def apply_op_bindings(
    stmts: Sequence[si.ScheduleStmt], bindings: Mapping[str, OpBinding]
) -> list[si.ScheduleStmt]:
    """Recursively attach auxiliary args and &mut state_expr bindings across ScheduleIr."""
    if not bindings:
        return list(stmts)
    default_b = bindings.get("*")
    out: list[si.ScheduleStmt] = []
    for st in stmts:
        match st:
            case si.RunStmt():
                spec_b = bindings.get(st.path)
                extra = [
                    *(spec_b.extra_args if spec_b is not None else ()),
                    *(default_b.extra_args if default_b is not None else ()),
                ]
                new_args = merge_args(st.args, extra) if extra else st.args
                new_state = (
                    spec_b.state_expr
                    if (spec_b is not None and spec_b.state_expr is not None)
                    else (
                        default_b.state_expr
                        if (default_b is not None and default_b.state_expr is not None)
                        else st.state_expr
                    )
                )
                if new_args != st.args or new_state != st.state_expr:
                    out.append(st.model_copy(update={"args": new_args, "state_expr": new_state}))
                else:
                    out.append(st)
            case si.BeginStmt():
                spec_b = bindings.get(st.path)
                b_extra = (
                    spec_b.begin_args
                    if (spec_b is not None and spec_b.begin_args is not None)
                    else (default_b.begin_args if default_b is not None else None)
                )
                out.append(
                    st.model_copy(update={"args": merge_args(st.args, b_extra)}) if b_extra else st
                )
            case si.ConvertStmt():
                out.append(st)
            case si.ForStmt():
                out.append(st.model_copy(update={"body": apply_op_bindings(st.body, bindings)}))
            case si.BranchStmt():
                out.append(
                    st.model_copy(
                        update={
                            "then_body": apply_op_bindings(st.then_body, bindings),
                            "else_body": apply_op_bindings(st.else_body, bindings),
                        }
                    )
                )
            case unreachable:
                assert_never(unreachable)
    return out


def rewrite_alias(expr: str, aliases: Mapping[str, str]) -> str:
    """Substitute folded ConvertStmt bindings while collapsing duplicate leading `&`."""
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
        if has_ref:
            return rep if rep.startswith("&") else f"&{rep}"
        return rep

    return IDENT_OR_REF_RE.sub(sub_one, expr)


def fold_stmts(stmts: Sequence[si.ScheduleStmt], aliases: dict[str, str]) -> list[si.ScheduleStmt]:
    """Fold non-mut ConvertStmt aliases and promote RunStmt accumulators in-place."""
    out: list[si.ScheduleStmt] = []
    for st in stmts:
        match st:
            case si.ConvertStmt():
                arg = rewrite_alias(st.arg, aliases)
                name, is_mut = strip_mut(st.bind)
                if st.assign:
                    tgt = aliases.get(name, name)
                    out.append(
                        st.model_copy(
                            update={
                                "bind": tgt,
                                "from_map": st.to_map,
                                "transfer": "Noop",
                                "arg": arg,
                            }
                        )
                    )
                    continue
                if not is_mut:
                    aliases[name] = arg
                    continue
                promoted = False
                if IDENT_ONLY_RE.fullmatch(arg):
                    for idx in range(len(out) - 1, -1, -1):
                        prev = out[idx]
                        if isinstance(prev, si.RunStmt) and not prev.assign:
                            p_nm, p_mut = strip_mut(prev.bind)
                            if p_nm == arg:
                                if not p_mut:
                                    out[idx] = prev.model_copy(update={"bind": f"mut {p_nm}"})
                                aliases[name] = arg
                                promoted = True
                                break
                if not promoted:
                    out.append(
                        st.model_copy(
                            update={"from_map": st.to_map, "transfer": "Noop", "arg": arg}
                        )
                    )
            case si.RunStmt():
                name, _ = strip_mut(st.bind)
                upd: dict[str, object] = {
                    "state_expr": rewrite_alias(st.state_expr, aliases),
                    "args": [rewrite_alias(a, aliases) for a in st.args],
                }
                if st.assign:
                    upd["bind"] = aliases.get(name, name)
                else:
                    aliases.pop(name, None)
                out.append(st.model_copy(update=upd))
            case si.BeginStmt():
                out.append(
                    st.model_copy(update={"args": [rewrite_alias(a, aliases) for a in st.args]})
                )
                aliases.pop(strip_mut(st.bind)[0], None)
                aliases.pop(strip_mut(st.state_bind)[0], None)
            case si.ForStmt():
                body = fold_stmts(st.body, dict(aliases))
                out.append(
                    st.model_copy(update={"bound": rewrite_alias(st.bound, aliases), "body": body})
                )
            case si.BranchStmt():
                out.append(
                    st.model_copy(
                        update={
                            "cond": rewrite_alias(st.cond, aliases),
                            "then_body": fold_stmts(st.then_body, dict(aliases)),
                            "else_body": fold_stmts(st.else_body, dict(aliases)),
                        }
                    )
                )
            case unreachable:
                assert_never(unreachable)
    return out


def fold_opaque_dm_converts(spec: si.ScheduleIr) -> si.ScheduleIr:
    """Fold leaf-internal ConvertStmt aliases for opaque DM-staging leaf modules."""
    aliases: dict[str, str] = {}
    new_stmts = fold_stmts(spec.stmts, aliases)
    new_res = rewrite_alias(spec.result, aliases) if spec.result else spec.result
    return si.prune_unused_mappings(spec.model_copy(update={"stmts": new_stmts, "result": new_res}))
