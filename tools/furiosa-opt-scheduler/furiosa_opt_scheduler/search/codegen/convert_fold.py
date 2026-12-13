"""Opaque-DM ConvertStmt alias folding and in-place accumulator/carry promotion."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Final, assert_never

from . import schedule_ir as si
from .schedule_verify import collect_idents, extract_root_idents, strip_mut

IDENT_ONLY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
IDENT_OR_REF_RE: Final[re.Pattern[str]] = re.compile(r"&?[A-Za-z_][A-Za-z0-9_]*\b")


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


def fold_stmts(
    stmts: Sequence[si.ScheduleStmt],
    aliases: dict[str, str],
    live_after: frozenset[str] = frozenset(),
) -> list[si.ScheduleStmt]:
    """Fold ConvertStmt aliases and promote RunStmt accumulators and carry writes."""
    out: list[si.ScheduleStmt] = []
    for idx, st in enumerate(stmts):
        match st:
            case si.ConvertStmt():
                arg = rewrite_alias(st.arg, aliases)
                name, is_mut = strip_mut(st.bind)
                if st.assign:
                    tgt = aliases.get(name, name)
                    if tgt == arg:
                        continue
                    if (
                        IDENT_ONLY_RE.fullmatch(arg)
                        and out
                        and isinstance(prev := out[-1], si.RunStmt)
                        and not prev.assign
                        and strip_mut(prev.bind)[0] == arg
                        and arg not in live_after
                        and arg not in collect_idents(stmts[idx + 1 :])
                    ):
                        out[-1] = prev.model_copy(update={"bind": tgt, "assign": True})
                        continue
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
                    for back in range(len(out) - 1, -1, -1):
                        prev = out[back]
                        if isinstance(prev, si.RunStmt) and not prev.assign:
                            p_nm, p_mut = strip_mut(prev.bind)
                            if p_nm == arg:
                                if not p_mut:
                                    out[back] = prev.model_copy(update={"bind": f"mut {p_nm}"})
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
    live_res = frozenset(extract_root_idents(spec.result)) if spec.result else frozenset()
    new_stmts = fold_stmts(spec.stmts, aliases, live_res)
    new_res = rewrite_alias(spec.result, aliases) if spec.result else spec.result
    return si.prune_unused_mappings(spec.model_copy(update={"stmts": new_stmts, "result": new_res}))
