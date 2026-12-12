"""Declarative per-op argument and &mut state expression binding for ScheduleIr."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from . import schedule_ir as si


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
