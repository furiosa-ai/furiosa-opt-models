"""Declarative per-op and loop-variable bindings for ScheduleIr."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from . import schedule_ir as si
from .convert_fold import fold_opaque_dm_converts as fold_opaque_dm_converts, rewrite_alias
from .schedule_verify import collect_idents, strip_mut


@dataclass(frozen=True, slots=True)
class OpBinding:
    """Declarative per-op path, args, result-bind, and mutable state overrides."""

    extra_args: Sequence[str] = ()
    state_expr: str | None = None
    begin_args: Sequence[str] | None = None
    path_override: str | None = None
    arg_overrides: Sequence[str] | None = None
    bind_result: str | None = None


@dataclass(slots=True)
class BindState:
    bindings: Mapping[str, OpBinding]
    loop_vars: Mapping[str, str]
    prepend_begins: Mapping[str, Sequence[si.BeginStmt]]
    renames: dict[str, str]
    mutable: set[str]


def normalize_path(raw: str) -> str:
    p = raw.strip()
    return p.removeprefix("model.") if p.startswith("model.") else p


def merge_args(base: Sequence[str], extra: Sequence[str]) -> list[str]:
    out, seen = list(base), set(base)
    for arg in extra:
        if arg and arg not in seen:
            seen.add(arg)
            out.append(arg)
    return out


def bind_stmts(stmts: Sequence[si.ScheduleStmt], ctx: BindState) -> list[si.ScheduleStmt]:
    """Recursively apply path, arg, result-bind, state, and loop-var overrides."""
    default_b = ctx.bindings.get("*")
    out: list[si.ScheduleStmt] = []
    for st in stmts:
        match st:
            case si.RunStmt():
                spec_b = ctx.bindings.get(st.path)
                new_path = (
                    normalize_path(spec_b.path_override)
                    if (spec_b is not None and spec_b.path_override is not None)
                    else st.path
                )
                prep = ctx.prepend_begins.get(st.path) or (
                    ctx.prepend_begins.get(new_path, ()) if new_path != st.path else ()
                )
                for bg in prep:
                    b_args = [rewrite_alias(a, ctx.renames) for a in bg.args]
                    for raw_b in (bg.bind, bg.state_bind):
                        bn, bm = strip_mut(raw_b)
                        ctx.renames.pop(bn, None)
                        (ctx.mutable.add if bm else ctx.mutable.discard)(bn)
                    out.append(
                        bg.model_copy(update={"path": normalize_path(bg.path), "args": b_args})
                    )
                base_args = (
                    list(spec_b.arg_overrides)
                    if (spec_b is not None and spec_b.arg_overrides is not None)
                    else [rewrite_alias(a, ctx.renames) for a in st.args]
                )
                extra = [
                    *(spec_b.extra_args if spec_b is not None else ()),
                    *(default_b.extra_args if default_b is not None else ()),
                ]
                new_args = merge_args(base_args, extra) if extra else base_args
                new_state = (
                    spec_b.state_expr
                    if (spec_b is not None and spec_b.state_expr is not None)
                    else (
                        default_b.state_expr
                        if (default_b is not None and default_b.state_expr is not None)
                        else rewrite_alias(st.state_expr, ctx.renames)
                    )
                )
                old_nm, old_mut = strip_mut(st.bind)
                if spec_b is not None and spec_b.bind_result is not None:
                    b_nm, b_mut = strip_mut(spec_b.bind_result.strip())
                    if b_mut:
                        new_bind, new_assign = f"mut {b_nm}", None
                        ctx.mutable.add(b_nm)
                    elif st.assign or b_nm in ctx.mutable:
                        new_bind, new_assign = b_nm, True
                    else:
                        new_bind, new_assign = b_nm, None
                        ctx.mutable.discard(b_nm)
                    if not st.assign and old_nm != b_nm:
                        ctx.renames[old_nm] = b_nm
                elif st.assign:
                    new_bind, new_assign = ctx.renames.get(old_nm, old_nm), True
                else:
                    new_bind, new_assign = st.bind, None
                    ctx.renames.pop(old_nm, None)
                    (ctx.mutable.add if old_mut else ctx.mutable.discard)(old_nm)
                upd = {
                    "path": new_path,
                    "args": new_args,
                    "state_expr": new_state,
                    "bind": new_bind,
                    "assign": new_assign,
                }
                out.append(st.model_copy(update=upd))
            case si.BeginStmt():
                spec_b = ctx.bindings.get(st.path)
                new_path = (
                    normalize_path(spec_b.path_override)
                    if (spec_b is not None and spec_b.path_override is not None)
                    else st.path
                )
                b_extra = (
                    spec_b.begin_args
                    if (spec_b is not None and spec_b.begin_args is not None)
                    else (default_b.begin_args if default_b is not None else None)
                )
                base_args = [rewrite_alias(a, ctx.renames) for a in st.args]
                new_args = merge_args(base_args, b_extra) if b_extra else base_args
                for raw_b in (st.bind, st.state_bind):
                    bn, bm = strip_mut(raw_b)
                    ctx.renames.pop(bn, None)
                    (ctx.mutable.add if bm else ctx.mutable.discard)(bn)
                out.append(st.model_copy(update={"path": new_path, "args": new_args}))
            case si.ConvertStmt():
                new_arg = rewrite_alias(st.arg, ctx.renames)
                old_nm, old_mut = strip_mut(st.bind)
                if st.assign:
                    new_bind = ctx.renames.get(old_nm, old_nm)
                else:
                    new_bind = st.bind
                    ctx.renames.pop(old_nm, None)
                    (ctx.mutable.add if old_mut else ctx.mutable.discard)(old_nm)
                out.append(st.model_copy(update={"bind": new_bind, "arg": new_arg}))
            case si.ForStmt():
                new_bound = rewrite_alias(st.bound, ctx.renames)
                bare = st.var.lstrip("_")
                lv = ctx.loop_vars.get(st.var) or ctx.loop_vars.get(bare) or ctx.loop_vars.get("*")
                child = BindState(
                    ctx.bindings,
                    ctx.loop_vars,
                    ctx.prepend_begins,
                    dict(ctx.renames),
                    set(ctx.mutable),
                )
                if lv is not None:
                    new_var = si.sanitize_ident(lv, "layer")
                    if new_var != st.var:
                        child.renames[st.var] = new_var
                    child.mutable.discard(new_var)
                    new_body = bind_stmts(st.body, child)
                else:
                    child.mutable.discard(st.var)
                    new_body = bind_stmts(st.body, child)
                    new_var = (
                        bare
                        if (st.var.startswith("_") and bare and bare in collect_idents(new_body))
                        else st.var
                    )
                out.append(
                    st.model_copy(update={"var": new_var, "bound": new_bound, "body": new_body})
                )
            case si.BranchStmt():
                new_cond = rewrite_alias(st.cond, ctx.renames)
                t_ctx = BindState(
                    ctx.bindings,
                    ctx.loop_vars,
                    ctx.prepend_begins,
                    dict(ctx.renames),
                    set(ctx.mutable),
                )
                e_ctx = BindState(
                    ctx.bindings,
                    ctx.loop_vars,
                    ctx.prepend_begins,
                    dict(ctx.renames),
                    set(ctx.mutable),
                )
                out.append(
                    st.model_copy(
                        update={
                            "cond": new_cond,
                            "then_body": bind_stmts(st.then_body, t_ctx),
                            "else_body": bind_stmts(st.else_body, e_ctx),
                        }
                    )
                )
            case unreachable:
                assert_never(unreachable)
    return out


def apply_op_bindings(
    stmts: Sequence[si.ScheduleStmt], bindings: Mapping[str, OpBinding]
) -> list[si.ScheduleStmt]:
    """Recursively attach per-op overrides across ScheduleIr statements."""
    if not bindings:
        return list(stmts)
    return bind_stmts(stmts, BindState(bindings, {}, {}, {}, {"device", "state"}))


def bind_schedule(
    spec: si.ScheduleIr,
    bindings: Mapping[str, OpBinding],
    loop_vars: Mapping[str, str] | None = None,
    prepend_begins: Mapping[str, Sequence[si.BeginStmt]] | None = None,
) -> si.ScheduleIr:
    """Apply per-op, loop-var, and prepend-begin bindings across ScheduleIr statements."""
    lvs, pbs = loop_vars or {}, prepend_begins or {}
    if not bindings and not lvs and not pbs:
        return spec
    muts = {"device", "state"} | {
        strip_mut(p.name)[0] for p in spec.params if p.name.startswith("mut ")
    }
    ctx = BindState(bindings, lvs, pbs, {}, muts)
    new_stmts = bind_stmts(spec.stmts, ctx)
    new_res = rewrite_alias(spec.result, ctx.renames) if spec.result else spec.result
    return spec.model_copy(update={"stmts": new_stmts, "result": new_res})
