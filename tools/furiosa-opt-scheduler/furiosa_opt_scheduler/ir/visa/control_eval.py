"""Launch-time evaluation of projected dynamic VISA `For` and `Branch` control bodies."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from ...result import Err, Ok, Result
from .control import (
    Binary,
    BindingError,
    Code,
    Const,
    Expr,
    Select,
    Var,
    Widen,
)

__all__ = ["eval_expr", "format_unbound"]


def format_unbound(error: BindingError, names: Mapping[int, str] | None = None) -> str:
    """Formats an unbound-variable `BindingError` with source tensor/origin names and CLI flag."""
    if not error.missing:
        return error.reason
    ids = sorted(error.missing)
    labels = [f"{v} ({names[v]})" if names and v in names else str(v) for v in ids]
    hints = " ".join(f"--scalar {v}=<value>" for v in ids)
    head = f"unbound var {labels[0]}" if len(ids) == 1 else f"unbound vars [{', '.join(labels)}]"
    return f"{head}; bind with {hints}"


BIN_OPS: dict[Code, Callable[[int, int], int]] = {
    "Add": lambda a, b: a + b,
    "Sub": lambda a, b: a - b,
    "Mul": lambda a, b: a * b,
    "Div": lambda a, b: int(a / b) if (a < 0) ^ (b < 0) else a // b,
    "Rem": lambda a, b: a - int(a / b) * b if (a < 0) ^ (b < 0) else a % b,
    "Lt": lambda a, b: int(a < b),
    "Le": lambda a, b: int(a <= b),
    "Gt": lambda a, b: int(a > b),
    "Ge": lambda a, b: int(a >= b),
    "Eq": lambda a, b: int(a == b),
    "Ne": lambda a, b: int(a != b),
}


def eval_expr(expr: Expr, env: Mapping[int, int]) -> Result[int, BindingError]:
    match expr:
        case Const(value=v):
            return Ok(v)
        case Var(id=vid):
            if vid in env:
                return Ok(env[vid])
            return Err(BindingError(vid, f"unbound var {vid}", frozenset({vid})))
        case Widen(value=inner):
            return eval_expr(inner, env)
        case Binary(code=code, left=l, right=r):
            if isinstance(lr := eval_expr(l, env), Err):
                if lr.error.missing and isinstance(other := eval_expr(r, env), Err):
                    missing = lr.error.missing | other.error.missing
                    return Err(
                        BindingError(lr.error.site, f"unbound vars {sorted(missing)}", missing)
                    )
                return lr
            if isinstance(rr := eval_expr(r, env), Err):
                return rr
            if code in ("Div", "Rem") and rr.value == 0:
                return Err(BindingError(-1, f"division by zero in {code}"))
            return Ok(BIN_OPS[code](lr.value, rr.value))
        case Select(test=t, yes=y, no=n):
            if isinstance(tr := eval_expr(t, env), Err):
                return tr
            return eval_expr(y if tr.value != 0 else n, env)
