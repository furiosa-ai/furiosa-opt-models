"""Launch-time evaluation of projected dynamic VISA `For` and `Branch` control bodies."""

from __future__ import annotations

from collections.abc import Callable

from ...result import Err, Ok, Result
from .. import work
from .control import (
    Binary,
    BindingError,
    Body,
    Branch,
    Code,
    Const,
    Expr,
    Launch,
    Loop,
    PrefixScale,
    Read,
    Select,
    Var,
    Widen,
)

__all__ = ["eval_body"]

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


def eval_body(
    body: Body, launch: Launch, digest: str = ""
) -> Result[tuple[work.Item, ...], BindingError]:
    """Evaluates dynamic VISA control `body` against `launch`, returning executed `work.Item`s."""
    if launch.digest and digest and launch.digest != digest:
        return Err(BindingError(-1, f"launch digest mismatch: {launch.digest} != {digest}"))
    tables: dict[int, tuple[int, ...]] = {}
    for inp in launch.inputs:
        if inp.tensor in tables:
            return Err(BindingError(inp.tensor, f"duplicate launch tensor {inp.tensor}"))
        tables[inp.tensor] = inp.words

    def eval_expr(expr: Expr, env: dict[int, int]) -> Result[int, BindingError]:
        match expr:
            case Const(value=v):
                return Ok(v)
            case Var(id=vid):
                return Ok(env[vid]) if vid in env else Err(BindingError(vid, f"unbound var {vid}"))
            case Widen(value=inner):
                return eval_expr(inner, env)
            case Binary(code=code, left=l, right=r):
                if isinstance(lr := eval_expr(l, env), Err):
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

    items: list[work.Item] = []

    def run(nodes: Body, env: dict[int, int]) -> Result[None, BindingError]:
        local = dict(env)
        for node in nodes:
            match node:
                case Read(var=v, tensor=tid, index=idx, limit=lim):
                    if isinstance(ir := eval_expr(idx, local), Err):
                        return ir
                    if (words := tables.get(tid)) is None:
                        return Err(BindingError(tid, f"missing launch tensor {tid}"))
                    pos = ir.value
                    if pos < 0 or pos >= len(words):
                        return Err(BindingError(tid, f"index {pos} out of bounds for {tid}"))
                    val = words[pos]
                    if val < 0 or val > lim:
                        return Err(BindingError(tid, f"value {val} outside [0, {lim}]"))
                    local[v] = val
                case Loop(var=v, begin=lo, end=hi, extent=ext, body=inner):
                    if ext is None:
                        trips = max(0, hi - lo)
                    else:
                        if isinstance(er := eval_expr(ext, local), Err):
                            return er
                        trips = er.value
                        if trips < 0 or trips > max(0, hi - lo):
                            return Err(BindingError(v, f"loop extent {trips} > {hi - lo}"))
                    for it in range(lo, lo + trips):
                        local[v] = it
                        if isinstance(rr := run(inner, local), Err):
                            return rr
                case Branch(test=t, yes=y, no=n):
                    if isinstance(tr := eval_expr(t, local), Err):
                        return tr
                    if isinstance(rr := run(y if tr.value != 0 else n, local), Err):
                        return rr
                case PrefixScale(
                    item=it, tensor=tid, row=row_e, count=cnt, sparse_cap=cap, offset=off_e
                ):
                    if (words := tables.get(tid)) is None:
                        items.append(it)
                    else:
                        if isinstance(rr := eval_expr(row_e, local), Err):
                            return rr
                        if isinstance(or_ := eval_expr(off_e, local), Err):
                            return or_
                        base = rr.value * cnt
                        if base < 0 or base + cnt > len(words):
                            return Err(BindingError(tid, f"prefix slice [{base}:{base + cnt}] oob"))
                        active = sum(
                            min(cap, max(0, words[base + i] - or_.value)) for i in range(cnt)
                        )
                        if active > 0:
                            full = max(1, cnt * cap)
                            items.append(it.scale(active / full) if active < full else it)
                case _:
                    items.append(node)
        return Ok(None)

    res = run(body, {})
    return Err(res.error) if isinstance(res, Err) else Ok(tuple(items))
