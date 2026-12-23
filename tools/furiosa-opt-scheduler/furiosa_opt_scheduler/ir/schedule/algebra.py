"""Generic `Stmt` traversal, fold (catamorphism), and monadic rewrite algebra."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TypeVar

from ...result import Err, Ok, Result
from .ir import Branch, Empty, Fold, Op, Stmt

__all__ = [
    "fold_stmts",
    "iter_folds",
    "iter_ops",
    "iter_stmts",
    "map_children",
    "rewrite_stmts",
    "rewrite_stmts_ctx",
    "rewrite_stmts_result",
    "visit_stmts_ctx",
]

A = TypeVar("A")
C = TypeVar("C")
E = TypeVar("E")


def iter_stmts(stmts: tuple[Stmt, ...]) -> Iterator[Stmt]:
    """Yields every `Stmt` in pre-order across nested `Fold` and `Branch` blocks."""
    for st in stmts:
        yield st
        match st:
            case Fold(body=body):
                yield from iter_stmts(body)
            case Branch(then_body=tb, else_body=eb):
                yield from iter_stmts(tb)
                yield from iter_stmts(eb)
            case Empty() | Op():
                pass


def iter_ops(stmts: tuple[Stmt, ...]) -> Iterator[Op]:
    """Yields every `Op` leaf in pre-order across `stmts`."""
    for st in iter_stmts(stmts):
        if isinstance(st, Op):
            yield st


def iter_folds(stmts: tuple[Stmt, ...]) -> Iterator[Fold]:
    """Yields every `Fold` loop in pre-order across `stmts`."""
    for st in iter_stmts(stmts):
        if isinstance(st, Fold):
            yield st


def fold_stmts(stmts: tuple[Stmt, ...], init: A, step: Callable[[A, Stmt], A]) -> A:
    """Pre-order left fold (catamorphism) over every `Stmt` reachable from `stmts`."""
    acc = init
    for st in iter_stmts(stmts):
        acc = step(acc, st)
    return acc


def map_children(stmt: Stmt, fn: Callable[[tuple[Stmt, ...]], tuple[Stmt, ...]]) -> Stmt:
    """Applies `fn` to each child statement block of `stmt` (`Fold` / `Branch`)."""
    match stmt:
        case Fold(body=body):
            return stmt.model_copy(update={"body": fn(body)})
        case Branch(then_body=tb, else_body=eb):
            return stmt.model_copy(update={"then_body": fn(tb), "else_body": fn(eb)})
        case Empty() | Op():
            return stmt


def rewrite_stmts(
    stmts: tuple[Stmt, ...], rule: Callable[[Stmt], tuple[Stmt, ...] | None]
) -> tuple[Stmt, ...]:
    """Top-down splicing rewriter: splices `rule(st)` when non-`None`, else descends."""
    out: list[Stmt] = []
    for st in stmts:
        if (rep := rule(st)) is not None:
            out.extend(rep)
        else:
            out.append(map_children(st, lambda blk: rewrite_stmts(blk, rule)))
    return tuple(out)


def rewrite_stmts_result(
    stmts: tuple[Stmt, ...], rule: Callable[[Stmt], Result[tuple[Stmt, ...] | None, E]]
) -> Result[tuple[Stmt, ...], E]:
    """Monadic `Result` top-down splicing rewriter short-circuiting on first `Err`."""
    out: list[Stmt] = []
    for st in stmts:
        match rule(st):
            case Err() as err:
                return err
            case Ok(rep):
                if rep is not None:
                    out.extend(rep)
                    continue
                match st:
                    case Fold(body=body):
                        match rewrite_stmts_result(body, rule):
                            case Err() as err:
                                return err
                            case Ok(nb):
                                out.append(st.model_copy(update={"body": nb}))
                    case Branch(then_body=tb, else_body=eb):
                        match rewrite_stmts_result(tb, rule):
                            case Err() as err:
                                return err
                            case Ok(ntb):
                                match rewrite_stmts_result(eb, rule):
                                    case Err() as err:
                                        return err
                                    case Ok(neb):
                                        out.append(
                                            st.model_copy(
                                                update={"then_body": ntb, "else_body": neb}
                                            )
                                        )
                    case Empty() | Op():
                        out.append(st)
    return Ok(tuple(out))


def rewrite_stmts_ctx(
    stmts: tuple[Stmt, ...],
    ctx: C,
    rule: Callable[[Stmt, C], tuple[tuple[Stmt, ...] | None, C]],
) -> tuple[Stmt, ...]:
    """Top-down context-threading rewriter passing `next_ctx` into child blocks."""
    out: list[Stmt] = []
    for st in stmts:
        rep, child_ctx = rule(st, ctx)
        if rep is not None:
            out.extend(rep)
        else:
            out.append(map_children(st, lambda blk, c=child_ctx: rewrite_stmts_ctx(blk, c, rule)))
    return tuple(out)


def visit_stmts_ctx(stmts: tuple[Stmt, ...], ctx: C, enter: Callable[[Stmt, C], C]) -> None:
    """Top-down context-threading visitor calling `enter(st, ctx)` before descending."""
    for st in stmts:
        child_ctx = enter(st, ctx)
        match st:
            case Fold(body=body):
                visit_stmts_ctx(body, child_ctx, enter)
            case Branch(then_body=tb, else_body=eb):
                visit_stmts_ctx(tb, child_ctx, enter)
                visit_stmts_ctx(eb, child_ctx, enter)
            case Empty() | Op():
                pass
