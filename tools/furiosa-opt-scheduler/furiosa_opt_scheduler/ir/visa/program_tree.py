"""Typed `VisaProgram` statement tree and its resolution under a schedule choice assignment."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, replace

from ...result import Err, Ok, Result
from .. import work

__all__ = [
    "Phi", "ProgBranch", "ProgCmd", "ProgFor", "ProgStmt", "Roots", "VisaProgram",
    "resolve_program", "rooted", "rooted_phis",
]  # fmt: skip

Phi = tuple[int, int, int]
Roots = dict[int, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class ProgCmd:
    """One statement's work with the root tensors it reads, creates, and writes in place.

    `dm_bytes` is the DM its created tensor occupies, without lowering scratch.
    """

    stmt_id: int
    origin: str
    scopes: tuple[str, ...]
    items: tuple[work.Item, ...]
    uses: tuple[int, ...] = ()
    defs: tuple[int, ...] = ()
    mutates: tuple[int, ...] = ()
    dm_bytes: int = 0


@dataclass(frozen=True, slots=True)
class ProgFor:
    """A loop of exact `trips`; a phi `(lhs, init, carried)` binds `lhs` on entry and exit."""

    axis_var: int | None
    trips: int
    body: tuple[ProgStmt, ...]
    phis: tuple[Phi, ...] = ()


@dataclass(frozen=True, slots=True)
class ProgBranch:
    """Two exclusive arms; `choice` is `None` when a launch-time value decides."""

    choice: str | None
    cond_var: int | None
    then_body: tuple[ProgStmt, ...]
    else_body: tuple[ProgStmt, ...]
    phis: tuple[Phi, ...] = ()


ProgStmt = ProgCmd | ProgFor | ProgBranch


@dataclass(frozen=True, slots=True)
class VisaProgram:
    function: str
    chips: int
    choices: tuple[str, ...]
    body: tuple[ProgStmt, ...]


def rooted(roots: Roots, tensors: Iterable[int | None]) -> tuple[int, ...]:
    """Returns the distinct roots of `tensors`; a tensor without an entry is its own root."""
    return tuple(dict.fromkeys(r for v in tensors if v is not None for r in roots.get(v, (v,))))


def rooted_phis(roots: Roots, lhs: int, first: int, second: int) -> tuple[Phi, ...]:
    """Expands one phi over its operands' roots; triples sharing `lhs` bind their union."""
    a, b = rooted(roots, (first,)), rooted(roots, (second,))
    size = max(len(a), len(b))
    return tuple((lhs, a[min(i, len(a) - 1)], b[min(i, len(b) - 1)]) for i in range(size))


def resolve_program(
    prog: VisaProgram, picks: PyMapping[str, bool]
) -> Result[tuple[ProgStmt, ...], str]:
    """Replaces each choice branch by its picked arm (`True` is then), renaming merged tensors."""
    if missing := [name for name in prog.choices if name not in picks]:
        return Err(f"missing picks for choices {missing}")
    roots: Roots = {}

    def merge(phis: tuple[Phi, ...]) -> tuple[Phi, ...]:
        return tuple(dict.fromkeys(p for phi in phis for p in rooted_phis(roots, *phi)))

    def walk(stmts: tuple[ProgStmt, ...]) -> tuple[ProgStmt, ...]:
        out: list[ProgStmt] = []
        for st in stmts:
            match st:
                case ProgCmd(uses=uses, mutates=mutates):
                    out.append(
                        replace(st, uses=rooted(roots, uses), mutates=rooted(roots, mutates))
                    )
                case ProgFor(body=body, phis=phis):
                    out.append(replace(st, body=walk(body), phis=merge(phis)))
                case ProgBranch(choice=choice, then_body=yes, else_body=no, phis=phis):
                    if choice is None:
                        arms = walk(yes), walk(no)
                        out.append(ProgBranch(None, st.cond_var, *arms, merge(phis)))
                        continue
                    out.extend(walk(yes if picks[choice] else no))
                    side = 1 if picks[choice] else 2
                    for lhs in dict.fromkeys(p[0] for p in phis):
                        roots[lhs] = rooted(roots, (p[side] for p in phis if p[0] == lhs))
        return tuple(out)

    return Ok(walk(prog.body))
