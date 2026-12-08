"""Hierarchical branch-arm max aggregation for static RLIR audits."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from .program import Engine
from .rlir_guards import (
    bcast_factor as bcast_factor,
    detect_exclusive_groups as detect_exclusive_groups,
    is_prefix_command as is_prefix_command,
)

_ARM_RE = re.compile(r"(?:arm|case|branch)_?\d+")
F = TypeVar("F")


def is_branch_arm_token(token: str) -> bool:
    return token in ("then", "else") or bool(_ARM_RE.fullmatch(token))


@dataclass(slots=True)
class _Scope(Generic[F]):
    direct: dict[str, float] = field(default_factory=lambda: {e.value: 0.0 for e in Engine})
    walls: list[F] = field(default_factory=list)
    bcast1: list[F] = field(default_factory=list)
    branches: dict[str, dict[str, _Scope[F]]] = field(default_factory=dict)


def _fold(scope: _Scope[F]) -> tuple[dict[str, float], list[F], list[F]]:
    tot = dict(scope.direct)
    walls = list(scope.walls)
    bcast1 = list(scope.bcast1)
    for arms in scope.branches.values():
        folded = {arm: _fold(child) for arm, child in arms.items()}
        for eng in tot:
            tot[eng] += max(ft[eng] for ft, _, _ in folded.values())
        dom = max(
            folded.items(),
            key=lambda kv: (sum(kv[1][0].values()), 1 if kv[0] == "then" else 0, kv[0]),
        )[1]
        walls.extend(dom[1])
        bcast1.extend(dom[2])
    return tot, walls, bcast1


def aggregate_entries(
    entries: Sequence[tuple[str, Engine, float, F | None, F | None]],
    *,
    static_mode: bool,
    exclusive_groups: Sequence[Sequence[str]] = (),
) -> tuple[dict[str, float], list[F], list[F]]:
    """Aggregate RLIR audit entries using per-engine max on static sibling branch arms."""
    if static_mode:
        return aggregate_branch_max(entries, exclusive_groups=exclusive_groups)
    eng_tot = {e.value: 0.0 for e in Engine}
    walls: list[F] = []
    bcast1: list[F] = []
    for _, eng, us, wall, bcast in entries:
        eng_tot[eng.value] += us
        if wall is not None:
            walls.append(wall)
        if bcast is not None:
            bcast1.append(bcast)
    return eng_tot, walls, bcast1


def aggregate_branch_max(
    entries: Sequence[tuple[str, Engine, float, F | None, F | None]],
    *,
    exclusive_groups: Sequence[Sequence[str]] = (),
) -> tuple[dict[str, float], list[F], list[F]]:
    """Aggregate mutually exclusive RLIR sibling branch arms with per-engine max."""
    alias: dict[str, tuple[str, str]] = {}
    for gi, grp in enumerate(exclusive_groups):
        clean = [p[:-5] if p.endswith("/then") else p.rstrip("/") for p in grp]
        if len(clean) >= 2:
            for mi, member in enumerate(clean):
                alias.setdefault(member, (f"__excl_{gi}", f"m{mi}"))
    root: _Scope[F] = _Scope()
    for path, eng, us, wall, bcast in entries:
        parts = path.split("/")
        node = root
        start = 0
        for idx, tok in enumerate(parts):
            if is_branch_arm_token(tok):
                full_parent = "/".join(parts[:idx])
                if tok == "then" and full_parent in alias:
                    gkey, marm = alias[full_parent]
                    node = node.branches.setdefault(gkey, {}).setdefault(marm, _Scope())
                else:
                    key = "/".join(parts[start:idx])
                    node = node.branches.setdefault(key, {}).setdefault(tok, _Scope())
                start = idx + 1
        node.direct[eng.value] += us
        if wall is not None:
            node.walls.append(wall)
        if bcast is not None:
            node.bcast1.append(bcast)
    return _fold(root)
