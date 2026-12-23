"""VISA SSA buffer definition records and live-interval tracker across loops and branches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ..work import Allocation, MemorySpace
from .arms import MAX_JOIN_PATHS, JoinPath
from .liveness import AltOrigin, ArmBacking, DmLive, JoinArms

__all__ = ["BufferDef", "LiveTracker"]


@dataclass(frozen=True, slots=True)
class BufferDef:
    """Recorded definition site, static size, and alternate arm origins of one SSA buffer."""

    origin: str
    allocated: int
    live: int
    def_stmt: int
    axes: tuple[str, ...]
    alt_origins: tuple[AltOrigin, ...] = ()
    join_arms: JoinArms | None = None
    slice_allocated: int = 0


@dataclass(slots=True)
class LiveTracker:
    """Tracks SSA on-chip allocations, view aliases, and def-use intervals during VISA walk."""

    aliases: dict[int, tuple[int, ...]] = field(default_factory=dict)
    defs: dict[int, BufferDef] = field(default_factory=dict)
    last_use: dict[int, int] = field(default_factory=dict)
    uses: dict[int, set[str]] = field(default_factory=dict)
    caps: dict[int, int] = field(default_factory=dict)
    phi_cache: dict[tuple[int, tuple[int, ...], tuple[int, ...]], int] = field(default_factory=dict)
    space: MemorySpace = MemorySpace.DM

    def clone(self) -> LiveTracker:
        """Returns a shallow copy for walking one mutually exclusive branch arm."""
        return LiveTracker(
            dict(self.aliases), dict(self.defs), dict(self.last_use),
            {k: set(v) for k, v in self.uses.items()}, dict(self.caps),
            space=self.space,
        )  # fmt: skip

    def roots(self, var: int) -> tuple[int, ...]:
        seen, out, stack = set[int](), list[int](), [var]
        while stack:
            if (cur := stack.pop()) in seen:
                continue
            seen.add(cur)
            if cur in self.defs:
                out.append(cur)
            if (nxt := self.aliases.get(cur)) is not None:
                stack.extend(reversed(nxt))
            elif cur not in self.defs:
                out.append(cur)
        return tuple(out)

    def join_phi(
        self,
        lhs: int,
        arm_roots: tuple[tuple[int, ...], tuple[int, ...]],
        pre_defs: frozenset[int],
        join_idx: int,
    ) -> bool:
        """Defines post-join DM liveness for branch `phi.lhs` with path-exact root dedup."""
        t_rs, e_rs = arm_roots
        key = (join_idx, t_rs, e_rs)
        if (existing := self.phi_cache.get(key)) is not None:
            self.aliases[lhs] = (existing,)
            return False
        if t_rs == e_rs:
            self.aliases[lhs] = t_rs
            return False
        merged = tuple(dict.fromkeys((*t_rs, *e_rs)))
        live_roots = [r for r in merged if r in self.defs]
        if not live_roots:
            self.aliases[lhs] = merged
            return False
        arm = [r for r in live_roots if r not in pre_defs]
        by_key: dict[tuple[str, tuple[str, ...]], AltOrigin] = {}
        for r in live_roots:
            b = self.defs[r]
            cands = (
                AltOrigin(b.origin, b.allocated, b.live, b.axes, b.slice_allocated),
                *b.alt_origins,
            )
            for cand in cands:
                k = (cand.origin, cand.axes)
                prev = by_key.get(k)
                if prev is None or (cand.allocated, cand.live) > (prev.allocated, prev.live):
                    by_key[k] = cand
        primary = max(by_key.values(), key=lambda b: (b.allocated, b.live, b.origin, b.axes))
        alts = tuple(v for v in by_key.values() if v != primary)

        def arm_paths(rs: tuple[int, ...], side: int) -> tuple[JoinPath, ...]:
            arm_set = [r for r in dict.fromkeys(rs) if r in self.defs]
            subsumed: set[int] = set()
            stack = [r for r in arm_set if self.defs[r].join_arms is not None]
            while stack:
                if (ja_sub := self.defs[stack.pop()].join_arms) is None:
                    continue
                for root in ja_sub.all_roots():
                    if root not in subsumed:
                        subsumed.add(root)
                        if root in self.defs and self.defs[root].join_arms is not None:
                            stack.append(root)
            base_ch, paths = ((join_idx, side),), (JoinPath(((join_idx, side),), ()),)
            for r in arm_set:
                if r in subsumed:
                    continue
                b = self.defs[r]
                if b.join_arms is not None:
                    paths = JoinArms.merge_paths(paths, b.join_arms.paths, base_ch)
                else:
                    cands = (
                        AltOrigin(b.origin, b.allocated, b.live, b.axes, b.slice_allocated),
                        *b.alt_origins,
                    )
                    plain = tuple(
                        ArmBacking(r, c.origin, c.allocated, c.live, c.axes, c.slice_allocated)
                        for c in cands
                    )
                    paths = tuple(JoinPath(jp.choices, (*jp.backings, *plain)) for jp in paths)
            return paths

        t_paths, e_paths = arm_paths(t_rs, 0), arm_paths(e_rs, 1)
        if len(t_paths) + len(e_paths) > MAX_JOIN_PATHS:
            t_all = tuple(dict.fromkeys(ab for jp in t_paths for ab in jp.backings))
            e_all = tuple(dict.fromkeys(ab for jp in e_paths for ab in jp.backings))
            all_paths = (JoinPath(((join_idx, 0),), t_all), JoinPath(((join_idx, 1),), e_all))
        else:
            all_paths = (*t_paths, *e_paths)
        ja = JoinArms(join_idx, all_paths)
        cap = join_idx - 1
        for r in arm:
            self.caps[r] = cap if r not in self.caps else min(self.caps[r], cap)
            self.last_use[r] = min(self.last_use[r], self.caps[r])
        if arm:
            self.aliases[lhs] = tuple(arm)
        self.defs[lhs] = BufferDef(
            primary.origin, primary.allocated, primary.live, join_idx, primary.axes, alts, ja,
            primary.slice_allocated,
        )  # fmt: skip
        self.last_use[lhs], self.uses[lhs] = join_idx, set()
        self.phi_cache[key] = lhs
        return True

    def alias(self, dst: int, src: int) -> None:
        self.aliases[dst] = self.roots(src)

    def define(self, var: int, alloc: Allocation, stmt_idx: int) -> None:
        if alloc.memory is self.space:
            self.defs[var] = BufferDef(
                alloc.origin, alloc.allocated, alloc.live, stmt_idx, alloc.axes,
                slice_allocated=alloc.slice_allocated,
            )  # fmt: skip
            self.last_use[var], self.uses[var] = stmt_idx, set()

    def use(self, var: int | None, stmt_idx: int, origin: str) -> None:
        for rv in () if var is None else self.roots(var):
            if rv in self.defs:
                eff = min(stmt_idx, self.caps[rv]) if rv in self.caps else stmt_idx
                self.last_use[rv] = max(self.last_use[rv], eff)
                self.uses[rv].add(origin)

    def handoff_phi(
        self, lhs: int | None, rhs1: int | None, rhs2: int | None, start_idx: int
    ) -> int | None:
        """Transfers post-loop `phi.lhs` ownership to `phi.rhs2` when freshly defined in-loop."""
        if rhs1 is None or rhs2 is None:
            return None
        r1s, r2s = self.roots(rhs1), self.roots(rhs2)
        if len(r1s) != 1 or not r2s or r1s == r2s or (b1 := self.defs.get(r1s[0])) is None:
            return None
        if b1.def_stmt >= start_idx or not all(
            (b2 := self.defs.get(r)) is not None and b2.def_stmt >= start_idx for r in r2s
        ):
            return None
        if lhs is not None:
            self.aliases[lhs] = r2s
        return r1s[0]

    def extend_loop(
        self, start_idx: int, end_idx: int, exclude: frozenset[int] = frozenset()
    ) -> None:
        """Extends outer allocations used inside `[start_idx, end_idx]` across the whole loop."""
        for var, buf in self.defs.items():
            if var not in exclude and buf.def_stmt < start_idx <= self.last_use[var] < end_idx:
                eff = min(end_idx, self.caps[var]) if var in self.caps else end_idx
                self.last_use[var] = max(self.last_use[var], eff)

    def merge_branch(
        self, then_t: LiveTracker, else_t: LiveTracker, bounds: tuple[int, int, int],
        phis: Sequence[tuple[int | None, int | None, int | None]], fn_name: str,
    ) -> bool:  # fmt: skip
        """Merges mutually exclusive branch-arm trackers and joins their branch phis."""
        start_idx, then_end, join_idx = bounds
        pre_defs, pre_aliases = frozenset(self.defs), frozenset(self.aliases)
        for var in pre_defs:
            self.last_use[var] = max(then_t.last_use[var], else_t.last_use[var])
            self.uses[var] = then_t.uses[var] | else_t.uses[var]
        then_cap = then_end - 1 if join_idx > then_end else None

        def merge_arm(arm: LiveTracker, cap: int | None) -> dict[int, int]:
            remap: dict[int, int] = {}
            for var, buf in arm.defs.items():
                if var in pre_defs:
                    continue
                key = var if var not in self.defs else min(self.defs, default=0) - 1
                remap[var], self.defs[key] = key, buf
                self.last_use[key], self.uses[key] = arm.last_use[var], set(arm.uses[var])
                lim = arm.caps.get(var)
                eff_cap = cap if lim is None else (lim if cap is None else min(lim, cap))
                if eff_cap is not None:
                    self.caps[key] = eff_cap
            for k, rs in arm.aliases.items():
                if k not in pre_aliases:
                    mapped = tuple(remap.get(r, r) for r in rs)
                    cur = self.aliases.get(k)
                    self.aliases[k] = tuple(dict.fromkeys((*cur, *mapped))) if cur else mapped
            return remap

        t_map, e_map = merge_arm(then_t, then_cap), merge_arm(else_t, None)
        end_br, joined = max(start_idx, join_idx - 1), False
        for lhs, rhs1, rhs2 in phis:
            t_rs = tuple(t_map.get(r, r) for r in then_t.roots(rhs1)) if rhs1 is not None else ()
            e_rs = tuple(e_map.get(r, r) for r in else_t.roots(rhs2)) if rhs2 is not None else ()
            merged = tuple(dict.fromkeys((*t_rs, *e_rs)))
            for r in merged:
                self.use(r, end_br, fn_name)
            if lhs is not None and merged:
                joined = self.join_phi(lhs, (t_rs, e_rs), pre_defs, join_idx) or joined
        return joined

    def finalize(self) -> tuple[DmLive, ...]:
        return tuple(
            DmLive(
                b.origin, b.allocated, b.live, b.def_stmt, self.last_use[v],
                tuple(sorted(self.uses[v])), b.axes, b.alt_origins, b.join_arms, v,
                b.slice_allocated,
            ) for v, b in self.defs.items()
        )  # fmt: skip
