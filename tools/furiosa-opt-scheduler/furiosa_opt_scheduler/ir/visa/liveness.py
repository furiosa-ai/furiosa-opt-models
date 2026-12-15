"""Exact VISA SSA def-use DM liveness tracker, peak-size interval sweep, and DM footprints."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ...structures.interval import DemandSpan, peak_load
from ..work import Allocation, MemorySpace, scale_count
from .span import OriginKey, lookup_origin

if TYPE_CHECKING:
    from . import VisaIr

__all__ = ["RETURN_ORIGIN", "BufferDef", "DmLive", "DmScale", "LiveTracker"]

RETURN_ORIGIN = "__return__"


@dataclass(frozen=True, slots=True)
class DmScale:
    """Tile scaling metadata used to resolve SSA DM peak and output footprints."""

    ax_keys: frozenset[str]
    scale: float
    is_inv: bool
    tensor_size: int
    cand_tile: int = 0

    def footprint(
        self,
        visa: VisaIr,
        origin_key: str,
        allocs: tuple[Allocation, ...],
        memory: MemorySpace,
    ) -> tuple[int, int]:
        """Returns `(out_dm, scratch_dm)` from VISA SSA def-use DM liveness."""
        lives = tuple(lv for lv in visa.dm_lives if lv.origin == origin_key)
        if lives:
            peak = DmLive.sweep_peak(
                lives, scale=self.scale, scale_axes=self.ax_keys, cand_tile=self.cand_tile
            )
            ssa_out = sum(
                lv.scaled_size(self.scale, self.ax_keys, self.cand_tile)
                for lv in lives
                if any(uo != origin_key and uo != visa.function for uo in lv.use_origins)
            )
        elif origin_key in visa.origin_peak_dm or origin_key in visa.origin_output_dm:
            fac = 1.0 if self.is_inv else self.scale
            ssa_out = scale_count(visa.origin_output_dm.get(origin_key, 0), fac)
            peak = max(scale_count(visa.origin_peak_dm.get(origin_key, 0), fac), ssa_out)
        else:
            scaled = [
                DmLive.scale_alloc(
                    a.allocated,
                    a.live,
                    DmLive.axis_scale(a.axes, self.scale, self.ax_keys, self.cand_tile),
                )
                for a in allocs
            ]
            peak = sum(scaled) if self.is_inv else max(scaled, default=0)
            ssa_out = peak
        dm_size = max(self.tensor_size, ssa_out) if memory is MemorySpace.DM else self.tensor_size
        out_dm = dm_size if memory is MemorySpace.DM else 0
        return dm_size, max(0, peak - out_dm)


@dataclass(frozen=True, slots=True)
class DmLive:
    """One VISA SSA DM buffer's lifetime `[def_stmt, last_use_stmt]` and consumer origins."""

    origin: str
    allocated: int
    live: int
    def_stmt: int
    last_use_stmt: int
    use_origins: tuple[str, ...] = ()
    axes: tuple[str, ...] = ()

    @staticmethod
    def scale_alloc(allocated: int, live: int, scale: float) -> int:
        """Scales one aligned DM allocation by tile factor `scale` (widening or narrowing)."""
        if scale == 1.0 or scale <= 0.0:
            return allocated
        scaled_live = scale_count(live, scale)
        if allocated <= 0:
            return scaled_live
        if scale < 1.0:
            return min(allocated, max(scaled_live, math.ceil(allocated * scale)))
        if scaled_live <= allocated:
            return allocated
        return ((scaled_live + allocated - 1) // allocated) * allocated

    @staticmethod
    def axis_scale(
        axes: tuple[str, ...], scale: float, scale_axes: frozenset[str], cand_tile: int = 0
    ) -> float:
        """Resolves scaling factor for `axes` from concrete `Tile<N>` or symbolic `scale_axes`."""
        if cand_tile > 0:
            for ax in axes:
                if ax.startswith("Tile") and ax[4:].isdigit() and (src := int(ax[4:])) > 0:
                    return cand_tile / src
        return scale if (scale != 1.0 and any(ax.lower() in scale_axes for ax in axes)) else 1.0

    def scaled_size(self, scale: float, scale_axes: frozenset[str], cand_tile: int = 0) -> int:
        """Returns page-rounded DM size, scaling tiled buffers by tile ratio or `scale`."""
        fac = DmLive.axis_scale(self.axes, scale, scale_axes, cand_tile)
        return DmLive.scale_alloc(self.allocated, self.live, fac)

    @classmethod
    def sweep_peak(
        cls, lives: Sequence[DmLive], *, scale: float = 1.0,
        scale_axes: frozenset[str] = frozenset(), cand_tile: int = 0,
    ) -> int:  # fmt: skip
        """Computes exact peak simultaneous DM size over `[def_stmt, last_use_stmt]` intervals."""
        return peak_load(
            DemandSpan(
                lv.def_stmt, lv.last_use_stmt + 1, lv.scaled_size(scale, scale_axes, cand_tile)
            )
            for lv in lives
        )

    @classmethod
    def origin_dm(
        cls, lives: Sequence[DmLive], fn_name: str, *,
        scale: float = 1.0, scale_axes: frozenset[str] = frozenset(),
    ) -> tuple[dict[str, int], dict[str, int]]:  # fmt: skip
        """Returns `(origin_peak_dm, origin_output_dm)` from SSA `DmLive` intervals."""
        origins = tuple(dict.fromkeys(lv.origin for lv in lives))
        groups = {orig: tuple(lv for lv in lives if lv.origin == orig) for orig in origins}
        peak_dm = {
            orig: cls.sweep_peak(grp, scale=scale, scale_axes=scale_axes)
            for orig, grp in groups.items()
        }
        output_dm = {
            orig: sum(
                lv.scaled_size(scale, scale_axes) for lv in grp
                if any(uo != orig and uo != fn_name for uo in lv.use_origins)
            )
            for orig, grp in groups.items()
        }  # fmt: skip
        return peak_dm, output_dm

    @classmethod
    def rebind_all(
        cls, lives: Sequence[DmLive], old_to_new: Mapping[str, str],
        origin_map: Mapping[OriginKey, str], fn_name: str,
    ) -> tuple[DmLive, ...]:  # fmt: skip
        """Rebinds origins and consumer origins on every `DmLive` record."""

        def remap(orig: str) -> str:
            if orig in (RETURN_ORIGIN, fn_name):
                return orig
            return old_to_new.get(orig) or lookup_origin(orig, (), origin_map) or orig

        return tuple(
            replace(
                lv, origin=remap(lv.origin),
                use_origins=tuple(sorted({remap(u) for u in lv.use_origins})),
            )
            for lv in lives
        )  # fmt: skip


@dataclass(frozen=True, slots=True)
class BufferDef:
    """Recorded definition site and static size of one VISA SSA DM buffer."""

    origin: str
    allocated: int
    live: int
    def_stmt: int
    axes: tuple[str, ...]


@dataclass(slots=True)
class LiveTracker:
    """Tracks SSA DM allocations, view aliases, and def-use intervals during VISA walk."""

    aliases: dict[int, int] = field(default_factory=dict)
    defs: dict[int, BufferDef] = field(default_factory=dict)
    last_use: dict[int, int] = field(default_factory=dict)
    uses: dict[int, set[str]] = field(default_factory=dict)

    def root(self, var: int) -> int:
        seen: set[int] = set()
        cur = var
        while cur in self.aliases and cur not in seen:
            seen.add(cur)
            cur = self.aliases[cur]
        return cur

    def alias(self, dst: int, src: int) -> None:
        self.aliases[dst] = self.root(src)

    def define(self, var: int, alloc: Allocation, stmt_idx: int) -> None:
        if alloc.memory is not MemorySpace.DM:
            return
        self.defs[var] = BufferDef(alloc.origin, alloc.allocated, alloc.live, stmt_idx, alloc.axes)
        self.last_use[var] = stmt_idx
        self.uses[var] = set()

    def use(self, var: int | None, stmt_idx: int, origin: str) -> None:
        if var is None:
            return
        root_var = self.root(var)
        if root_var in self.defs:
            if stmt_idx > self.last_use[root_var]:
                self.last_use[root_var] = stmt_idx
            self.uses[root_var].add(origin)

    def handoff_phi(
        self, lhs: int | None, rhs1: int | None, rhs2: int | None, start_idx: int
    ) -> int | None:
        """Transfers post-loop `phi.lhs` ownership to `phi.rhs2` when freshly defined in-loop."""
        if rhs1 is None or rhs2 is None:
            return None
        r1, r2 = self.root(rhs1), self.root(rhs2)
        if r1 == r2 or (b1 := self.defs.get(r1)) is None or (b2 := self.defs.get(r2)) is None:
            return None
        if b1.def_stmt < start_idx <= b2.def_stmt:
            if lhs is not None:
                self.aliases[lhs] = r2
            return r1
        return None

    def extend_loop(
        self, start_idx: int, end_idx: int, exclude: frozenset[int] = frozenset()
    ) -> None:
        """Extends outer allocations used inside `[start_idx, end_idx]` across the whole loop."""
        for var, buf in self.defs.items():
            if var not in exclude and buf.def_stmt < start_idx <= self.last_use[var] < end_idx:
                self.last_use[var] = end_idx

    def finalize(self) -> tuple[DmLive, ...]:
        return tuple(
            DmLive(
                b.origin, b.allocated, b.live, b.def_stmt,
                self.last_use[v], tuple(sorted(self.uses[v])), b.axes,
            )
            for v, b in self.defs.items()
        )  # fmt: skip
