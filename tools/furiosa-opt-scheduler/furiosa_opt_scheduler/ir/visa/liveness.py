"""Exact VISA SSA DM live-interval records, peak-size sweep, and per-origin DM footprints."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...structures.interval import DemandSpan, peak_load
from ..work import Allocation, MemorySpace, scale_count
from .arms import AltOrigin, ArmBacking, JoinArms, axis_scale, scale_dm_alloc
from .meta import OriginKey, lookup_origin

if TYPE_CHECKING:
    from . import VisaIr

__all__ = ["RETURN_ORIGIN", "AltOrigin", "ArmBacking", "DmLive", "DmScale", "JoinArms"]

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
        per_slice: bool = False,
    ) -> tuple[int, int]:
        """Returns `(out_dm, scratch_dm)` (chip-wide or per-slice) from VISA SSA DM liveness."""
        raw_lives = tuple(
            proj for lv in visa.dm_lives if (proj := lv.for_origin(origin_key)) is not None
        )
        lives = tuple(lv.as_slice() for lv in raw_lives) if per_slice else raw_lives
        has_live = bool(lives) and (
            not per_slice or any(lv.allocated > 0 or lv.join_arms is not None for lv in lives)
        )
        ax_sz = visa.origin_axes.get(origin_key)
        tgt = (self.cand_tile, ax_sz) if (self.cand_tile > 0 and ax_sz) else None
        if has_live:
            peak = DmLive.sweep_peak(lives, scale=self.scale, scale_axes=self.ax_keys, target=tgt)
            esc = tuple(
                lv
                for lv in lives
                if any(u not in (origin_key, visa.function) for u in lv.use_origins)
            )
            ssa_out = DmLive.sweep_peak(esc, scale=self.scale, scale_axes=self.ax_keys, target=tgt)
        elif not per_slice and (
            origin_key in visa.origin_peak_dm or origin_key in visa.origin_output_dm
        ):
            fac = 1.0 if self.is_inv else self.scale
            ssa_out = scale_count(visa.origin_output_dm.get(origin_key, 0), fac)
            peak = max(scale_count(visa.origin_peak_dm.get(origin_key, 0), fac), ssa_out)
        else:
            sc, axk, ct = self.scale, self.ax_keys, self.cand_tile
            scaled = [
                scale_dm_alloc(
                    a.slice_allocated if per_slice else a.allocated,
                    a.slice_allocated if per_slice else a.live,
                    axis_scale(a.axes, sc, axk, ct, ax_sz),
                )
                for a in allocs
                if not per_slice or a.slice_allocated > 0
            ]
            peak = ssa_out = sum(scaled) if self.is_inv else max(scaled, default=0)
        dm_size = max(self.tensor_size, ssa_out) if memory is MemorySpace.DM else self.tensor_size
        return dm_size, max(0, peak - (dm_size if memory is MemorySpace.DM else 0))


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
    alt_origins: tuple[AltOrigin, ...] = ()
    join_arms: JoinArms | None = None
    root: int | None = None
    slice_allocated: int = 0

    def as_slice(self) -> DmLive:
        alts = tuple(
            AltOrigin(a.origin, a.slice_allocated, a.slice_allocated, a.axes, a.slice_allocated)
            for a in self.alt_origins
        )
        ja = self.join_arms.as_slice() if self.join_arms is not None else None
        return DmLive(
            self.origin, self.slice_allocated, self.slice_allocated, self.def_stmt,
            self.last_use_stmt, self.use_origins, self.axes, alts, ja, self.root,
            self.slice_allocated,
        )  # fmt: skip

    @staticmethod
    def scale_alloc(allocated: int, live: int, scale: float) -> int:
        """Scales one aligned DM allocation by tile factor `scale` (widening or narrowing)."""
        return scale_dm_alloc(allocated, live, scale)

    def for_origin(self, origin: str) -> DmLive | None:
        """Projects this live interval onto `origin`, preserving all matching `(origin, axes)`."""
        pri = (
            (AltOrigin(self.origin, self.allocated, self.live, self.axes, self.slice_allocated),)
            if self.origin == origin
            else ()
        )
        hits = (*pri, *(alt for alt in self.alt_origins if alt.origin == origin))
        if not hits:
            return None
        head, tail = hits[0], hits[1:]
        ja = self.join_arms.for_origin(origin) if self.join_arms is not None else None
        return DmLive(
            origin, head.allocated, head.live, self.def_stmt, self.last_use_stmt,
            self.use_origins, head.axes, tail, ja, self.root, head.slice_allocated,
        )  # fmt: skip

    def scaled_size(
        self,
        scale: float,
        scale_axes: frozenset[str],
        cand_tile: int = 0,
        axis_sizes: Mapping[str, int] | None = None,
    ) -> int:
        """Returns arm-order-invariant max scaled DM size across primary and `alt_origins`."""
        opts = (
            (self.allocated, self.live, self.axes),
            *((a.allocated, a.live, a.axes) for a in self.alt_origins),
        )
        return max(
            scale_dm_alloc(al, lv, axis_scale(ax, scale, scale_axes, cand_tile, axis_sizes))
            for al, lv, ax in opts
        )

    @classmethod
    def sweep_peak(
        cls, lives: Sequence[DmLive], *, scale: float = 1.0,
        scale_axes: frozenset[str] = frozenset(),
        transform: Callable[[int], int] | None = None,
        target: tuple[int, Mapping[str, int]] | None = None,
    ) -> int:  # fmt: skip
        """Computes exact peak simultaneous DM load with per-arm dedup across joined phis."""
        fn: Callable[[int], int] = transform if transform is not None else int
        cand_tile, ax_sz = target if target is not None else (0, None)
        if not any(lv.join_arms is not None for lv in lives):
            return peak_load(
                DemandSpan(
                    lv.def_stmt,
                    lv.last_use_stmt + 1,
                    fn(lv.scaled_size(scale, scale_axes, cand_tile, ax_sz)),
                )
                for lv in lives
            )
        active = tuple(lv for lv in lives if lv.last_use_stmt >= lv.def_stmt)
        best = 0
        for pt in sorted({lv.def_stmt for lv in active}):
            plain_anon, plain_roots = 0, dict[int, int]()
            joined_arms: list[JoinArms] = []
            for lv in active:
                if not (lv.def_stmt <= pt <= lv.last_use_stmt):
                    continue
                if lv.join_arms is None:
                    sz = lv.scaled_size(scale, scale_axes, cand_tile, ax_sz)
                    if lv.root is None:
                        plain_anon += fn(sz)
                    elif sz > plain_roots.get(lv.root, 0):
                        plain_roots[lv.root] = sz
                else:
                    joined_arms.append(lv.join_arms)
            joined = JoinArms.group_peak(
                joined_arms, (scale, scale_axes, cand_tile), fn, plain_roots
            )
            best = max(best, plain_anon + joined)
        return best

    @classmethod
    def origin_dm(
        cls,
        lives: Sequence[DmLive],
        fn_name: str,
        *,
        scale: float = 1.0,
        scale_axes: frozenset[str] = frozenset(),
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Returns `(origin_peak_dm, origin_output_dm)` from SSA `DmLive` intervals."""
        all_origs = dict.fromkeys(
            o for lv in lives for o in (lv.origin, *(a.origin for a in lv.alt_origins))
        )
        groups = {
            o: tuple(p for lv in lives if (p := lv.for_origin(o)) is not None) for o in all_origs
        }
        pk = {o: cls.sweep_peak(g, scale=scale, scale_axes=scale_axes) for o, g in groups.items()}
        out = {
            o: cls.sweep_peak(
                tuple(lv for lv in g if any(u not in (o, fn_name) for u in lv.use_origins)),
                scale=scale, scale_axes=scale_axes,
            ) for o, g in groups.items()
        }  # fmt: skip
        return pk, out

    @classmethod
    def rebind_all(
        cls, lives: Sequence[DmLive], old_to_new: Mapping[str, str],
        origin_map: Mapping[OriginKey, str], fn_name: str,
    ) -> tuple[DmLive, ...]:  # fmt: skip
        """Rebinds primary, alt, join-arm, and consumer origins keeping `(origin, axes)`."""

        def remap(orig: str) -> str:
            return (
                orig
                if orig in (RETURN_ORIGIN, fn_name)
                else old_to_new.get(orig) or lookup_origin(orig, (), origin_map) or orig
            )

        rebound: list[DmLive] = []
        for lv in lives:
            new_o = remap(lv.origin)
            pri_k = (new_o, lv.axes)
            by_k: dict[tuple[str, tuple[str, ...]], AltOrigin] = {
                pri_k: AltOrigin(new_o, lv.allocated, lv.live, lv.axes, lv.slice_allocated)
            }
            for alt in lv.alt_origins:
                ao = remap(alt.origin)
                k = (ao, alt.axes)
                prev = by_k.get(k)
                if prev is None or (alt.allocated, alt.live) > (prev.allocated, prev.live):
                    by_k[k] = AltOrigin(ao, alt.allocated, alt.live, alt.axes, alt.slice_allocated)
            pri = by_k[pri_k]
            alts = tuple(v for k, v in by_k.items() if k != pri_k)
            uses = tuple(sorted({remap(u) for u in lv.use_origins}))
            ja = lv.join_arms.rebind(remap) if lv.join_arms is not None else None
            lv_new = DmLive(
                new_o, pri.allocated, pri.live, lv.def_stmt, lv.last_use_stmt,
                uses, pri.axes, alts, ja, lv.root, pri.slice_allocated,
            )  # fmt: skip
            rebound.append(lv_new)
        return tuple(rebound)
