"""Mutually exclusive branch-arm origin and path-exact backing records for SSA DM liveness."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from ..mapping import Scalar, coalesced_run, contiguous_run
from ..work import scale_count
from .schema import RawFor, RawForBound, RawIntConst, RawVisaShape, VisaAxisLevel

__all__ = [
    "MAX_JOIN_PATHS",
    "AltOrigin",
    "ArmBacking",
    "JoinArms",
    "JoinPath",
    "axis_scale",
    "for_static_trips",
    "scale_dm_alloc",
    "write_burst",
]

MAX_JOIN_PATHS = 32


def axis_scale(
    axes: tuple[str, ...],
    scale: float,
    scale_axes: frozenset[str],
    cand_tile: int = 0,
    axis_sizes: Mapping[str, int] | None = None,
) -> float:
    """Resolves scaling factor for `axes` from structured `axis_sizes` or `scale_axes`."""
    if cand_tile > 0 and axis_sizes:
        for ax in axes:
            if ax.lower() in scale_axes and (src := axis_sizes.get(ax, 0)) > 0:
                return cand_tile / src
    return scale if (scale != 1.0 and any(ax.lower() in scale_axes for ax in axes)) else 1.0


def scale_dm_alloc(allocated: int, live: int, scale: float) -> int:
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


def for_static_trips(loop: RawFor) -> int | None:
    """Resolves static trip count for `loop`, falling back to `end - begin` on non-`Usize` ends."""

    def const_int(bound: RawForBound | int | None) -> int | None:
        if isinstance(bound, int) or bound is None or bound.const is None:
            return bound if isinstance(bound, int) else None
        if isinstance(bound.const, int):
            return bound.const
        iv = bound.const.int_val
        return next(iter(iv.values())) if iv and len(iv) == 1 else None

    if loop.extent is not None:
        if (ext := const_int(loop.extent)) is not None:
            return max(0, ext)
        if (
            isinstance(loop.end, RawForBound)
            and isinstance(loop.end.const, RawIntConst)
            and bool(loop.end.const.int_val)
            and "Usize" in loop.end.const.int_val
        ):
            return None
    if (cnt := loop.count if loop.count is not None else loop.iterations) is not None:
        return max(0, cnt)
    lo, hi = const_int(loop.begin), const_int(loop.end)
    return max(0, hi - lo) if lo is not None and hi is not None else None


def write_burst(
    in_shape: RawVisaShape | None,
    out_shape: RawVisaShape | None,
    elem_type: str,
    slice_b: int,
) -> int:
    """Computes innermost contiguous HBM write burst bytes for a `Sram -> Dram` transfer."""
    in_m = in_shape.mappings.get(VisaAxisLevel.IN_SLICE) if in_shape is not None else None
    if in_m is None:
        return max(slice_b, 1)
    out_m = out_shape.mappings.get(VisaAxisLevel.IN_SLICE) if out_shape is not None else None
    sc = Scalar.parse(elem_type) if elem_type else Scalar.I8
    in_run = contiguous_run(in_m, out_m)
    run_b = sc.byte_size(in_run)
    if 128 <= run_b < 256 and 256 % run_b == 0 and out_m is not None and in_shape is not None:
        part_m = in_shape.mappings.get(VisaAxisLevel.PARTITIONING)
        if part_m is not None and (coal := coalesced_run(part_m, in_m, out_m)) > in_run:
            return max(min(in_shape.byte_size(sc)[0], sc.byte_size(coal)), 1)
    return max(min(slice_b, run_b) if run_b > 0 else slice_b, 1)


@dataclass(frozen=True, slots=True)
class AltOrigin:
    """Alternate mutually exclusive branch-arm origin and size for a post-join `DmLive`."""

    origin: str
    allocated: int
    live: int
    axes: tuple[str, ...] = ()
    slice_allocated: int = 0


@dataclass(frozen=True, slots=True)
class ArmBacking:
    """One arm-local backing root referenced by a post-join branch `phi`."""

    root: int
    origin: str
    allocated: int
    live: int
    axes: tuple[str, ...] = ()
    slice_allocated: int = 0

    def as_slice(self) -> ArmBacking:
        return ArmBacking(
            self.root, self.origin, self.slice_allocated, self.slice_allocated, self.axes,
            self.slice_allocated,
        )  # fmt: skip

    def scaled_size(self, scale: float, scale_axes: frozenset[str], cand_tile: int = 0) -> int:
        fac = axis_scale(self.axes, scale, scale_axes, cand_tile)
        return scale_dm_alloc(self.allocated, self.live, fac)


@dataclass(frozen=True, slots=True)
class JoinPath:
    """One mutually exclusive branch-choice execution path and its active backing roots."""

    choices: tuple[tuple[int, int], ...]
    backings: tuple[ArmBacking, ...]


@dataclass(frozen=True, slots=True)
class JoinArms:
    """Mutually exclusive execution paths for one branch join `join_id`."""

    join_id: int
    paths: tuple[JoinPath, ...]

    def all_roots(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(ab.root for jp in self.paths for ab in jp.backings))

    def for_origin(self, origin: str) -> JoinArms:
        return JoinArms(
            self.join_id,
            tuple(
                JoinPath(jp.choices, tuple(ab for ab in jp.backings if ab.origin == origin))
                for jp in self.paths
            ),
        )

    def as_slice(self) -> JoinArms:
        return JoinArms(
            self.join_id,
            tuple(
                JoinPath(jp.choices, tuple(ab.as_slice() for ab in jp.backings))
                for jp in self.paths
            ),
        )

    def rebind(self, remap: Callable[[str], str]) -> JoinArms:
        return JoinArms(
            self.join_id,
            tuple(
                JoinPath(
                    jp.choices,
                    tuple(replace(ab, origin=remap(ab.origin)) for ab in jp.backings),
                )
                for jp in self.paths
            ),
        )

    @staticmethod
    def merge_paths(
        left: Sequence[JoinPath],
        right: Sequence[JoinPath],
        fallback_choices: tuple[tuple[int, int], ...],
    ) -> tuple[JoinPath, ...]:
        """Combines two path sets across compatible branch choices with a conservative cap."""
        merged: dict[tuple[tuple[int, int], ...], list[ArmBacking]] = {}
        for lp in left:
            lmap = dict(lp.choices)
            for rp in right:
                if not all(lmap.get(jid, bit) == bit for jid, bit in rp.choices):
                    continue
                key = tuple(sorted({**lmap, **dict(rp.choices)}.items()))
                bucket = merged.setdefault(key, [])
                bucket.extend(lp.backings)
                bucket.extend(rp.backings)
        if len(merged) > MAX_JOIN_PATHS:
            all_b = tuple(dict.fromkeys(ab for bs in merged.values() for ab in bs))
            return (JoinPath(fallback_choices, all_b),)
        return tuple(JoinPath(k, tuple(dict.fromkeys(bs))) for k, bs in merged.items())

    @staticmethod
    def group_peak(
        group: Sequence[JoinArms],
        scale_cfg: tuple[float, frozenset[str], int],
        transform: Callable[[int], int],
        base_roots: Mapping[int, int] | None = None,
    ) -> int:
        """Computes exact worst-path union peak across all co-live phis and plain roots."""
        scale, scale_axes, cand_tile = scale_cfg
        frontier: dict[tuple[tuple[int, int], ...], dict[int, int]] = {
            (): dict(base_roots) if base_roots else {}
        }
        jid_top = group[0].join_id if group else 0
        for ja in group:
            nxt: dict[tuple[tuple[int, int], ...], dict[int, int]] = {}
            for ch_a, roots_a in frontier.items():
                map_a = dict(ch_a)
                for jp in ja.paths:
                    if not all(map_a.get(jid, bit) == bit for jid, bit in jp.choices):
                        continue
                    key = tuple(sorted({**map_a, **dict(jp.choices)}.items()))
                    dst = nxt.setdefault(key, {})
                    for r, sz in roots_a.items():
                        if sz > dst.get(r, 0):
                            dst[r] = sz
                    for ab in jp.backings:
                        sz = ab.scaled_size(scale, scale_axes, cand_tile)
                        if sz > dst.get(ab.root, 0):
                            dst[ab.root] = sz
            if len(nxt) > MAX_JOIN_PATHS:
                collapsed: dict[tuple[tuple[int, int], ...], dict[int, int]] = {}
                for ch_k, roots_k in nxt.items():
                    top = tuple((j, b) for j, b in ch_k if j == jid_top)
                    dst = collapsed.setdefault(top, {})
                    for r, sz in roots_k.items():
                        if sz > dst.get(r, 0):
                            dst[r] = sz
                nxt = collapsed
            frontier = nxt
        return max(
            (sum(transform(v) for v in roots.values()) for roots in frontier.values()),
            default=0,
        )
