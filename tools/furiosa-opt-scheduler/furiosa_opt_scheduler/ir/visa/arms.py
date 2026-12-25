from __future__ import annotations

from ..mapping import Scalar, coalesced_run, contiguous_run
from .schema import RawFor, RawForBound, RawIntConst, RawVisaShape, VisaAxisLevel

__all__ = ["write_burst", "for_static_trips"]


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
    sc = Scalar.parse_or(elem_type, Scalar.I8)
    in_run = contiguous_run(in_m, out_m)
    run_b = sc.byte_size(in_run)
    if 128 <= run_b < 256 and 256 % run_b == 0 and out_m is not None and in_shape is not None:
        part_m = in_shape.mappings.get(VisaAxisLevel.PARTITIONING)
        if part_m is not None and (coal := coalesced_run(part_m, in_m, out_m)) > in_run:
            return max(min(in_shape.byte_size(sc)[0], sc.byte_size(coal)), 1)
    return max(min(slice_b, run_b) if run_b > 0 else slice_b, 1)
