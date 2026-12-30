from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ...result import Err, Ok, Result
from ..mapping import Scalar, coalesced_run, contiguous_run
from .control import Binary, Const, parse_expr
from .control_eval import eval_expr, format_unbound
from .program_tree import Extent
from .schema import RawFor, RawForBound, RawIntConst, RawVisaShape, VisaAxisLevel

__all__ = ["BoundEnv", "write_burst", "for_static_trips", "loop_bounds"]


@dataclass(frozen=True, slots=True)
class BoundEnv:
    trips: Mapping[int, int]
    scalars: Mapping[int, int]
    enclosing: set[int]
    names: Mapping[int, str]
    conditional: bool = False


def loop_bounds(raw: RawFor, env: BoundEnv) -> Result[tuple[int, int, Extent | None], str]:
    begin = parse_expr(raw.begin)
    start = begin.value if isinstance(begin, Const) else 0
    extent = parse_expr(raw.extent)
    count = for_static_trips(raw)
    if count is not None and (raw.extent is None or isinstance(extent, Const)):
        return Ok((start, count, None))
    span = for_static_trips(raw.model_copy(update={"extent": None}))
    bound = env.trips.get(raw.variable) if raw.variable is not None else None
    expr = extent if raw.extent is not None else parse_expr(raw.end)
    if bound is None and expr is not None:
        result = eval_expr(expr, env.scalars)
        if isinstance(result, Ok):
            bound = result.value if extent is not None else max(0, result.value - start)
        elif env.conditional or result.error.site in env.enclosing:
            deferred = Extent(
                expr if extent is not None else Binary("Sub", expr, Const(start)), span
            )
            return Ok((start, 0, deferred))
        else:
            detail = format_unbound(result.error, env.names)
            return Err(f"loop variable {raw.variable}: {detail}")
    if bound is None or bound < 0 or (span is not None and bound > span):
        limit = "unknown" if span is None else span
        return Err(f"loop variable {raw.variable}: trips {bound} for range {limit}")
    return Ok((start, bound, None))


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
