"""Index media prompt spans once and select only those intersecting each decoder chunk."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Protocol, TypeGuard, TypeVar

import furiosa_opt_engine as engine

if TYPE_CHECKING:
    # PyTorch is optional for the engine package and supplied by serving frameworks.
    import torch as _torch  # type: ignore[import-not-found]

T = TypeVar("T")


@dataclass(frozen=True, slots=True, kw_only=True)
class MediaSpan(Generic[T]):
    """One half-open prompt span `[start, stop)` and its source row start and identity."""

    start: int
    stop: int
    source_start: int
    value: T

    def __post_init__(self) -> None:
        if any(type(bound) is not int for bound in (self.start, self.stop, self.source_start)):
            raise ValueError("media span bounds must be integers")
        if self.start < 0 or self.start >= self.stop:
            raise ValueError("media spans must be nonempty and start at a prompt row")
        if self.source_start < 0:
            raise ValueError("media source rows must start at a nonnegative row")


class MediaSpanIndex(Generic[T]):
    """Sorted, disjoint prompt spans with ordered source rows and logarithmic chunk lookup."""

    __slots__: tuple[str, ...] = ("_regions", "_starts", "_stops")
    _regions: tuple[MediaSpan[T], ...]
    _starts: tuple[int, ...]
    _stops: tuple[int, ...]

    def __init__(self, regions: Iterable[MediaSpan[T]]) -> None:
        """Index nonoverlapping spans from any order; each source range stays in prompt order."""
        ordered = tuple(sorted(regions, key=lambda region: region.start))
        previous_stop = 0
        source_stops: dict[int, int] = {}
        for region in ordered:
            if region.start < previous_stop:
                raise ValueError("media prompt spans overlap")
            previous_stop = region.stop
            source_id = id(region.value)
            source_stop = region.source_start + region.stop - region.start
            if region.source_start < source_stops.get(source_id, 0):
                raise ValueError("media source spans overlap or are out of order")
            source_stops[source_id] = source_stop
        self._regions = ordered
        self._starts = tuple(region.start for region in ordered)
        self._stops = tuple(region.stop for region in ordered)

    def intersect(self, start: int, stop: int) -> tuple[MediaSpan[T], ...]:
        """Clip indexed spans to `[start, stop)` and map their first source feature row."""
        if type(start) is not int or type(stop) is not int:
            raise ValueError("prompt chunk bounds must be integers")
        if start < 0 or stop < start:
            raise ValueError("prompt chunk is not an ordered nonnegative row range")
        if start == stop:
            return ()
        first = bisect_right(self._stops, start)
        last = bisect_left(self._starts, stop)
        return tuple(
            MediaSpan(
                start=max(start, region.start),
                stop=min(stop, region.stop),
                source_start=region.source_start + max(start, region.start) - region.start,
                value=region.value,
            )
            for region in self._regions[first:last]
        )


class MediaSource(Protocol):
    """The shared cache metadata needed to validate one framework's encoder rows."""

    modality: str
    rows: int


S = TypeVar("S", bound=MediaSource)


@dataclass(frozen=True, slots=True, kw_only=True)
class MediaRows:
    """BF16 encoder rows replacing prompt rows starting at this request-local offset."""

    offset: int
    rows: _torch.Tensor

    def __post_init__(self) -> None:
        if type(self.offset) is not int:
            raise ValueError("media request offset must be an integer")
        if self.offset < 0:
            raise ValueError("media request offset must be nonnegative")
        if not _is_media_rows(self.rows):
            raise ValueError("media rows must be nonempty rank-2 BF16 tensors")


def _is_media_rows(rows: object) -> TypeGuard[_torch.Tensor]:
    import torch

    return (
        isinstance(rows, torch.Tensor)
        and rows.ndim == 2
        and rows.shape[0] > 0
        and rows.shape[1] > 0
        and rows.dtype == torch.bfloat16
    )


def cached_rows(
    index: MediaSpanIndex[S],
    start: int,
    stop: int,
    resolve: Callable[[S], object],
) -> list[MediaRows]:
    """Validate cached BF16 rows and clip indexed source rows to this prompt chunk.

    `start` and `stop` are absolute prompt row bounds. `resolve` maps a source record to its
    framework-cached tensor or raises the framework's cache-miss error.
    """
    checked: dict[int, _torch.Tensor] = {}
    output: list[MediaRows] = []
    for span in index.intersect(start, stop):
        source = span.value
        rows = checked.get(id(source))
        if rows is None:
            rows = resolve(span.value)
            if not _is_media_rows(rows):
                raise ValueError("encoder cache must hold nonempty rank-2 BF16 rows")
            if rows.shape[0] != source.rows:
                raise ValueError(
                    f"cached media source has {rows.shape[0]} rows for "
                    + f"{source.rows} placeholder positions"
                )
            checked[id(source)] = rows
        source_stop = span.source_start + span.stop - span.start
        if source_stop > source.rows:
            raise ValueError(
                f"cached media source rows [{span.source_start}, {source_stop}) "
                + f"exceed its declared {source.rows} rows"
            )
        values = rows[span.source_start : source_stop]
        prompt_rows = span.stop - span.start
        if values.shape[0] != prompt_rows:
            raise ValueError(
                f"cached media span maps to {values.shape[0]} rows for "
                + f"{prompt_rows} prompt positions"
            )
        output.append(MediaRows(offset=span.start - start, rows=values))
    return output


def upload_overrides(
    device: engine.Device, groups: Sequence[Sequence[MediaRows]]
) -> list[list[engine.decoder.EmbeddingOverride]]:
    """Pack rows for a scheduled batch into one upload and return aliases grouped by request.

    `device` is the destination NPU. `groups` are requests in call order; each group's offsets stay
    request-local. Rows on one source device are packed there before one CPU transfer; mixed source
    devices are copied to CPU separately.
    """
    overrides: list[list[engine.decoder.EmbeddingOverride]] = [[] for _ in groups]
    spans = [(group_index, row) for group_index, group in enumerate(groups) for row in group]
    if not spans:
        return overrides

    import torch

    values = [row.rows.detach() for _, row in spans]
    if len({rows.device for rows in values}) > 1:
        values = [rows.to(device="cpu").contiguous() for rows in values]
    packed = values[0].contiguous() if len(values) == 1 else torch.cat(values, dim=0)
    packed = packed.to(device="cpu").contiguous()
    uploaded = engine.HostTensor.from_dlpack(packed).to_hbm(device)
    first = 0
    for group_index, row in spans:
        overrides[group_index].append(
            engine.decoder.EmbeddingOverride.packed(row.offset, uploaded, first, row.rows.shape[0])
        )
        first += row.rows.shape[0]
    return overrides
