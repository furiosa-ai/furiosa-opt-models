"""Map cached SGLang encoder rows onto scheduled Gemma 4 prompt rows."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from furiosa_opt_engine.gemma4_media import GEMMA4_MEDIA_MODALITIES
from furiosa_opt_engine.media import (
    MediaRows,
    MediaSource,
    MediaSpan,
    MediaSpanIndex,
    cached_rows,
)

_INDEX = "_furiosa_opt_media_index"


class _MultimodalItem(Protocol):
    modality: Enum
    offsets: Sequence[tuple[int, int]] | None
    precomputed_embeddings: object | None


@dataclass(frozen=True, slots=True)
class _Region(MediaSource):
    item: _MultimodalItem
    modality: str
    rows: int


def _index(request: object) -> MediaSpanIndex[_Region]:
    cached = getattr(request, _INDEX, None)
    if cached is not None:
        return cached

    multimodal = getattr(request, "multimodal_inputs", None)
    items = getattr(multimodal, "mm_items", ()) if multimodal is not None else ()
    spans: list[MediaSpan[_Region]] = []
    for item in items:
        modality = item.modality.name.lower()
        if modality not in GEMMA4_MEDIA_MODALITIES:
            raise NotImplementedError(f"Gemma 4 consumes no {modality} encoder rows")
        source = 0
        offsets = item.offsets or ()
        expected_rows = sum(right - left + 1 for left, right in offsets)
        region = _Region(item, modality, expected_rows)
        for left, right in offsets:
            count = right - left + 1
            spans.append(
                MediaSpan(
                    start=left,
                    stop=right + 1,
                    source_start=source,
                    value=region,
                )
            )
            source += count

    cached = MediaSpanIndex(spans)
    setattr(request, _INDEX, cached)
    return cached


def spans(
    request: object,
    start: int,
    stop: int,
    encode: Callable[[object, str], object] | None = None,
) -> list[MediaRows]:
    """The precomputed BF16 rows intersecting absolute prompt positions `[start, stop)`."""
    index = _index(request)

    def resolve(region: _Region) -> object:
        rows = region.item.precomputed_embeddings
        if rows is None and encode is not None:
            rows = encode(region.item, region.modality)
            region.item.precomputed_embeddings = rows
        if rows is None:
            raise RuntimeError(f"{region.modality} encoder rows are not cached")
        return rows

    return cached_rows(index, start, stop, resolve)
