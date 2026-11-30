"""Map cached encoder rows onto the scheduled Gemma 4 prompt rows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch

from furiosa_opt_engine.gemma4_media import GEMMA4_MEDIA_MODALITIES
from furiosa_opt_engine.media import (
    MediaRows,
    MediaSource,
    MediaSpan,
    MediaSpanIndex,
    cached_rows,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_input_batch import CachedRequestState


class _MediaFeature(Protocol):
    identifier: str
    modality: str


@dataclass(frozen=True, slots=True)
class _Region(MediaSource):
    feature: _MediaFeature
    rows: int
    modality: str


_INDEX = "_furiosa_opt_media_index"


def _index(request: CachedRequestState) -> MediaSpanIndex[_Region]:
    cached = getattr(request, _INDEX, None)
    if cached is not None:
        return cached

    spans: list[MediaSpan[_Region]] = []
    for feature in request.mm_features:
        if feature.modality not in GEMMA4_MEDIA_MODALITIES:
            raise NotImplementedError(f"Gemma 4 consumes no {feature.modality} encoder rows")
        position = feature.mm_position
        feature_start = len(spans)
        region = _Region(cast(_MediaFeature, feature), position.get_num_embeds(), feature.modality)
        for start, end in position.extract_embeds_range():
            row_start, row_end = position.get_embeds_indices_in_range(
                start - position.offset, end + 1 - position.offset
            )
            if row_end - row_start != end - start + 1:
                raise ValueError("Gemma 4 media placeholder rows do not map to encoder rows")
            spans.append(
                MediaSpan(
                    start=start,
                    stop=end + 1,
                    source_start=row_start,
                    value=region,
                )
            )
        if (
            sum(span.stop - span.start for span in spans[feature_start:])
            != position.get_num_embeds()
        ):
            raise ValueError("Gemma 4 media placeholder count differs from encoder rows")

    cached = MediaSpanIndex(spans)
    setattr(request, _INDEX, cached)
    return cached


def spans(
    request: CachedRequestState,
    encoder_cache: Mapping[str, torch.Tensor],
    start: int,
    stop: int,
) -> list[MediaRows]:
    """The cached BF16 encoder spans intersecting absolute prompt rows `[start, stop)`."""
    index = _index(request)

    def resolve(region: _Region) -> object:
        identifier = region.feature.identifier
        rows = encoder_cache.get(identifier)
        if rows is None:
            raise RuntimeError(f"{region.modality} encoder rows for {identifier} are not cached")
        return rows

    return cached_rows(index, start, stop, resolve)
