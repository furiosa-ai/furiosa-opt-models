"""Map cached encoder rows onto the scheduled Gemma 4 prompt rows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import furiosa_opt_engine as engine
from furiosa_opt_engine.media import MediaSpanIndex

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    from furiosa_opt_vllm.decoder import Decoder


@dataclass(frozen=True, slots=True)
class _Region:
    start: int
    stop: int
    feature: object
    row_start: int
    rows: int
    modality: str


_INDEX = "_furiosa_opt_media_index"


def _index(request: CachedRequestState) -> MediaSpanIndex[_Region]:
    cached = getattr(request, _INDEX, None)
    if cached is not None:
        return cached

    regions: list[_Region] = []
    for feature in request.mm_features:
        if feature.modality not in {"image", "video", "audio"}:
            raise NotImplementedError(f"Gemma 4 consumes no {feature.modality} encoder rows")
        position = feature.mm_position
        feature_start = len(regions)
        for start, end in position.extract_embeds_range():
            row_start, row_end = position.get_embeds_indices_in_range(
                start - position.offset, end + 1 - position.offset
            )
            if row_end - row_start != end - start + 1:
                raise ValueError("Gemma 4 media placeholder rows do not map to encoder rows")
            regions.append(
                _Region(
                    start,
                    end + 1,
                    feature,
                    row_start,
                    position.get_num_embeds(),
                    feature.modality,
                )
            )
        if (
            sum(region.stop - region.start for region in regions[feature_start:])
            != position.get_num_embeds()
        ):
            raise ValueError("Gemma 4 media placeholder count differs from encoder rows")

    cached = MediaSpanIndex(
        (region.start, region.stop, region.row_start, region) for region in regions
    )
    setattr(request, _INDEX, cached)
    return cached


def spans(
    request: CachedRequestState,
    encoder_cache: Mapping[str, torch.Tensor],
    start: int,
    stop: int,
) -> list[tuple[int, torch.Tensor]]:
    """The cached BF16 encoder spans intersecting absolute prompt rows `[start, stop)`."""
    index = _index(request)
    output: list[tuple[int, torch.Tensor]] = []
    checked: dict[int, torch.Tensor] = {}
    for intersection in index.intersect(start, stop):
        region = intersection.value
        feature = region.feature
        rows = encoder_cache.get(feature.identifier)
        if rows is None:
            raise RuntimeError(
                f"{region.modality} encoder rows for {feature.identifier} are not cached"
            )
        if id(feature) not in checked:
            if rows.ndim != 2 or rows.dtype != torch.bfloat16:
                raise ValueError("Gemma 4 encoder cache holds rank-2 BF16 rows")
            if rows.shape[0] != region.rows:
                raise ValueError(
                    f"{region.modality} has {rows.shape[0]} cached rows for "
                    f"{region.rows} placeholders"
                )
            checked[id(feature)] = rows
        else:
            rows = checked[id(feature)]
        output.append(
            (
                intersection.start - start,
                rows[
                    intersection.source_start : intersection.source_start
                    + intersection.stop
                    - intersection.start
                ],
            )
        )
    return output


def overrides(
    decoder: Decoder,
    request: CachedRequestState,
    encoder_cache: Mapping[str, torch.Tensor],
    start: int,
    stop: int,
) -> list[engine.decoder.EmbeddingOverride]:
    """Upload only the cached rows used by this prompt chunk to the decoder's device."""
    return [
        engine.decoder.EmbeddingOverride(
            offset,
            engine.HostTensor.from_dlpack(rows.detach().to(device="cpu").contiguous()).to_hbm(
                decoder.device
            ),
        )
        for offset, rows in spans(request, encoder_cache, start, stop)
    ]
