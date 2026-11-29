"""Map cached SGLang encoder rows onto scheduled Gemma 4 prompt rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

import furiosa_opt_engine as engine
from furiosa_opt_engine.media import MediaSpanIndex

if TYPE_CHECKING:
    from furiosa_opt_sglang.decoder import Decoder


_INDEX = "_furiosa_opt_media_index"


class _Region(NamedTuple):
    start: int
    stop: int
    item: object
    row_start: int
    modality: str
    rows: int


def _index(request: object) -> MediaSpanIndex[_Region]:
    cached = getattr(request, _INDEX, None)
    if cached is not None:
        return cached

    multimodal = getattr(request, "multimodal_inputs", None)
    items = getattr(multimodal, "mm_items", ()) if multimodal is not None else ()
    regions: list[_Region] = []
    for item in items:
        modality = item.modality.name.lower()
        if modality not in {"image", "video", "audio"}:
            raise NotImplementedError(f"Gemma 4 consumes no {modality} encoder rows")
        source = 0
        offsets = item.offsets or ()
        expected_rows = sum(right - left + 1 for left, right in offsets)
        for left, right in offsets:
            count = right - left + 1
            regions.append(_Region(left, right + 1, item, source, modality, expected_rows))
            source += count

    cached = MediaSpanIndex(
        (region.start, region.stop, region.row_start, region) for region in regions
    )
    setattr(request, _INDEX, cached)
    return cached


def spans(request: object, start: int, stop: int) -> list[tuple[int, torch.Tensor]]:
    """The precomputed BF16 rows intersecting absolute prompt positions `[start, stop)`."""
    index = _index(request)
    output: list[tuple[int, torch.Tensor]] = []
    checked: dict[int, torch.Tensor] = {}
    for intersection in index.intersect(start, stop):
        region = intersection.value
        item = region.item
        rows = item.precomputed_embeddings
        if rows is None:
            raise RuntimeError(f"{region.modality} encoder rows are not cached")
        if id(item) not in checked:
            if not isinstance(rows, torch.Tensor) or rows.ndim != 2 or rows.dtype != torch.bfloat16:
                raise ValueError("Gemma 4 encoder cache holds rank-2 BF16 rows")
            if rows.shape[0] != region.rows:
                raise ValueError(
                    f"{region.modality} has {rows.shape[0]} cached rows for "
                    f"{region.rows} placeholder positions"
                )
            checked[id(item)] = rows
        else:
            rows = checked[id(item)]
        values = rows[
            intersection.source_start : intersection.source_start
            + intersection.stop
            - intersection.start
        ]
        if values.device.type != "cpu":
            values = values.cpu()
        output.append((intersection.start - start, values))
    return output


def overrides(
    decoder: Decoder, request: object, start: int, stop: int
) -> list[engine.decoder.EmbeddingOverride]:
    """Upload only encoder rows the current prompt chunk consumes."""
    return [
        engine.decoder.EmbeddingOverride(
            offset,
            engine.HostTensor.from_dlpack(values.contiguous()).to_hbm(decoder.device),
        )
        for offset, values in spans(request, start, stop)
    ]
