"""Encode Qwen3-ASR audio and replace its scheduled placeholder rows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import furiosa_opt_engine as engine

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

    from furiosa_opt_sglang.runner import Runner


def prepare(runner: Runner, request: Req) -> None:
    """Cache each audio item's engine rows until SGLang releases this request slot."""
    decoder = runner.model.loaded.core
    media, media_weights = decoder.media, decoder.media_weights
    if request.multimodal_inputs is None:
        return
    items = [item for item in request.multimodal_inputs.mm_items if item.is_audio()]
    if not items:
        return
    if media is None or media_weights is None:
        raise RuntimeError("the Qwen3-ASR audio encoder is not loaded")
    slot = request.kv.req_pool_idx
    if slot is None:
        raise RuntimeError("SGLang must allocate a request slot before audio encoding")
    if slot in runner.audio:
        return

    encoded: list[tuple[list[tuple[int, int]], engine.HbmTensor]] = []
    for item in items:
        if item.feature is None or not item.offsets:
            raise ValueError("Qwen3-ASR audio needs features and placeholder offsets")
        feature_mask = getattr(item, "feature_attention_mask", None)
        if feature_mask is None:
            raise ValueError("Qwen3-ASR audio needs a feature attention mask")
        features = torch.as_tensor(item.feature)
        if features.ndim == 3 and features.shape[0] == 1:
            features = features[0]
        if features.ndim != 2 or features.shape[0] != 128:
            raise ValueError("Qwen3-ASR audio features must have shape [128, frames]")

        mask = torch.as_tensor(feature_mask).reshape(-1).bool()
        if mask.numel() != features.shape[1]:
            raise ValueError("Qwen3-ASR audio mask length differs from its feature frames")
        frames = features[:, mask].transpose(0, 1).contiguous().to(torch.bfloat16)
        host = engine.HostTensor.from_dlpack(frames.detach()).to_hbm(decoder.device)
        (rows,) = media.audio(media_weights, [engine.encoder.Audio(host)])
        offsets = [(int(start), int(end)) for start, end in item.offsets]
        expected = sum(end - start + 1 for start, end in offsets)
        if rows.shape[0] != expected:
            raise ValueError(
                f"Qwen3-ASR audio has {rows.shape[0]} embedding rows for {expected} placeholders"
            )
        encoded.append((offsets, rows))
    if encoded:
        runner.audio[slot] = encoded


def overrides(
    runner: Runner,
    request: engine.decoder.Request,
    slot: int | None,
    count: int,
) -> list[tuple[int, engine.HbmTensor]]:
    """The overlap of a scheduled request chunk and its absolute audio placeholder spans."""
    if slot is None:
        return []
    start, stop = request.cached, request.cached + count
    result: list[tuple[int, engine.HbmTensor]] = []
    for spans, rows in runner.audio.get(slot, ()):
        for destination, source_start, source_stop in intersections(spans, start, stop):
            result.append((destination, rows[source_start:source_stop]))
    return result


def intersections(
    spans: list[tuple[int, int]], start: int, stop: int
) -> list[tuple[int, int, int]]:
    """Map each inclusive absolute placeholder span's overlap to destination and row offsets.

    The result entries are `(destination, source_start, source_stop)`; source offsets index the
    concatenated encoded rows and the stop is exclusive. A scheduler may split an audio placeholder
    across prefill chunks, so every chunk gets only the corresponding rows.
    """
    if start < 0 or stop < start:
        raise ValueError(f"invalid scheduled token interval [{start}, {stop})")
    result: list[tuple[int, int, int]] = []
    source = 0
    previous = -1
    for first, last in spans:
        if first < 0 or last < first or first <= previous:
            raise ValueError(f"invalid or overlapping audio placeholder span ({first}, {last})")
        low, high = max(first, start), min(last + 1, stop)
        if low < high:
            result.append((low - start, source + low - first, source + high - first))
        source += last - first + 1
        previous = last
    return result
