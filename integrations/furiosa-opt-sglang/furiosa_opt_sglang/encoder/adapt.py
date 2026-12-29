"""Translate a processor's media features into SGLang's encoder items and engine encoder inputs."""

from __future__ import annotations

import asyncio
import functools
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

import torch
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper

# A patch position's coordinates, both -1 where the row is padding.
COORDINATES: Final = 2
# The frames SGLang samples of a video whose processor names no count.
FRAMES: Final = 32


@dataclass(frozen=True, slots=True)
class EncoderResult:
    """Fields SGLang's encoder server reads from an encoder preprocessing result."""

    mm_inputs: Mapping[str, object]
    grid_thw: torch.Tensor
    token_counts: list[int]


@dataclass(frozen=True, slots=True)
class Item:
    """One media item's processor rows, padding included, and the fields SGLang keeps beside it."""

    rows: torch.Tensor
    fields: dict[str, torch.Tensor]
    # The rows that are no padding, each of which embeds one token.
    live: int
    grid: torch.Tensor


class Positioned:
    """A processor whose patch rows carry position IDs, -1 where a row is padding."""

    architectures = ("Gemma4UnifiedForConditionalGeneration",)
    model_types = ("gemma4_unified",)

    async def preprocess(
        self, preprocessor: EncoderPreprocessor, items: Sequence[object], modality: Modality
    ) -> EncoderResult | None:
        """The items' processor output as SGLang reads it, or None to leave them to SGLang.

        SGLang's own preprocessing assumes conventional grids and token formulas."""
        match modality:
            case Modality.IMAGE:
                inputs = await preprocessor._process_image_items(items, None)
            case Modality.VIDEO:
                inputs = await _process_videos(preprocessor, items)
            case Modality.AUDIO:
                inputs = await preprocessor._process_audio_items(items, None)
            case _:
                return None
        return split(inputs, modality)

    def prepare_vision(
        self,
        item: MultimodalDataItem,
        modality: Literal["image", "video"],
        width: int,
        device: engine.Device,
    ) -> engine.encoder.Image:
        positions = getattr(item, f"{modality}_position_ids").reshape(-1, COORDINATES)
        live = _live(positions)
        rows = item.feature.reshape(-1, width)[live]
        return engine.encoder.Image(_upload(rows, device), positions[live].tolist())

    def prepare_audio(
        self, item: MultimodalDataItem, width: int, device: engine.Device
    ) -> engine.encoder.Clip:
        rows = item.feature.reshape(-1, width)[item.feature_attention_mask.flatten().bool()]
        return engine.encoder.Clip(_upload(rows, device))


ADAPTERS: Final = (Positioned(),)


def adapter_for(architectures: Sequence[str]) -> Positioned:
    """The processor adapter of one of the checkpoint's `architectures`."""
    for adapter in ADAPTERS:
        if not set(adapter.architectures).isdisjoint(architectures):
            return adapter
    raise NotImplementedError(
        f"no SGLang encoder input adapter is registered for architectures {tuple(architectures)}"
    )


def split(inputs: Mapping[str, object], modality: Modality) -> EncoderResult:
    """The positioned processor output `inputs` as one item for each entry of its first axis."""
    match modality:
        case Modality.IMAGE:
            feature, grid = "pixel_values", "image_grid_thw"
            items = _visual(inputs, feature, "image", ("items", "patches"))
        case Modality.VIDEO:
            feature, grid = "pixel_values_videos", "video_grid_thw"
            items = _visual(inputs, feature, "video", ("videos", "frames", "patches"))
        case Modality.AUDIO:
            feature, grid = "input_features", "audio_feature_lens_raw"
            items = _audio(inputs, feature)
        case _:
            raise ValueError(f"a positioned processor returns no {modality} items")
    return _result(inputs, modality, feature, grid, items)


def _visual(
    inputs: Mapping[str, object], feature: str, kind: str, axes: tuple[str, ...]
) -> list[Item]:
    name = f"{kind}_position_ids"
    features, positions = torch.as_tensor(inputs[feature]), torch.as_tensor(inputs[name])
    # SGLang checks grid and token counts, but not that patch rows align with their positions.
    if features.ndim != len(axes) + 1 or positions.shape != (*features.shape[:-1], COORDINATES):
        layout = ", ".join(axes)
        raise ValueError(
            f"positioned {kind} processor must return matching [{layout}, width] and "
            f"[{layout}, {COORDINATES}] tensors; got "
            f"{tuple(features.shape)} and {tuple(positions.shape)}"
        )
    # SGLang slices rows by grid products, which this processor exposes only by its axes.
    *frames, patches = features.shape[1:-1]
    grid = torch.tensor([[*(frames or [1]), 1, patches]])
    return [
        Item(rows.flatten(end_dim=-2), {name: xy}, int(_live(xy).sum()), grid)
        for rows, xy in zip(features, positions.flatten(1, -2), strict=True)
    ]


def _audio(inputs: Mapping[str, object], feature: str) -> list[Item]:
    name = "feature_attention_mask"
    features, masks = torch.as_tensor(inputs[feature]), torch.as_tensor(inputs[name])
    if features.ndim != 3 or features.shape[:2] != masks.shape:
        raise ValueError(
            "audio processor must return matching [clips, frames, width] "
            f"and [clips, frames] tensors; got {tuple(features.shape)} and {tuple(masks.shape)}"
        )
    masks = masks.bool()
    return [
        Item(rows, {name: mask}, live, torch.tensor([live]))
        for rows, mask, live in zip(features, masks, masks.sum(dim=-1).tolist(), strict=True)
    ]


def _result(
    inputs: Mapping[str, object],
    modality: Modality,
    feature: str,
    grid: str,
    items: list[Item],
) -> EncoderResult:
    from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput

    # SGLang refuses an empty item list here, before any item tensors join.
    output = EncoderPreprocessOutput(
        inputs,
        mm_items=[
            MultimodalDataItem(
                modality=modality,
                feature=item.rows,
                model_specific_data=item.fields | {grid: item.grid},
            )
            for item in items
        ],
    )
    output[feature] = torch.cat([item.rows for item in items])
    output[grid] = grids = torch.cat([item.grid for item in items])
    return EncoderResult(output, grids, [item.live for item in items])


async def _process_videos(
    preprocessor: EncoderPreprocessor, items: Sequence[object]
) -> Mapping[str, object]:
    """Use Gemma's SGLang frame sampling before its Hugging Face video processor."""
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper

    processor = preprocessor.video_processor
    if processor is None:
        raise ValueError("No video processor available")
    loaded = await preprocessor._flatten_and_load_data_by_modality(items, Modality.VIDEO)
    with ExitStack() as decoders:
        for video in loaded:
            if isinstance(video, VideoDecoderWrapper):
                _ = decoders.callback(video.close)
        videos = [
            _sample_video(video, processor) if isinstance(video, VideoDecoderWrapper) else video
            for video in loaded
        ]
        return await asyncio.get_running_loop().run_in_executor(
            preprocessor.preproc_executor,
            functools.partial(processor, videos=videos, do_sample_frames=False),
        )


def _sample_video(video: VideoDecoderWrapper, processor: object) -> torch.Tensor:
    """Sample a SGLang video decoder as its Gemma 4 processor does."""
    total, count = len(video), getattr(processor, "num_frames", FRAMES)
    step = max(1.0, total / count)
    indices = torch.arange(0, total, step).int().tolist()
    return torch.from_numpy(video.get_frames_at(indices)).permute(0, 3, 1, 2).contiguous()


def _upload(rows: torch.Tensor, device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    return engine.Tensor.from_dlpack(rows.to(torch.bfloat16)).to_device(device)


def _live(positions: torch.Tensor) -> torch.Tensor:
    return ~(positions == -1).all(dim=-1)
