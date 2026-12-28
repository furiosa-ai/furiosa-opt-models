"""Translate a processor's media features into SGLang's encoder items and engine encoder inputs."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Mapping, Sequence, Sized
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Protocol, cast

import torch

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Executor

    from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper

POSITION_COMPONENTS: Final = 2
DEFAULT_VIDEO_FRAME_COUNT: Final = 32


class PreprocessResult(Protocol):
    """SGLang's fields shared by processor adapters and the encoder server."""

    mm_inputs: Mapping[str, object]
    grid_thw: Sized
    token_counts: list[int]


class EncoderPreprocessor(Protocol):
    """The pinned SGLang preprocessor surface used by encoder adapters."""

    model_type: str
    video_processor: Callable[..., Mapping[str, object]] | None
    preproc_executor: Executor | None

    async def _process_image_items(
        self, items: Sequence[object], model_preprocessor: object
    ) -> Mapping[str, object]: ...

    async def _process_audio_items(
        self, items: Sequence[object], model_preprocessor: object
    ) -> Mapping[str, object]: ...

    async def _flatten_and_load_data_by_modality(
        self, items: Sequence[object], modality: Modality
    ) -> Sequence[object]: ...


class Adapter(Protocol):
    """A model's processor contract at the SGLang boundary."""

    architectures: ClassVar[tuple[str, ...]]
    model_types: ClassVar[tuple[str, ...]]

    async def preprocess_encoder_items(
        self, preprocessor: EncoderPreprocessor, items: Sequence[object], modality: Modality
    ) -> PreprocessResult | None:
        """The items' processor output as SGLang reads it, or None to leave them to SGLang."""
        ...

    def prepare_vision(
        self,
        item: MultimodalDataItem,
        modality: Literal["image", "video"],
        input_width: int,
        device: engine.Device,
    ) -> engine.encoder.Image: ...

    def prepare_audio(
        self, item: MultimodalDataItem, input_width: int, device: engine.Device
    ) -> engine.encoder.Clip: ...


@dataclass(slots=True)
class EncoderResult:
    """Fields SGLang's encoder server reads from an encoder preprocessing result."""

    mm_inputs: Mapping[str, object]
    grid_thw: torch.Tensor
    token_counts: list[int]


class Positioned:
    """A processor whose patch rows carry position IDs, -1 where a row is padding."""

    architectures = ("Gemma4UnifiedForConditionalGeneration",)
    model_types = ("gemma4_unified",)

    async def preprocess_encoder_items(
        self, preprocessor: EncoderPreprocessor, items: Sequence[object], modality: Modality
    ) -> EncoderResult | None:
        """Adapt position-based processor output to SGLang's grid-based EPD API."""
        from sglang.srt.managers.schedule_batch import Modality as SGLangModality

        # Generic preprocessing assumes conventional grids and token formulas; keep per-item
        # positions and live row counts while EPD still checks item/grid and output counts.
        match modality:
            case SGLangModality.IMAGE:
                inputs = await preprocessor._process_image_items(items, None)
                return _visual_result(
                    inputs, modality, "pixel_values", ("items", "patches"), "image"
                )
            case SGLangModality.VIDEO:
                inputs = await _process_videos(preprocessor, items)
                return _visual_result(
                    inputs,
                    modality,
                    "pixel_values_videos",
                    ("videos", "frames", "patches"),
                    "video",
                )
            case SGLangModality.AUDIO:
                inputs = await preprocessor._process_audio_items(items, None)
                return _audio_result(inputs, modality)
            case _:
                return None

    def prepare_vision(
        self,
        item: MultimodalDataItem,
        modality: Literal["image", "video"],
        input_width: int,
        device: engine.Device,
    ) -> engine.encoder.Image:
        # EncoderPreprocessOutput preserves items normalized by _visual_result.
        positions = getattr(item, f"{modality}_position_ids")
        rows, xy = _vision_rows(item.feature, positions, input_width)
        return engine.encoder.Image(_upload(rows, device), xy.tolist())

    def prepare_audio(
        self, item: MultimodalDataItem, input_width: int, device: engine.Device
    ) -> engine.encoder.Clip:
        # EncoderPreprocessOutput preserves feature/mask alignment checked by _audio_result.
        rows = _audio_rows(item.feature, item.feature_attention_mask, input_width)
        return engine.encoder.Clip(_upload(rows, device))


ADAPTERS: Final[tuple[type[Adapter], ...]] = (Positioned,)
ARCHITECTURES: Final[Mapping[str, type[Adapter]]] = MappingProxyType(
    {name: adapter for adapter in ADAPTERS for name in adapter.architectures}
)
MODEL_TYPES: Final[Mapping[str, type[Adapter]]] = MappingProxyType(
    {name: adapter for adapter in ADAPTERS for name in adapter.model_types}
)


def adapter_for(architectures: Sequence[str]) -> Adapter:
    """The processor adapter of one of the checkpoint's `architectures`."""
    for architecture in architectures:
        if (adapter := ARCHITECTURES.get(architecture)) is not None:
            return adapter()
    raise NotImplementedError(
        f"no SGLang encoder input adapter is registered for architectures {tuple(architectures)}"
    )


def _visual_result(
    inputs: Mapping[str, object],
    modality: Modality,
    feature_key: str,
    axes: tuple[str, ...],
    kind: Literal["image", "video"],
) -> EncoderResult:
    """One EPD item for each entry of the processor's first axis, its later `axes` flattened."""
    position_key = f"{kind}_position_ids"
    features = _processor_tensor(inputs, feature_key)
    positions = _processor_tensor(inputs, position_key)
    # EPD checks grid/token counts, but cannot verify processor rows align with position IDs.
    if (
        features.ndim != len(axes) + 1
        or positions.ndim != len(axes) + 1
        or positions.shape[-1] != POSITION_COMPONENTS
        or features.shape[:-1] != positions.shape[:-1]
    ):
        layout = ", ".join(axes)
        raise ValueError(
            f"positioned {kind} processor must return matching [{layout}, width] and "
            f"[{layout}, {POSITION_COMPONENTS}] tensors; got "
            f"{tuple(features.shape)} and {tuple(positions.shape)}"
        )
    # EPD slices rows by grid products, which this processor exposes only via position IDs.
    *frames, patches = features.shape[1:-1]
    grid = torch.tensor([[*(frames or [1]), 1, patches]], dtype=torch.long)

    def item(rows: torch.Tensor, xy: torch.Tensor) -> tuple[torch.Tensor, dict[str, object], int]:
        xy = xy.reshape(-1, POSITION_COMPONENTS).contiguous()
        live = int((~_padding_positions(xy)).sum())
        return rows.reshape(-1, features.shape[-1]).contiguous(), {position_key: xy}, live

    items = [item(rows, xy) for rows, xy in zip(features, positions, strict=True)]
    return _result(inputs, modality, feature_key, f"{kind}_grid_thw", [(*i, grid) for i in items])


def _audio_result(inputs: Mapping[str, object], modality: Modality) -> EncoderResult:
    features = _processor_tensor(inputs, "input_features")
    masks = _processor_tensor(inputs, "feature_attention_mask")
    # SGLang derives audio_feature_lens_raw from feature_attention_mask.sum(-1); use that same mask
    # as the row-count source instead of rechecking the copied length metadata.
    if features.ndim != 3 or masks.ndim != 2 or features.shape[:2] != masks.shape:
        raise ValueError(
            "audio processor must return matching [clips, frames, width] "
            f"and [clips, frames] tensors; got {tuple(features.shape)} and {tuple(masks.shape)}"
        )
    items = [
        (rows.contiguous(), {"feature_attention_mask": mask}, count, torch.tensor([count]))
        for rows, mask in zip(features, masks.to(torch.bool), strict=True)
        for count in (int(mask.sum()),)
    ]
    return _result(inputs, modality, "input_features", "audio_feature_lens_raw", items)


def _result(
    inputs: Mapping[str, object],
    modality: Modality,
    feature_key: str,
    grid_key: str,
    items: Sequence[tuple[torch.Tensor, dict[str, object], int, torch.Tensor]],
) -> EncoderResult:
    """SGLang's result over `items`: the rows, model-specific fields, live rows and grid of each."""
    from sglang.srt.managers.schedule_batch import MultimodalDataItem
    from sglang.srt.multimodal.encoder_preprocessing import EncoderPreprocessOutput

    rows, fields, counts, grids = zip(*items, strict=True) if items else ((), (), (), ())
    # Let SGLang enforce its non-empty item contract before concatenating item tensors.
    output = EncoderPreprocessOutput(
        inputs,
        mm_items=[
            MultimodalDataItem(
                modality=modality, feature=row, model_specific_data={**field, grid_key: grid}
            )
            for row, field, grid in zip(rows, fields, grids, strict=True)
        ],
    )
    output[feature_key] = torch.cat(rows)
    output[grid_key] = grid = torch.cat(grids)
    return EncoderResult(mm_inputs=output, grid_thw=grid, token_counts=list(counts))


def _processor_tensor(inputs: Mapping[str, object], key: str) -> torch.Tensor:
    return torch.as_tensor(cast(torch.Tensor, inputs[key])).detach().cpu()


async def _process_videos(
    preprocessor: EncoderPreprocessor, items: Sequence[object]
) -> Mapping[str, object]:
    """Use Gemma's SGLang frame sampling before its Hugging Face video processor."""
    from sglang.srt.managers.schedule_batch import Modality as SGLangModality
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper

    video_processor = preprocessor.video_processor
    if video_processor is None:
        raise ValueError("No video processor available")

    loaded = await preprocessor._flatten_and_load_data_by_modality(items, SGLangModality.VIDEO)
    try:
        videos = [
            _sample_video(video, video_processor)
            if isinstance(video, VideoDecoderWrapper)
            else video
            for video in loaded
        ]
        result = await asyncio.get_running_loop().run_in_executor(
            preprocessor.preproc_executor,
            functools.partial(video_processor, videos=videos, do_sample_frames=False),
        )
    except BaseException as error:
        if close_errors := _close_videos(loaded):
            raise error from close_errors
        raise
    if close_errors := _close_videos(loaded):
        raise close_errors
    return result


def _close_videos(videos: Sequence[object]) -> ExceptionGroup[Exception] | None:
    """Close every loaded video, collecting failures so cleanup never masks earlier work."""
    errors = []
    for video in videos:
        try:
            close = getattr(video, "close", None)
            if callable(close):
                close()
        except Exception as error:
            errors.append(error)
    if errors:
        return ExceptionGroup("failed to close video decoders", errors)
    return None


def _sample_video(video: VideoDecoderWrapper, processor: object) -> torch.Tensor:
    """Sample a SGLang video decoder as Gemma4SGLangProcessor does."""
    total = len(video)
    num_frames = getattr(processor, "num_frames", DEFAULT_VIDEO_FRAME_COUNT)
    indices = (
        list(range(total))
        if total <= num_frames
        else torch.arange(0, total, total / num_frames).int().tolist()
    )
    frames = video.get_frames_at(indices)
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


def _upload(rows: torch.Tensor, device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    return engine.Tensor.from_dlpack(rows.to(dtype=torch.bfloat16)).to_device(device)


def _vision_rows(
    features: object, positions: object, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = _rows(features, width)
    xy = _rows(positions, POSITION_COMPONENTS)
    padding = _padding_positions(xy)
    return rows[~padding], xy[~padding]


def _padding_positions(positions: torch.Tensor) -> torch.Tensor:
    return (positions == -1).all(dim=-1)


def _audio_rows(features: object, mask: object, width: int) -> torch.Tensor:
    return _rows(features, width)[_rows(mask, 1).reshape(-1).to(torch.bool)]


def _rows(value: object, width: int) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu()
    return tensor.reshape(-1, width)
