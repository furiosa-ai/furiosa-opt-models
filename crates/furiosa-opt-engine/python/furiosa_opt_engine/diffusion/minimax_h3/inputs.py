"""Prepare framework H3 transformer calls at the engine boundary."""

from __future__ import annotations

from collections.abc import Iterable
from operator import index
from typing import TYPE_CHECKING, Any, Protocol, SupportsIndex, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import furiosa_opt_engine as engine


class DLPackObject(Protocol):
    """A host tensor that can export a DLPack capsule to NumPy."""

    def __dlpack__(self, stream: int | None = None) -> Any: ...


class TransformerInputs(TypedDict):
    prompt: engine.HostTensor
    video: engine.HostTensor
    audio: engine.HostTensor
    positions: engine.HostTensor
    times: tuple[float, float]
    text_rows: list[int]
    audio_rows: list[int]
    video_rows: list[int]
    selected_video: list[int]
    bounds: list[int]
    video_mask: list[bool]
    audio_mask: list[bool]


def transformer_inputs(
    *,
    x: object,
    audio_x: object,
    img_position_ids: object,
    unique_timesteps: object,
    inverse_indices: object,
    update_mask: object,
    token_tags: object,
    prompt_embeds: object,
    img_pos_info: object,
    audio_pos_info: object,
    text_pos_info: object,
    img_pos_for_infer_output_info: object,
    packed_seq_params: object,
    refiner_packed_seq_params: object,
    update_audio_mask: object | None = None,
    skip_mask_out_condition: object = False,
    video_token_layout: object | None = None,
    rope_table: object | None = None,
) -> TransformerInputs:
    """Extract framework containers and hand H3 contract checks to opt-engine."""
    import furiosa_opt_engine as engine

    video = _tensor(x, "float32", "x")
    audio = _tensor(audio_x, "float32", "audio_x")
    if (
        video.ndim != 3
        or audio.ndim != 3
        or video.shape[0] != 1
        or audio.shape[:2] != video.shape[:2]
        or video.shape[2] != 96
        or audio.shape[2] != 32
    ):
        raise ValueError("x and audio_x must be [1, S, 96] and [1, S, 32] FP32")
    sequence = index(cast(SupportsIndex, video.shape[1]))
    positions = _tensor(img_position_ids, "float64", "img_position_ids")
    if positions.shape != (1, sequence, 3):
        raise ValueError("img_position_ids must be [1, S, 3] FP64")
    prompt = engine.HostTensor.from_dlpack(prompt_embeds)
    if prompt.dtype != "bfloat16":
        raise ValueError("prompt_embeds must be a host bfloat16 tensor")

    def rows(info: object, name: str) -> list[int]:
        return _indices(_field(info, "position_ids"), "int64", name)

    text_rows = rows(text_pos_info, "text_pos_info")
    audio_rows = rows(audio_pos_info, "audio_pos_info")
    video_rows = rows(img_pos_info, "img_pos_info")
    selected_video = rows(img_pos_for_infer_output_info, "img_pos_for_infer_output_info")
    requests = (
        packed_seq_params.get("num_requests", 1)
        if isinstance(packed_seq_params, dict)
        else getattr(packed_seq_params, "num_requests", 1)
    )
    bounds = _indices(_field(packed_seq_params, "cu_seqlens_q"), "int32", "packed bounds")
    refiner = refiner_packed_seq_params
    inverse = _indices(inverse_indices, "int64", "inverse_indices")
    tags = cast(list[int], _tensor(token_tags, "int64", "token_tags").reshape(-1).tolist())
    steps = _tensor(unique_timesteps, "float32", "unique_timesteps").reshape(-1)
    video_mask = cast(list[bool], _tensor(update_mask, "bool", "update_mask").reshape(-1).tolist())
    audio_mask = (
        None
        if update_audio_mask is None
        else cast(
            list[bool], _tensor(update_audio_mask, "bool", "update_audio_mask").reshape(-1).tolist()
        )
    )

    video_layout = None
    if video_token_layout is not None:
        spans = list(cast(Iterable[object], _field(video_token_layout, "video_spans")))
        if not spans:
            grid = _field(video_token_layout, "latent_grid")
            start = _field(video_token_layout, "prefix_len")
        elif len(spans) == 1:
            grid = _field(spans[0], "latent_grid")
            start = _field(spans[0], "start")
        else:
            grid, start = [], 0
        video_layout = (
            list(cast(Iterable[int], grid)),
            index(cast(SupportsIndex, start)),
            len(spans),
        )

    metadata = {
        "sequence": sequence,
        "text_rows": text_rows,
        "audio_rows": audio_rows,
        "video_rows": video_rows,
        "selected_video": selected_video,
        "bounds": bounds,
        "max_seqlen_q": index(cast(SupportsIndex, _field(packed_seq_params, "max_seqlen_q"))),
        "requests": index(cast(SupportsIndex, requests)),
        "refiner_bounds": _indices(_field(refiner, "cu_seqlens_q"), "int32", "refiner bounds"),
        "refiner_max_seqlen_q": index(cast(SupportsIndex, _field(refiner, "max_seqlen_q"))),
        "unique_timesteps": cast(list[float], steps.tolist()),
        "inverse_indices": inverse,
        "token_tags": tags,
        "video_update_mask": video_mask,
        "audio_update_mask": audio_mask,
        "skip_mask_out_condition": skip_mask_out_condition,
        "video_layout": video_layout,
        "has_rope_table": rope_table is not None,
    }
    normalized = cast(dict[str, object], engine.diffusion.minimax_h3.normalize_metadata(metadata))

    def host(value: NDArray[np.generic]) -> engine.HostTensor:
        try:
            return engine.HostTensor.from_dlpack(cast("object", value))
        except BufferError:
            # NumPy before versioned DLPack cannot export its read-only borrowed views.
            if value.flags.writeable:
                raise
            return engine.HostTensor.from_dlpack(cast("object", value.copy()))

    return TransformerInputs(
        prompt=prompt,
        video=host(video[0]),
        audio=host(audio[0]),
        positions=host(positions[0]),
        times=cast(tuple[float, float], normalized["times"]),
        text_rows=cast(list[int], normalized["text_rows"]),
        audio_rows=cast(list[int], normalized["audio_rows"]),
        video_rows=cast(list[int], normalized["video_rows"]),
        selected_video=cast(list[int], normalized["selected_video"]),
        bounds=cast(list[int], normalized["bounds"]),
        video_mask=cast(list[bool], normalized["video_mask"]),
        audio_mask=cast(list[bool], normalized["audio_mask"]),
    )


def prepare_transformer(
    component: engine.diffusion.minimax_h3.Transformer, *args: object, **kwargs: object
) -> engine.diffusion.minimax_h3.PreparedStep:
    """Normalize a framework's native H3 call and prepare the engine-owned step."""
    if args:
        raise TypeError("transformer takes forward keyword arguments")
    return component.prepare(**transformer_inputs(**kwargs))


def _field(value: object, name: str) -> object:
    if isinstance(value, dict):
        if name not in value:
            raise TypeError(f"missing {name}")
        return cast("object", value[name])
    return cast("object", getattr(value, name))


def _tensor(value: object, dtype: str, name: str) -> NDArray[np.generic]:
    try:
        array = cast(
            "NDArray[np.generic]",
            np.from_dlpack(cast(DLPackObject, value)),
        )
    except (BufferError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a host {dtype} tensor") from error
    if array.dtype.name != dtype:
        raise ValueError(f"{name} must be a host {dtype} tensor")
    return array


def _indices(value: object, dtype: str, name: str) -> list[int]:
    data = cast(list[int], _tensor(value, dtype, name).reshape(-1).tolist())
    if any(row < 0 for row in data):
        raise ValueError(f"{name} row indices must be nonnegative")
    return data
