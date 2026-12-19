"""Prepare framework H3 transformer calls at the engine boundary."""

from __future__ import annotations

from collections.abc import Iterable
from operator import index
from typing import TYPE_CHECKING, SupportsIndex, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import furiosa_opt_engine as engine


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
    """Normalize H3 denoising metadata shared by serving frameworks."""
    import furiosa_opt_engine as engine

    video = _tensor(x, "float32", "x")
    audio = _tensor(audio_x, "float32", "audio_x")
    if (
        video.ndim != 3
        or audio.ndim != 3
        or video.shape[0] != 1
        or audio.shape[:2] != video.shape[:2]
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
    if not video_rows or not audio_rows:
        raise ValueError("video and audio row lists must be nonempty")

    try:
        requests = _field(packed_seq_params, "num_requests")
    except (AttributeError, TypeError):
        requests = 1
    if index(cast(SupportsIndex, requests)) != 1:
        raise ValueError("transformer accepts one request per call")
    bounds = _indices(_field(packed_seq_params, "cu_seqlens_q"), "int32", "packed bounds")
    live_rows = len(text_rows) + len(audio_rows) + len(video_rows)
    if len(bounds) != 3 or bounds != [0, live_rows, sequence]:
        raise ValueError("packed bounds must be [0, live rows, upstream sequence] for one request")
    if index(cast(SupportsIndex, _field(packed_seq_params, "max_seqlen_q"))) != live_rows:
        raise ValueError("packed max_seqlen_q must equal the live row count")
    text = len(text_rows)
    refiner = refiner_packed_seq_params
    if (
        _indices(_field(refiner, "cu_seqlens_q"), "int32", "refiner bounds") != [0, text, text]
        or index(cast(SupportsIndex, _field(refiner, "max_seqlen_q"))) != text
    ):
        raise ValueError("refiner bounds must describe the single prompt")

    inverse = _indices(inverse_indices, "int64", "inverse_indices")
    tags = cast(list[int], _tensor(token_tags, "int64", "token_tags").reshape(-1).tolist())
    if len(inverse) != sequence or len(tags) != sequence:
        raise ValueError("inverse_indices and token_tags must cover S rows")
    steps = _tensor(unique_timesteps, "float32", "unique_timesteps").reshape(-1)
    if not bool(np.isfinite(steps).all()) or any(at >= steps.size for at in inverse):
        raise ValueError("inverse_indices must select finite unique_timesteps")
    if any(row >= sequence for rows in (video_rows, audio_rows, text_rows) for row in rows):
        raise ValueError("modality position_ids must index the upstream sequence")
    timesteps = cast(list[float], steps.tolist())
    video_start = video_rows[0]
    times = timesteps[inverse[video_start]], timesteps[inverse[audio_rows[0]]]
    for positions_in_sequence, time, tag in (
        (video_rows, times[0], 0),
        (audio_rows, times[1], 2),
        (text_rows, times[0], 1),
    ):
        for row in positions_in_sequence:
            if tag == 1:
                valid = tags[row] in (0, 1)
            else:
                valid = tags[row] == tag and timesteps[inverse[row]] == time
            if not valid:
                raise ValueError(
                    "compiled transformer requires video/audio tags 0/2, encoder text tags "
                    + "0 or 1, and one timestep per media modality"
                )

    if rope_table is not None:
        raise ValueError("prepared rope_table is unsupported; supply img_position_ids")
    if not isinstance(skip_mask_out_condition, bool):
        raise TypeError("skip_mask_out_condition must be bool")

    def mask(value: object, count: int, name: str) -> list[bool]:
        flags = _tensor(value, "bool", name).reshape(-1)
        if flags.size != count:
            raise ValueError("update mask must cover selected rows")
        if skip_mask_out_condition:
            return [True] * count
        return cast(list[bool], flags.tolist())

    video_mask = mask(update_mask, len(selected_video), "update_mask")
    audio_mask = (
        [True] * len(audio_rows)
        if update_audio_mask is None
        else mask(update_audio_mask, len(audio_rows), "update_audio_mask")
    )

    if video_token_layout is not None:
        # Rust checks the fixed row count; only the framework metadata distinguishes grids
        # that could have the same product, and that grid does not cross the Rust boundary.
        spans = list(cast(Iterable[object], _field(video_token_layout, "video_spans")))
        if not spans:
            grid = _field(video_token_layout, "latent_grid")
            start = _field(video_token_layout, "prefix_len")
        elif len(spans) == 1:
            grid = _field(spans[0], "latent_grid")
            start = _field(spans[0], "start")
        else:
            raise ValueError("reference video spans are unsupported")
        if (
            tuple(cast(Iterable[int], grid)) != (37, 24, 42)
            or index(cast(SupportsIndex, start)) != video_start
        ):
            raise ValueError(
                "video layout must describe 1344x768, 124 frames with no reference spans"
            )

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
        times=times,
        text_rows=text_rows,
        audio_rows=audio_rows,
        video_rows=video_rows,
        selected_video=selected_video,
        bounds=bounds,
        video_mask=video_mask,
        audio_mask=audio_mask,
    )


def prepare_transformer(
    component: engine.minimax_h3.Transformer, *args: object, **kwargs: object
) -> engine.minimax_h3.PreparedStep:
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
            np.from_dlpack(value),  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
        )
    except (BufferError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a host {dtype} tensor") from error
    if array.dtype.name != dtype:
        raise ValueError(f"{name} must be a host {dtype} tensor")
    return array


def _indices(value: object, dtype: str, name: str) -> list[int]:
    data = cast(list[int], _tensor(value, dtype, name).reshape(-1).tolist())
    if any(row < 0 for row in data):
        raise ValueError(f"{name} row indices must be nonnegative")
    return data
