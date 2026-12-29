"""The MiniMax H3 profile the engine serves, and its operands of a framework transformer call."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from operator import index
from typing import Any, Final, Protocol, SupportsIndex, TypedDict, cast

import numpy as np
import torch
from numpy.typing import NDArray

import furiosa_opt_models as engine

CHIPS: Final = 4
COMPONENTS: Final = ("transformer", "text_encoder", "video_vae", "audio_vae")
REVISION: Final = "42ed227ee7df40d41602854ae760620d6eb651fe"
# The one video shape the engine compiles.
WIDTH: Final = 1344
HEIGHT: Final = 768
FRAMES: Final = 124
FPS: Final = 24


class DLPackObject(Protocol):
    """A host tensor that can export a DLPack capsule to NumPy."""

    def __dlpack__(self, stream: int | None = None) -> Any: ...


class Metadata(TypedDict):
    """One denoising call's metadata, out of the framework's containers."""

    sequence: int
    text_rows: list[int]
    audio_rows: list[int]
    video_rows: list[int]
    selected_video: list[int]
    bounds: list[int]
    max_seqlen_q: int
    requests: int
    refiner_bounds: list[int]
    refiner_max_seqlen_q: int
    unique_timesteps: list[float]
    inverse_indices: list[int]
    token_tags: list[int]
    video_update_mask: list[bool]
    audio_update_mask: list[bool] | None
    skip_mask_out_condition: object
    # The latent grid, the first video row and the number of reference spans.
    video_layout: tuple[list[int], int, int] | None
    has_rope_table: bool


class NormalizedMetadata(TypedDict):
    """The effective times, output selection and masks of one checked H3 step."""

    selected_video: list[int]
    times: tuple[float, float]
    video_mask: list[bool]
    audio_mask: list[bool]


@dataclass(frozen=True, slots=True)
class PreparedStep:
    """Checked unpacked H3 operands on host, with framework output selection and masks."""

    time: engine.Tensor[engine.host.Dram]
    condition: engine.Tensor[engine.host.Dram]
    video: engine.Tensor[engine.host.Dram]
    audio: engine.Tensor[engine.host.Dram]
    position: engine.Tensor[engine.host.Dram]
    video_indices: list[int]
    video_mask: list[bool]
    audio_mask: list[bool]

    def prompt(self) -> tuple[bytes, bytes]:
        """The bytes of what the denoising steps of one request share."""
        return bytes(memoryview(self.condition)), bytes(memoryview(self.position))

    def input(self, device: engine.Device) -> engine.diffusion.Input:
        """The request's prompt, its condition uploaded to `device`."""
        return engine.diffusion.Input(
            condition=self.condition.to_device(device), position=self.position
        )

    def to_device(self, device: engine.Device) -> engine.diffusion.Step:
        """Upload this step's time and unpacked latents to `device`."""
        latent = engine.diffusion.Latent.audio_video(
            self.video.to_device(device), self.audio.to_device(device)
        )
        return engine.diffusion.Step(time=self.time.to_device(device), latent=latent)

    def select(
        self, output: engine.diffusion.Output, device: engine.Device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Download step velocities from `device`, then apply framework row selection and masks."""
        if output.audio is None:
            raise ValueError("H3 denoiser returned no audio velocity tensor")
        video = torch.from_dlpack(output.video.to_host(device))
        audio = torch.from_dlpack(output.audio.to_host(device))
        selected = video[self.video_indices] if self.video_indices else video[:0]
        video_mask = torch.tensor(self.video_mask, dtype=torch.bool).unsqueeze(1)
        out_video = torch.where(video_mask, selected, torch.zeros_like(selected))
        audio_mask = torch.tensor(self.audio_mask, dtype=torch.bool).unsqueeze(1)
        out_audio = torch.where(audio_mask, audio, torch.zeros_like(audio))
        return out_video, out_audio


class Conditioning:
    """The metadata of the latest request on the device, which its denoising steps share."""

    def __init__(self) -> None:
        self._prompt: tuple[bytes, bytes] | None = None
        self._metadata: engine.diffusion.Metadata[engine.device.Dram] | None = None

    def of(
        self,
        step: PreparedStep,
        denoiser: engine.diffusion.Denoiser[engine.device.Dram],
        device: engine.Device,
    ) -> engine.diffusion.Metadata[engine.device.Dram]:
        """The metadata of the request of `step`, placed on `device` at its first step."""
        prompt = step.prompt()
        if self._metadata is None or prompt != self._prompt:
            # The pipeline reserves device memory for one request's metadata.
            self._metadata = None
            self._metadata = denoiser.metadata(step.input(device)).to_device(device)
            self._prompt = prompt
        return self._metadata


def normalize_metadata(metadata: Metadata) -> NormalizedMetadata:
    """Check the single-request FL2VA contract and derive effective times and output masks.

    Raises:
        ValueError: A field is missing or breaks the contract.
        TypeError: `skip_mask_out_condition` is not a boolean.
    """
    for name in Metadata.__annotations__:
        if name not in metadata:
            raise ValueError(f"missing {name}")
    skip_masks = metadata["skip_mask_out_condition"]
    if not isinstance(skip_masks, (bool, np.bool_)):
        raise TypeError("skip_mask_out_condition must be a boolean")
    sequence = metadata["sequence"]
    text_rows, audio_rows = metadata["text_rows"], metadata["audio_rows"]
    video_rows, selected_video = metadata["video_rows"], metadata["selected_video"]

    if metadata["requests"] != 1:
        raise ValueError("transformer accepts one request per call")
    if not video_rows or not audio_rows:
        raise ValueError("video and audio row lists must be nonempty")
    live_rows = len(text_rows) + len(audio_rows) + len(video_rows)
    if live_rows > sequence:
        raise ValueError(
            f"packed bounds: live rows {live_rows} exceed upstream sequence {sequence}"
        )
    bounds, expected = metadata["bounds"], [0, live_rows, sequence]
    if bounds != expected:
        raise ValueError(f"packed bounds: actual {bounds}, expected {expected} for one request")
    if metadata["max_seqlen_q"] != live_rows:
        raise ValueError("packed max_seqlen_q must equal the live row count")
    text = len(text_rows)
    if metadata["refiner_bounds"] != [0, text, text] or metadata["refiner_max_seqlen_q"] != text:
        raise ValueError("refiner bounds must describe the single prompt")

    steps, inverse = metadata["unique_timesteps"], metadata["inverse_indices"]
    tags = metadata["token_tags"]
    if len(inverse) != sequence or len(tags) != sequence:
        raise ValueError("inverse_indices and token_tags must cover S rows")
    if not all(map(isfinite, steps)) or any(not 0 <= step < len(steps) for step in inverse):
        raise ValueError("inverse_indices must select finite unique_timesteps")
    if any(not 0 <= row < sequence for row in (*text_rows, *audio_rows, *video_rows)):
        raise ValueError("modality position_ids must index the upstream sequence")
    if not set(selected_video) <= set(video_rows):
        raise ValueError("selected video output must index valid video rows")
    if metadata["has_rope_table"]:
        raise ValueError("prepared rope_table is unsupported; supply img_position_ids")

    video_time = steps[inverse[video_rows[0]]]
    audio_time = steps[inverse[audio_rows[0]]]
    if (
        any(tags[row] != 0 or steps[inverse[row]] != video_time for row in video_rows)
        or any(tags[row] != 2 or steps[inverse[row]] != audio_time for row in audio_rows)
        or any(tags[row] not in (0, 1) for row in text_rows)
    ):
        raise ValueError(
            "compiled transformer requires video/audio tags 0/2, encoder text tags 0 or 1, "
            + "and one timestep per media modality"
        )
    if metadata["video_layout"] is not None:
        grid, start, spans = metadata["video_layout"]
        if spans > 1:
            raise ValueError("reference video spans are unsupported")
        if grid != [37, 24, 42] or start != video_rows[0]:
            raise ValueError(
                f"video layout must describe {WIDTH}x{HEIGHT}, {FRAMES} frames with no reference "
                "spans"
            )

    video_mask, audio_mask = metadata["video_update_mask"], metadata["audio_update_mask"]
    if audio_mask is None:
        audio_mask = [True] * len(audio_rows)
    if len(video_mask) != len(selected_video) or len(audio_mask) != len(audio_rows):
        raise ValueError("update mask must cover selected rows")
    return NormalizedMetadata(
        selected_video=selected_video,
        times=(video_time, audio_time),
        video_mask=[True] * len(video_mask) if skip_masks else video_mask,
        audio_mask=[True] * len(audio_mask) if skip_masks else audio_mask,
    )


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
) -> PreparedStep:
    """The unpacked host operands and output selection of a framework's native H3 call.

    Raises:
        ValueError: A tensor has another shape or dtype, or the metadata breaks the contract
            `normalize_metadata` checks.
    """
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
    sequence = video.shape[1]
    positions = _tensor(img_position_ids, "float64", "img_position_ids")
    if positions.shape != (1, sequence, 3):
        raise ValueError("img_position_ids must be [1, S, 3] FP64")
    prompt = engine.Tensor.from_dlpack(prompt_embeds)
    if prompt.dtype != "bfloat16":
        raise ValueError("prompt_embeds must be a host bfloat16 tensor")

    def rows(info: object, name: str) -> list[int]:
        return _indices(_field(info, "position_ids"), "int64", name)

    text_rows = rows(text_pos_info, "text_pos_info")
    audio_rows = rows(audio_pos_info, "audio_pos_info")
    video_rows = rows(img_pos_info, "img_pos_info")
    packed, refiner = packed_seq_params, refiner_packed_seq_params
    requests = (
        packed.get("num_requests", 1)
        if isinstance(packed, dict)
        else getattr(packed, "num_requests", 1)
    )

    video_layout = None
    if video_token_layout is not None:
        spans = list(cast(Iterable[object], _field(video_token_layout, "video_spans")))
        grid, start = [], 0
        if len(spans) <= 1:
            # A layout without spans describes its one video itself.
            video_span, first = (spans[0], "start") if spans else (video_token_layout, "prefix_len")
            grid = list(cast(Iterable[int], _field(video_span, "latent_grid")))
            start = _index(video_span, first)
        video_layout = grid, start, len(spans)

    normalized = normalize_metadata(
        Metadata(
            sequence=sequence,
            text_rows=text_rows,
            audio_rows=audio_rows,
            video_rows=video_rows,
            selected_video=rows(img_pos_for_infer_output_info, "img_pos_for_infer_output_info"),
            bounds=_indices(_field(packed, "cu_seqlens_q"), "int32", "packed bounds"),
            max_seqlen_q=_index(packed, "max_seqlen_q"),
            requests=index(cast(SupportsIndex, requests)),
            refiner_bounds=_indices(_field(refiner, "cu_seqlens_q"), "int32", "refiner bounds"),
            refiner_max_seqlen_q=_index(refiner, "max_seqlen_q"),
            unique_timesteps=_list(unique_timesteps, "float32", "unique_timesteps"),
            inverse_indices=_indices(inverse_indices, "int64", "inverse_indices"),
            token_tags=_list(token_tags, "int64", "token_tags"),
            video_update_mask=_list(update_mask, "bool", "update_mask"),
            audio_update_mask=(
                None
                if update_audio_mask is None
                else _list(update_audio_mask, "bool", "update_audio_mask")
            ),
            skip_mask_out_condition=skip_mask_out_condition,
            video_layout=video_layout,
            has_rope_table=rope_table is not None,
        )
    )

    def host(value: NDArray[np.generic]) -> engine.Tensor[engine.host.Dram]:
        contiguous = np.ascontiguousarray(value)
        try:
            return engine.Tensor.from_dlpack(cast("object", contiguous))
        except BufferError:
            # NumPy before versioned DLPack cannot export its read-only borrowed views.
            if contiguous.flags.writeable:
                raise
            return engine.Tensor.from_dlpack(cast("object", contiguous.copy()))

    row_to_index = {row: position for position, row in enumerate(video_rows)}
    return PreparedStep(
        time=host(np.array(normalized["times"], dtype=np.float32)),
        condition=prompt,
        video=host(video[0, video_rows]),
        audio=host(audio[0, audio_rows]),
        position=host(positions[0, [*text_rows, *audio_rows, *video_rows]]),
        video_indices=[row_to_index[row] for row in normalized["selected_video"]],
        video_mask=normalized["video_mask"],
        audio_mask=normalized["audio_mask"],
    )


def _field(value: object, name: str) -> object:
    if isinstance(value, dict):
        if name not in value:
            raise TypeError(f"missing {name}")
        return cast("object", value[name])
    return cast("object", getattr(value, name))


def _index(value: object, name: str) -> int:
    return index(cast(SupportsIndex, _field(value, name)))


def _tensor(value: object, dtype: str, name: str) -> NDArray[np.generic]:
    try:
        array: NDArray[np.generic] = np.from_dlpack(cast(DLPackObject, value))
    except (BufferError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a host {dtype} tensor") from error
    if array.dtype.name != dtype:
        raise ValueError(f"{name} must be a host {dtype} tensor")
    return array


def _list(value: object, dtype: str, name: str) -> list[Any]:
    return _tensor(value, dtype, name).reshape(-1).tolist()


def _indices(value: object, dtype: str, name: str) -> list[int]:
    data = _list(value, dtype, name)
    if any(row < 0 for row in data):
        raise ValueError(f"{name} row indices must be nonnegative")
    return data
