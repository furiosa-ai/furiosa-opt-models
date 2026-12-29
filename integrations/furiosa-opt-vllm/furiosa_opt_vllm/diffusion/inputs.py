"""The MiniMax H3 profile the engine serves, and its operands of a framework transformer call."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING, Final, SupportsIndex, TypeVar, cast

import numpy as np
import torch

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

Scalar = TypeVar("Scalar", bound=np.generic)
Integer = TypeVar("Integer", np.int32, np.int64)

CHIPS: Final = 4
# The one video shape the engine compiles, and its grid of latent frames, height and width.
WIDTH: Final = 1344
HEIGHT: Final = 768
FRAMES: Final = 124
GRID: Final = (37, 24, 42)
# The tag of each media modality's rows; an encoder text row takes 0 or 1.
VIDEO: Final = 0
AUDIO: Final = 2


@dataclass(frozen=True, slots=True, eq=False)
class PreparedStep:
    """Checked unpacked H3 operands on host, with framework output selection and masks."""

    time: engine.Tensor[engine.host.Dram]
    condition: engine.Tensor[engine.host.Dram]
    video: engine.Tensor[engine.host.Dram]
    audio: engine.Tensor[engine.host.Dram]
    position: engine.Tensor[engine.host.Dram]
    # The video rows the framework reads, and which rows of each modality it updates.
    selected: NDArray[np.int64]
    video_mask: NDArray[np.bool_]
    audio_mask: NDArray[np.bool_]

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
        video = torch.from_dlpack(output.video.to_host(device))[torch.from_numpy(self.selected)]
        audio = torch.from_dlpack(output.audio.to_host(device))
        return (
            torch.where(torch.from_numpy(self.video_mask)[:, None], video, 0.0),
            torch.where(torch.from_numpy(self.audio_mask)[:, None], audio, 0.0),
        )


class Conditioning:
    """The metadata of the latest request on the device, which its denoising steps share."""

    def __init__(self) -> None:
        # Host copies of the condition and positions the metadata was packed from.
        self._prompt: tuple[NDArray[np.generic], ...] = ()
        self._metadata: engine.diffusion.Metadata[engine.device.Dram] | None = None

    def prepare(
        self,
        step: PreparedStep,
        denoiser: engine.diffusion.Denoiser[engine.device.Dram],
        device: engine.Device,
    ) -> engine.diffusion.Metadata[engine.device.Dram]:
        """The metadata of the request of `step`, placed on `device` at its first step."""
        # A BF16 condition widens into its own memory, which the framework cannot rewrite.
        prompt = step.condition.numpy(), step.position.numpy()
        if self._metadata is None or not all(map(np.array_equal, prompt, self._prompt)):
            # The pipeline reserves device memory for one request's metadata.
            self._metadata = None
            self._metadata = denoiser.metadata(step.input(device)).to_device(device)
            self._prompt = prompt
        return self._metadata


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
        ValueError: A tensor has another shape or dtype, or the call is not one FL2VA request of
            the compiled video shape.
        TypeError: `skip_mask_out_condition` is not a boolean.
    """
    if rope_table is not None:
        raise ValueError("prepared rope_table is unsupported; supply img_position_ids")
    if not isinstance(skip_mask_out_condition, (bool, np.bool_)):
        raise TypeError("skip_mask_out_condition must be a boolean")
    video, audio = _array(x, np.float32, "x"), _array(audio_x, np.float32, "audio_x")
    sequence = video.shape[1] if video.ndim == 3 else 0
    if video.shape != (1, sequence, 96) or audio.shape != (1, sequence, 32):
        raise ValueError("x and audio_x must be [1, S, 96] and [1, S, 32] FP32")
    positions = _array(img_position_ids, np.float64, "img_position_ids")
    if positions.shape != (1, sequence, 3):
        raise ValueError("img_position_ids must be [1, S, 3] FP64")
    condition = engine.Tensor.from_dlpack(prompt_embeds)
    if condition.dtype != "bfloat16":
        raise ValueError("prompt_embeds must be a host bfloat16 tensor")

    text_rows = _rows(text_pos_info, "text_pos_info")
    audio_rows = _rows(audio_pos_info, "audio_pos_info")
    video_rows = _rows(img_pos_info, "img_pos_info")
    if not len(video_rows) or not len(audio_rows):
        raise ValueError("video and audio row lists must be nonempty")
    packed = np.concatenate([text_rows, audio_rows, video_rows])
    _check_packing(packed_seq_params, len(packed), sequence)
    _check_refiner(refiner_packed_seq_params, len(text_rows))
    if (packed >= sequence).any():
        raise ValueError("modality position_ids must index the upstream sequence")
    if video_token_layout is not None:
        _check_layout(video_token_layout, int(video_rows[0]))

    shown = _rows(img_pos_for_infer_output_info, "img_pos_for_infer_output_info")
    if not np.isin(shown, video_rows).all():
        raise ValueError("selected video output must index valid video rows")
    order = np.empty(sequence, dtype=np.int64)
    order[video_rows] = np.arange(len(video_rows))
    video_mask = _array(update_mask, np.bool_, "update_mask").reshape(-1)
    audio_mask = (
        np.ones(len(audio_rows), dtype=np.bool_)
        if update_audio_mask is None
        else _array(update_audio_mask, np.bool_, "update_audio_mask").reshape(-1)
    )
    if len(video_mask) != len(shown) or len(audio_mask) != len(audio_rows):
        raise ValueError("update mask must cover selected rows")

    times = _row_times(unique_timesteps, inverse_indices, sequence)
    tags = _array(token_tags, np.int64, "token_tags").reshape(-1)
    if len(tags) != sequence:
        raise ValueError("inverse_indices and token_tags must cover S rows")
    if not (
        np.isin(tags[text_rows], (0, 1)).all()
        and all(
            (tags[rows] == tag).all() and (times[rows] == times[rows[0]]).all()
            for rows, tag in ((video_rows, VIDEO), (audio_rows, AUDIO))
        )
    ):
        raise ValueError(
            "compiled transformer requires video/audio tags 0/2, encoder text tags 0 or 1, "
            + "and one timestep per media modality"
        )
    return PreparedStep(
        time=_host(times[[video_rows[0], audio_rows[0]]]),
        condition=condition,
        video=_host(video[0, video_rows]),
        audio=_host(audio[0, audio_rows]),
        position=_host(positions[0, packed]),
        selected=order[shown],
        video_mask=video_mask | bool(skip_mask_out_condition),
        audio_mask=audio_mask | bool(skip_mask_out_condition),
    )


def _check_packing(params: object, live: int, sequence: int) -> None:
    """Refuse packed rows but one request's `live` ones, then padding up to `sequence`."""
    # The framework may leave the count out of a call that holds one request.
    if _field(params, "num_requests", 1) != 1:
        raise ValueError("transformer accepts one request per call")
    if live > sequence:
        raise ValueError(f"packed bounds: live rows {live} exceed upstream sequence {sequence}")
    bounds, expected = _bounds(params), [0, live, sequence]
    if bounds != expected:
        raise ValueError(f"packed bounds: actual {bounds}, expected {expected} for one request")
    if _index(params, "max_seqlen_q") != live:
        raise ValueError("packed max_seqlen_q must equal the live row count")


def _check_refiner(params: object, text: int) -> None:
    """Refuse refiner rows but the one prompt's `text` ones."""
    if _bounds(params) != [0, text, text] or _index(params, "max_seqlen_q") != text:
        raise ValueError("refiner bounds must describe the single prompt")


def _check_layout(layout: object, first: int) -> None:
    """Refuse a video but one of the compiled shape whose rows start at row `first`."""
    spans = cast("Sequence[object]", _field(layout, "video_spans"))
    if len(spans) > 1:
        raise ValueError("reference video spans are unsupported")
    # A layout without spans describes its one video itself.
    video, start = (spans[0], "start") if spans else (layout, "prefix_len")
    grid = tuple(cast("Sequence[int]", _field(video, "latent_grid")))
    if grid != GRID or _index(video, start) != first:
        raise ValueError(
            f"video layout must describe {WIDTH}x{HEIGHT}, {FRAMES} frames with no reference spans"
        )


def _row_times(steps: object, inverse: object, sequence: int) -> NDArray[np.float32]:
    """The timestep of each row of the upstream sequence."""
    unique = _array(steps, np.float32, "unique_timesteps").reshape(-1)
    rows = _indices(inverse, np.int64, "inverse_indices")
    if len(rows) != sequence:
        raise ValueError("inverse_indices and token_tags must cover S rows")
    if not np.isfinite(unique).all() or (rows >= len(unique)).any():
        raise ValueError("inverse_indices must select finite unique_timesteps")
    return unique[rows]


def _host(value: NDArray[np.generic]) -> engine.Tensor[engine.host.Dram]:
    return engine.Tensor.from_dlpack(np.ascontiguousarray(value))


def _field(value: object, name: str, *default: object) -> object:
    """Field `name` of a framework record, a mapping or an object, or `default` without one."""
    if isinstance(value, Mapping):
        return value.get(name, *default) if default else value[name]
    return getattr(value, name, *default)


def _index(value: object, name: str) -> int:
    return index(cast("SupportsIndex", _field(value, name)))


def _bounds(params: object) -> list[int]:
    return _indices(_field(params, "cu_seqlens_q"), np.int32, "cu_seqlens_q").tolist()


def _rows(info: object, name: str) -> NDArray[np.int64]:
    return _indices(_field(info, "position_ids"), np.int64, name)


def _indices(value: object, dtype: type[Integer], name: str) -> NDArray[Integer]:
    rows = _array(value, dtype, name).reshape(-1)
    if (rows < 0).any():
        raise ValueError(f"{name} row indices must be nonnegative")
    return rows


def _array(value: object, dtype: type[Scalar], name: str) -> NDArray[Scalar]:
    """The framework's tensor `value` as host memory of `dtype`, without a copy."""
    refusal = f"{name} must be a host {np.dtype(dtype).name} tensor"
    if not isinstance(value, (torch.Tensor, np.ndarray)):
        raise ValueError(refusal)
    try:
        array = np.from_dlpack(value)
    except (BufferError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(refusal) from error
    if array.dtype != dtype:
        raise ValueError(refusal)
    return array.astype(dtype, copy=False)
