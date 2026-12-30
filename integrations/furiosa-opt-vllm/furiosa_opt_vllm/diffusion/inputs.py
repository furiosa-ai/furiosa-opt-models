"""The one request shape the engine compiles, and its operands of vLLM-Omni's transformer call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, NotRequired, Self, TypedDict

import torch

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import VideoTokenLayout

CHIPS: Final = 4
WIDTH: Final = 1344
HEIGHT: Final = 768
FRAMES: Final = 124
GRID: Final = (37, 24, 42)
VIDEO: Final = 0
AUDIO: Final = 2


@dataclass(frozen=True, slots=True, eq=False)
class Step:
    condition: torch.Tensor
    position: torch.Tensor
    time: torch.Tensor
    video: torch.Tensor
    audio: torch.Tensor
    selected: torch.Tensor
    video_mask: torch.Tensor
    audio_mask: torch.Tensor

    @classmethod
    def parse(
        cls,
        *,
        x: torch.Tensor,
        audio_x: torch.Tensor,
        img_position_ids: torch.Tensor,
        unique_timesteps: torch.Tensor,
        inverse_indices: torch.Tensor,
        token_tags: torch.Tensor,
        prompt_embeds: torch.Tensor,
        img_pos_info: Rows,
        audio_pos_info: Rows,
        text_pos_info: Rows,
        img_pos_for_infer_output_info: Rows,
        packed_seq_params: Packed,
        refiner_packed_seq_params: Packed,
        update_mask: torch.Tensor,
        update_audio_mask: torch.Tensor | None = None,
        skip_mask_out_condition: object = False,
        video_token_layout: VideoTokenLayout | None = None,
        rope_table: torch.Tensor | None = None,
    ) -> Self:
        if rope_table is not None:
            raise ValueError("prepared rope_table is unsupported; supply img_position_ids")
        if not isinstance(skip_mask_out_condition, bool):
            raise TypeError("skip_mask_out_condition must be a boolean")

        def tensor(value: torch.Tensor, dtype: torch.dtype, name: str) -> torch.Tensor:
            if value.device.type != "cpu" or value.dtype != dtype:
                raise ValueError(
                    f"{name} must be a host {str(dtype).removeprefix('torch.')} tensor"
                )
            return value

        def rows(info: Rows, name: str) -> torch.Tensor:
            indices = tensor(info["position_ids"], torch.int64, name).flatten()
            if (indices < 0).any():
                raise ValueError(f"{name} row indices must be nonnegative")
            return indices

        for name, value, dtype in (
            ("x", x, torch.float32),
            ("audio_x", audio_x, torch.float32),
            ("img_position_ids", img_position_ids, torch.float64),
            ("prompt_embeds", prompt_embeds, torch.bfloat16),
        ):
            tensor(value, dtype, name)
        size = x.shape[1] if x.ndim == 3 else 0
        if x.shape != (1, size, 96) or audio_x.shape != (1, size, 32):
            raise ValueError("x and audio_x must be [1, S, 96] and [1, S, 32] FP32")
        if img_position_ids.shape != (1, size, 3):
            raise ValueError("img_position_ids must be [1, S, 3] FP64")

        text = rows(text_pos_info, "text_pos_info")
        audio = rows(audio_pos_info, "audio_pos_info")
        video = rows(img_pos_info, "img_pos_info")
        if not len(video) or not len(audio):
            raise ValueError("video and audio row lists must be nonempty")
        live = torch.cat((text, audio, video))
        if packed_seq_params.get("num_requests", 1) != 1:
            raise ValueError("transformer accepts one request per call")
        if len(live) > size:
            raise ValueError(
                f"packed bounds: live rows {len(live)} exceed upstream sequence {size}"
            )

        def bounds(packed: Packed) -> list[int]:
            return tensor(packed["cu_seqlens_q"], torch.int32, "cu_seqlens_q").flatten().tolist()

        actual, expected = bounds(packed_seq_params), [0, len(live), size]
        if actual != expected:
            raise ValueError(f"packed bounds: actual {actual}, expected {expected} for one request")
        if packed_seq_params["max_seqlen_q"] != len(live):
            raise ValueError("packed max_seqlen_q must equal the live row count")
        refiner = refiner_packed_seq_params
        if bounds(refiner) != [0, len(text), len(text)] or refiner["max_seqlen_q"] != len(text):
            raise ValueError("refiner bounds must describe the single prompt")
        if (live >= size).any():
            raise ValueError("modality position_ids must index the upstream sequence")
        if video_token_layout is not None:
            spans = video_token_layout.video_spans
            if len(spans) > 1 or (spans and spans[0].role != "target"):
                raise ValueError("reference video spans are unsupported")
            start = spans[0].start if spans else video_token_layout.prefix_len
            grid = spans[0].latent_grid if spans else video_token_layout.latent_grid
            if grid != GRID or start != int(video[0]):
                raise ValueError(
                    f"video layout must describe {WIDTH}x{HEIGHT}, {FRAMES} frames "
                    + "with no reference spans"
                )

        shown = rows(img_pos_for_infer_output_info, "img_pos_for_infer_output_info")
        order = torch.full((size,), -1, dtype=torch.int64)
        order[video] = torch.arange(len(video))
        if (shown >= size).any() or (order[shown] < 0).any():
            raise ValueError("selected video output must index valid video rows")
        video_mask = tensor(update_mask, torch.bool, "update_mask").flatten()
        audio_mask = (
            torch.ones_like(audio, dtype=torch.bool)
            if update_audio_mask is None
            else tensor(update_audio_mask, torch.bool, "update_audio_mask").flatten()
        )
        if len(video_mask) != len(shown) or len(audio_mask) != len(audio):
            raise ValueError("update mask must cover selected rows")

        unique = tensor(unique_timesteps, torch.float32, "unique_timesteps").flatten()
        inverse = tensor(inverse_indices, torch.int64, "inverse_indices").flatten()
        tags = tensor(token_tags, torch.int64, "token_tags").flatten()
        if len(inverse) != size or len(tags) != size:
            raise ValueError("inverse_indices and token_tags must cover S rows")
        if not torch.isfinite(unique).all() or ((inverse < 0) | (inverse >= len(unique))).any():
            raise ValueError("inverse_indices must select finite unique_timesteps")
        times = unique[inverse]
        if ((tags[text] < 0) | (tags[text] > 1)).any() or any(
            (tags[indices] != tag).any() or (times[indices] != times[indices[0]]).any()
            for indices, tag in ((video, VIDEO), (audio, AUDIO))
        ):
            raise ValueError(
                "compiled transformer requires video/audio tags 0/2, encoder text tags 0 or 1, "
                + "and one timestep per media modality"
            )
        return cls(
            condition=prompt_embeds,
            position=img_position_ids[0, live],
            time=times[torch.stack((video[0], audio[0]))],
            video=x[0, video],
            audio=audio_x[0, audio],
            selected=order[shown],
            video_mask=video_mask | skip_mask_out_condition,
            audio_mask=audio_mask | skip_mask_out_condition,
        )

    def to_engine(self, device: engine.Device) -> engine.diffusion.Step:
        """The time and latents of this step on `device`, as the engine's denoiser takes them."""
        time, video, audio = (
            engine.Tensor.from_dlpack(values).to_device(device)
            for values in (self.time, self.video, self.audio)
        )
        return engine.diffusion.Step(
            time=time, latent=engine.diffusion.Latent.audio_video(video, audio)
        )


class Rows(TypedDict):
    position_ids: torch.Tensor


class Packed(TypedDict):
    cu_seqlens_q: torch.Tensor
    max_seqlen_q: int
    num_requests: NotRequired[int]
