"""The one request shape the engine compiles, and its operands of SGLang's transformer call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Self, TypedDict

import torch

CHIPS: Final = 4
COMPONENTS: Final = ("transformer", "text_encoder", "video_vae", "audio_vae")
REVISION: Final = "42ed227ee7df40d41602854ae760620d6eb651fe"
# The one video shape the engine compiles.
WIDTH: Final = 1344
HEIGHT: Final = 768
FRAMES: Final = 124
FPS: Final = 24
SAMPLE_RATE: Final = 32_000
# The token tags of the rows a video and an audio latent take.
VIDEO: Final = 0
AUDIO: Final = 2


class Rows(TypedDict):
    """The sequence rows one modality takes."""

    position_ids: torch.Tensor


class Packed(TypedDict):
    """The bounds of the requests packed into one sequence."""

    cu_seqlens_q: torch.Tensor
    max_seqlen_q: int


@dataclass(frozen=True, slots=True)
class Step:
    """One request's denoising step: its prompt, unpacked latents and their two timesteps."""

    condition: torch.Tensor
    # The coordinates of the text, audio and video rows, in this order.
    position: torch.Tensor
    # The video's timestep, then the audio's.
    time: torch.Tensor
    video: torch.Tensor
    audio: torch.Tensor
    # The video rows SGLang reads back, in its order.
    selected: list[int]

    @classmethod
    def parse(
        cls,
        *,
        x: torch.Tensor,
        audio_x: torch.Tensor,
        img_position_ids: torch.Tensor,
        unique_timesteps: torch.Tensor,
        inverse_indices: torch.Tensor,
        block_token_tags: torch.Tensor,
        prompt_embeds: torch.Tensor,
        img_pos_info: Rows,
        audio_pos_info: Rows,
        text_pos_info: Rows,
        img_pos_for_infer_output_info: Rows,
        packed_seq_params: Packed,
        refiner_packed_seq_params: Packed,
        skip_mask_out_condition: bool,
    ) -> Self:
        """Unpack SGLang's transformer call, refusing any but one text-to-video request.

        Raises:
            ValueError: An operand has another shape or dtype, or the packing is not one request's.
        """
        size = x.shape[1] if x.ndim == 3 else 0
        for name, value, shape, dtype in (
            ("x", x, (1, size, 96), torch.float32),
            ("audio_x", audio_x, (1, size, 32), torch.float32),
            ("img_position_ids", img_position_ids, (1, size, 3), torch.float32),
            ("inverse_indices", inverse_indices, (size,), torch.int64),
            ("block_token_tags", block_token_tags, (size,), torch.int64),
            ("prompt_embeds", prompt_embeds, tuple(prompt_embeds.shape), torch.bfloat16),
        ):
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(
                    f"{name} must be {list(shape)} {dtype}, not {list(value.shape)} {value.dtype}"
                )
        if not skip_mask_out_condition:
            raise ValueError("requires skip_mask_out_condition, as no row conditions the video")

        text, audio, video = (
            info["position_ids"] for info in (text_pos_info, audio_pos_info, img_pos_info)
        )
        live = torch.cat((text, audio, video))
        if not len(video) or not len(audio):
            raise ValueError("video and audio row lists must be nonempty")
        if ((live < 0) | (live >= size)).any():
            raise ValueError("modality position_ids must index the packed sequence")
        for name, packed, bounds in (
            ("packed_seq_params", packed_seq_params, [0, len(live), size]),
            ("refiner_packed_seq_params", refiner_packed_seq_params, [0, len(text), len(text)]),
        ):
            actual = packed["cu_seqlens_q"].tolist()
            if actual != bounds or packed["max_seqlen_q"] != bounds[1]:
                raise ValueError(f"{name} must bound one request by {bounds}, not {actual}")

        # Row of the sequence -> row of the unpacked video.
        unpacked = {row: index for index, row in enumerate(video.tolist())}
        selected = img_pos_for_infer_output_info["position_ids"].tolist()
        if not unpacked.keys() >= set(selected):
            raise ValueError("selected video output must index valid video rows")

        if ((inverse_indices < 0) | (inverse_indices >= len(unique_timesteps))).any():
            raise ValueError("inverse_indices must select unique_timesteps")
        times = unique_timesteps[inverse_indices]
        for rows, tag in ((video, VIDEO), (audio, AUDIO)):
            if (block_token_tags[rows] != tag).any() or (times[rows] != times[rows[0]]).any():
                raise ValueError(f"rows tagged {tag} must share one modality and one timestep")
        return cls(
            condition=prompt_embeds,
            # Widening restores the engine's operand type, not the precision SGLang cast away.
            position=img_position_ids[0, live].to(torch.float64),
            time=times[torch.stack((video[0], audio[0]))],
            video=x[0, video],
            audio=audio_x[0, audio],
            selected=[unpacked[row] for row in selected],
        )
