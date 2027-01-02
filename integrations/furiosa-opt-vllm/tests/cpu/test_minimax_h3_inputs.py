"""The framework's H3 transformer call, checked and turned into the engine's host operands."""

from __future__ import annotations

from typing import Any, Final

import pytest
import torch
from vllm_omni.diffusion.attention.backends.abstract import VideoTokenLayout, VideoTokenSpan

from furiosa_opt_vllm.diffusion.minimax_h3 import Step

GRID: Final = (37, 24, 42)


def ints(*values: int) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64)


def rows(*values: int) -> dict[str, torch.Tensor]:
    return {"position_ids": ints(*values)}


def packing(*bounds: int, longest: int, **fields: int) -> dict[str, object]:
    return {
        "cu_seqlens_q": torch.tensor(bounds, dtype=torch.int32),
        "max_seqlen_q": longest,
        **fields,
    }


@pytest.fixture
def call() -> dict[str, Any]:
    """One request of a text, an audio and two video rows, then a row of padding."""
    return {
        "x": torch.arange(5 * 96, dtype=torch.float32).reshape(1, 5, 96),
        "audio_x": -torch.arange(5 * 32, dtype=torch.float32).reshape(1, 5, 32),
        # A transposed view, as the framework's position tensors may be.
        "img_position_ids": torch.arange(15, dtype=torch.float64).reshape(1, 3, 5).transpose(1, 2),
        "prompt_embeds": torch.ones(1, 5120, dtype=torch.bfloat16),
        "unique_timesteps": torch.tensor([0.25, 0.75]),
        "inverse_indices": ints(0, 1, 0, 0, 0),
        "token_tags": ints(1, 2, 0, 0, 1),
        "update_mask": torch.tensor([False, True]),
        "text_pos_info": rows(0),
        "audio_pos_info": rows(1),
        "img_pos_info": rows(2, 3),
        "img_pos_for_infer_output_info": rows(2, 3),
        "packed_seq_params": packing(0, 4, 5, longest=4, num_requests=1),
        "refiner_packed_seq_params": packing(0, 1, 1, longest=1),
        "video_token_layout": VideoTokenLayout(prefix_len=2, latent_grid=GRID),
    }


def test_unpacks_each_modality(call: dict[str, Any]) -> None:
    """Each operand holds its modality's rows, positions in text, audio, video order, and the video
    and audio timesteps."""
    step = Step.parse(**call)
    assert step.time.tolist() == [0.25, 0.75]
    assert step.condition.dtype == torch.bfloat16
    assert torch.equal(step.video, call["x"][0, [2, 3]])
    assert torch.equal(step.audio, call["audio_x"][0, [1]])
    assert step.position.tolist() == [[0, 5, 10], [1, 6, 11], [2, 7, 12], [3, 8, 13]]
    assert (step.selected.tolist(), step.video_mask.tolist()) == ([0, 1], [False, True])
    assert step.audio_mask.tolist() == [True]


def test_keeps_selection_order_and_repeats(call: dict[str, Any]) -> None:
    """The framework reads the video rows it names, in its order, however often it names them."""
    call |= {
        "img_pos_for_infer_output_info": rows(3, 2, 3),
        "update_mask": torch.ones(3, dtype=torch.bool),
    }
    assert Step.parse(**call).selected.tolist() == [1, 0, 1]


def test_skips_masks_on_request(call: dict[str, Any]) -> None:
    """`skip_mask_out_condition` updates every row, whatever the masks leave out."""
    call["update_audio_mask"] = torch.tensor([False])
    assert Step.parse(**call).audio_mask.tolist() == [False]
    step = Step.parse(**call, skip_mask_out_condition=True)
    assert (step.video_mask.tolist(), step.audio_mask.tolist()) == ([True, True], [True])


def test_takes_a_call_without_a_request_count(call: dict[str, Any]) -> None:
    """The framework leaves out the count of a call that holds one request."""
    call["packed_seq_params"] = packing(0, 4, 5, longest=4)
    assert Step.parse(**call).position.shape == (4, 3)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"x": torch.zeros(1, 5, 95)}, "x and audio_x must be [1, S, 96]"),
        ({"audio_x": torch.zeros(1, 5, 31)}, "x and audio_x must be [1, S, 96]"),
        ({"x": torch.zeros(1, 5, 96, dtype=torch.float64)}, "x must be a host float32 tensor"),
        (
            {"img_position_ids": torch.zeros(1, 5, 2, dtype=torch.float64)},
            "img_position_ids must be [1, S, 3] FP64",
        ),
        (
            {"prompt_embeds": torch.zeros(1, 5120)},
            "prompt_embeds must be a host bfloat16 tensor",
        ),
        ({"rope_table": object()}, "prepared rope_table is unsupported"),
        ({"audio_pos_info": rows()}, "video and audio row lists must be nonempty"),
        ({"audio_pos_info": rows(-1)}, "audio_pos_info row indices must be nonnegative"),
        ({"text_pos_info": rows(5)}, "modality position_ids must index the upstream sequence"),
        (
            {"packed_seq_params": packing(0, 4, 5, longest=4, num_requests=2)},
            "transformer accepts one request per call",
        ),
        (
            {"packed_seq_params": packing(0, 3, 5, longest=4)},
            "packed bounds: actual [0, 3, 5], expected [0, 4, 5] for one request",
        ),
        (
            {"text_pos_info": rows(0, 0, 0)},
            "packed bounds: live rows 6 exceed upstream sequence 5",
        ),
        (
            {"packed_seq_params": packing(0, 4, 5, longest=5)},
            "packed max_seqlen_q must equal the live row count",
        ),
        (
            {"refiner_packed_seq_params": packing(0, 1, 2, longest=1)},
            "refiner bounds must describe the single prompt",
        ),
        ({"token_tags": ints(1, 2, 0)}, "inverse_indices and token_tags must cover S rows"),
        ({"token_tags": ints(1, 0, 0, 0, 1)}, "requires video/audio tags 0/2"),
        ({"inverse_indices": ints(0, 1, 0, 1, 0)}, "one timestep per media modality"),
        ({"inverse_indices": ints(2, 1, 0, 0, 0)}, "must select finite unique_timesteps"),
        (
            {"unique_timesteps": torch.tensor([0.25, torch.inf])},
            "must select finite unique_timesteps",
        ),
        # A row past the sequence, and a sequence row of another modality.
        ({"img_pos_for_infer_output_info": rows(5, 2)}, "must index valid video rows"),
        ({"img_pos_for_infer_output_info": rows(0, 2)}, "must index valid video rows"),
        (
            {"update_mask": torch.ones(3, dtype=torch.bool), "skip_mask_out_condition": True},
            "update mask must cover selected rows",
        ),
        (
            {"update_audio_mask": torch.ones(2, dtype=torch.bool)},
            "update mask must cover selected rows",
        ),
        (
            {
                "video_token_layout": VideoTokenLayout(
                    video_spans=(
                        VideoTokenSpan(0, GRID, "reference"),
                        VideoTokenSpan(2, GRID, "target"),
                    )
                )
            },
            "reference video spans are unsupported",
        ),
        (
            {"video_token_layout": VideoTokenLayout(prefix_len=3, latent_grid=GRID)},
            "video layout must describe 1344x768, 124 frames with no reference spans",
        ),
    ],
)
def test_refuses_a_call(call: dict[str, Any], change: dict[str, object], reason: str) -> None:
    with pytest.raises(ValueError) as refused:
        _ = Step.parse(**call | change)
    assert reason in str(refused.value)


def test_refuses_a_mistyped_flag(call: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match="skip_mask_out_condition must be a boolean"):
        _ = Step.parse(**call, skip_mask_out_condition=1)
