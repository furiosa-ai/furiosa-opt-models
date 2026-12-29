"""SGLang's packed H3 transformer calls become the engine's operands, or name what refuses them."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    denoise_loop,
    packed_sequence,
)

from furiosa_opt_sglang.diffusion.inputs import Step

TEXT = 3


@pytest.fixture
def call() -> dict[str, Any]:
    """The transformer call SGLang packs for a text-to-video request with distinct latents."""
    packed = packed_sequence.minimax_h3_packed_sequence(
        text_len=TEXT,
        latent_t=2,
        latent_h=4,
        latent_w=4,
        audio_t=3,
        include_keyframe_cond=False,
    )
    branch = denoise_loop.MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.randn((TEXT, 5120), dtype=torch.bfloat16),
        token_tags=packed["token_tags"],
        device=torch.device("cpu"),
    )
    (timesteps,) = branch.prepare_timestep_plan(
        video_timesteps=[0.75],
        audio_timesteps=[0.25],
        imgvid_cond_noise_aug=0.0,
        audio_ref_cond_noise_aug=0.0,
    )
    call = branch.forward_kwargs(
        video_rows=torch.randn((len(packed["img_pos"]), 96)),
        audio_rows=torch.randn((len(packed["audio_pos"]), 32)),
        step_timesteps=timesteps,
    )
    # The adapter drops the operands the engine computes itself.
    for name in ("update_mask", "block_combined_indices", "local_embedding_layout"):
        del call[name]
    return call


def test_unpacks_the_framework_call(call: dict[str, Any]) -> None:
    """Each operand holds its modality's rows, and the positions follow the engine's row order."""
    step = Step.parse(**call)
    text, video, audio = (
        call[name]["position_ids"] for name in ("text_pos_info", "img_pos_info", "audio_pos_info")
    )
    assert torch.equal(step.condition, call["prompt_embeds"])
    assert torch.equal(step.video, call["x"][0, video])
    assert torch.equal(step.audio, call["audio_x"][0, audio])
    assert step.time.tolist() == [0.75, 0.25]
    assert step.position.dtype == torch.float64
    expected = call["img_position_ids"][0, torch.cat((text, audio, video))]
    assert torch.equal(step.position, expected.double())


def test_selects_video_rows_in_the_framework_order(call: dict[str, Any]) -> None:
    rows = call["img_pos_info"]["position_ids"]
    call["img_pos_for_infer_output_info"] = {"position_ids": rows[[3, 1, 3]]}
    assert Step.parse(**call).selected == [3, 1, 3]


def rows(*values: int) -> dict[str, torch.Tensor]:
    return {"position_ids": torch.tensor(values, dtype=torch.int64)}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"x": torch.zeros((1, 16, 95))}, "x must be"),
        ({"x": torch.zeros((16, 96))}, "x must be"),
        ({"audio_x": torch.zeros((1, 1, 32))}, "audio_x must be"),
        ({"img_position_ids": torch.zeros((1, 1, 3))}, "img_position_ids must be"),
        ({"inverse_indices": torch.zeros(1, dtype=torch.int64)}, "inverse_indices must be"),
        ({"block_token_tags": torch.zeros(1, dtype=torch.int64)}, "block_token_tags must be"),
        ({"prompt_embeds": torch.zeros((TEXT, 5120))}, "prompt_embeds must be"),
        ({"skip_mask_out_condition": False}, "requires skip_mask_out_condition"),
        ({"audio_pos_info": rows()}, "must be nonempty"),
        ({"text_pos_info": rows(1 << 20)}, "must index the packed sequence"),
        ({"text_pos_info": rows(0)}, "packed_seq_params must bound one request"),
        ({"img_pos_for_infer_output_info": rows(0)}, "must index valid video rows"),
        ({"unique_timesteps": torch.zeros(1)}, "must select unique_timesteps"),
    ],
)
def test_refuses_other_calls(call: dict[str, Any], change: dict[str, object], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _ = Step.parse(**(call | change))


def test_refuses_refiner_bounds_of_another_prompt(call: dict[str, Any]) -> None:
    call["refiner_packed_seq_params"]["max_seqlen_q"] = TEXT + 1
    with pytest.raises(ValueError, match="refiner_packed_seq_params must bound one request"):
        _ = Step.parse(**call)


@pytest.mark.parametrize("operand", ["block_token_tags", "inverse_indices"])
def test_refuses_rows_of_mixed_modality_or_time(call: dict[str, Any], operand: str) -> None:
    """The engine takes one tag and one timestep a modality."""
    changed = call[operand].clone()
    row = call["img_pos_info"]["position_ids"][-1]
    changed[row] = 1 - changed[row]
    with pytest.raises(ValueError, match="must share one modality and one timestep"):
        _ = Step.parse(**(call | {operand: changed}))
