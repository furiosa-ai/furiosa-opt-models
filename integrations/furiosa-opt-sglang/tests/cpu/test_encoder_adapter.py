"""Gemma 4's processor outputs become SGLang encoder items, or are refused by their layout."""

from __future__ import annotations

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality
from sglang.srt.multimodal.encoder_preprocessing import get_encoder_preprocessed_items

from furiosa_opt_sglang.encoder.inputs import adapter_for, split

# Two media items each, as Transformers' processors batch and pad them.
IMAGES = {
    "pixel_values": torch.arange(24).reshape(2, 4, 3),
    "image_position_ids": torch.tensor(
        [[[0, 0], [0, 1], [-1, -1], [-1, -1]], [[1, 0], [1, 1], [1, 2], [-1, -1]]]
    ),
}
VIDEOS = {
    "pixel_values_videos": torch.arange(24).reshape(2, 2, 2, 3),
    "video_position_ids": torch.tensor(
        [[[[0, 0], [-1, -1]], [[1, 0], [1, 1]]], [[[0, 0], [0, 1]], [[1, 0], [1, 1]]]]
    ),
}
CLIPS = {
    "input_features": torch.arange(24).reshape(2, 4, 3),
    "feature_attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]),
}


@pytest.mark.parametrize(
    ("inputs", "modality", "feature", "field", "counts", "grid"),
    [
        (
            IMAGES,
            Modality.IMAGE,
            "pixel_values",
            "image_position_ids",
            [2, 3],
            [[1, 1, 4], [1, 1, 4]],
        ),
        (
            VIDEOS,
            Modality.VIDEO,
            "pixel_values_videos",
            "video_position_ids",
            [3, 4],
            [[2, 1, 2], [2, 1, 2]],
        ),
        (CLIPS, Modality.AUDIO, "input_features", "feature_attention_mask", [3, 2], [3, 2]),
    ],
    ids=["image", "video", "audio"],
)
def test_splits_a_batch_into_items(
    inputs: dict[str, torch.Tensor],
    modality: Modality,
    feature: str,
    field: str,
    counts: list[int],
    grid: list[object],
) -> None:
    """Every item keeps its own rows beside the field that marks their padding, and counts a token
    for each live row."""
    result = split(inputs, modality)
    items = get_encoder_preprocessed_items(result.mm_inputs)
    assert items is not None
    for item, rows, marks in zip(items, inputs[feature], inputs[field], strict=True):
        assert torch.equal(item.feature, rows.reshape(4, 3))
        assert torch.equal(getattr(item, field).flatten(), marks.flatten())
    assert result.token_counts == counts
    assert result.grid_thw.tolist() == grid


@pytest.mark.parametrize(
    ("inputs", "modality", "reason"),
    [
        (
            IMAGES | {"image_position_ids": torch.zeros((2, 4, 4))},
            Modality.IMAGE,
            r"\[items, patches, 2\] tensors; got \(2, 4, 3\) and \(2, 4, 4\)",
        ),
        (
            VIDEOS | {"video_position_ids": torch.zeros((2, 2, 3, 2))},
            Modality.VIDEO,
            r"\[videos, frames, patches, 2\] tensors",
        ),
        (
            CLIPS | {"feature_attention_mask": torch.ones((2, 3))},
            Modality.AUDIO,
            r"\[clips, frames\] tensors; got \(2, 4, 3\) and \(2, 3\)",
        ),
    ],
    ids=["image", "video", "audio"],
)
def test_refuses_misaligned_padding(
    inputs: dict[str, torch.Tensor], modality: Modality, reason: str
) -> None:
    """Rows and the field that marks their padding share every axis but the last."""
    with pytest.raises(ValueError, match=reason):
        _ = split(inputs, modality)


def test_refuses_an_unregistered_architecture() -> None:
    with pytest.raises(NotImplementedError, match="no SGLang encoder input adapter"):
        _ = adapter_for(["Qwen3VLForConditionalGeneration"])
