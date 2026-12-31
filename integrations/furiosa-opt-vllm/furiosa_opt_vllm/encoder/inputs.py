"""Translate a processor's media features into engine encoder inputs: patch rows that carry position
IDs, -1 where a row is padding, and audio frames beside their validity mask."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, cast

import torch

import furiosa_opt_models as engine
from furiosa_opt_vllm.bindings import POSITIONED

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec


def check(architectures: Sequence[str]) -> None:
    """Refuse a checkpoint none of whose `architectures` has a processor these functions read."""
    if POSITIONED not in architectures:
        raise NotImplementedError(
            f"no vLLM encoder input adapter is registered for architectures {tuple(architectures)}"
        )


def prepare_vision(feature: MultiModalFeatureSpec, device: engine.Device) -> engine.encoder.Image:
    assert feature.data is not None, "the step schedules no feature without data"
    # vLLM types the processor's fields as nested tensors.
    data = cast("Mapping[str, torch.Tensor]", feature.data.get_data())
    match feature.modality:
        case "image":
            patches, positions = data["pixel_values"], data["pixel_position_ids"]
        case "video":
            patches = data["pixel_values_videos"].flatten(0, -2)
            positions = data["pixel_position_ids_videos"].flatten(0, -2)
        case modality:
            raise NotImplementedError(f"the vision adapter embeds no {modality}")
    valid = ~(positions == -1).all(dim=-1)
    return engine.encoder.Image(upload(patches[valid], device), positions[valid].tolist())


def prepare_audio(feature: MultiModalFeatureSpec, device: engine.Device) -> engine.encoder.Clip:
    assert feature.data is not None, "the step schedules no feature without data"
    # vLLM preserves the processor's padded audio frames alongside their validity mask.
    data = cast("Mapping[str, torch.Tensor]", feature.data.get_data())
    valid = data["input_features_mask"].to(torch.bool)
    return engine.encoder.Clip(upload(data["input_features_padded"][valid], device))


def upload(rows: torch.Tensor, device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    return engine.Tensor.from_dlpack(rows.to(torch.bfloat16).detach()).to_device(device)
