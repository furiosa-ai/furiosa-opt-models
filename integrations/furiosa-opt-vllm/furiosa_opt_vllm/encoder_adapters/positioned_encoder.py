"""Translate position-based media features into engine inputs for vLLM."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

import furiosa_opt_engine as engine

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalKwargsItem


class PositionedEncoderAdapter:
    """Convert position-based processor features into engine encoder inputs."""

    architectures = ("Gemma4UnifiedForConditionalGeneration",)

    def prepare_vision(
        self,
        feature: MultiModalFeatureSpec,
        device: engine.Device,
    ) -> engine.encoder.Image:
        # vLLM keeps processor patch and position rows aligned across image and video axes.
        data = cast("MultiModalKwargsItem", feature.data).get_data()
        match feature.modality:
            case "image":
                return _image(
                    device,
                    cast(torch.Tensor, data["pixel_values"]),
                    cast(torch.Tensor, data["pixel_position_ids"]),
                )
            case "video":
                return _image(
                    device,
                    cast(torch.Tensor, data["pixel_values_videos"]).flatten(0, -2),
                    cast(torch.Tensor, data["pixel_position_ids_videos"]).flatten(0, -2),
                )
            case modality:
                raise NotImplementedError(f"the vision adapter embeds no {modality}")

    def prepare_audio(
        self,
        feature: MultiModalFeatureSpec,
        device: engine.Device,
    ) -> engine.encoder.Audio:
        # vLLM preserves the processor's padded audio frames alongside their validity mask.
        data = cast("MultiModalKwargsItem", feature.data).get_data()
        frames = cast(torch.Tensor, data["input_features_padded"])
        mask = cast(torch.Tensor, data["input_features_mask"])
        rows = frames[mask.to(torch.bool)].to(torch.bfloat16)
        return engine.encoder.Audio(engine.HostTensor.from_dlpack(rows.detach()).to_hbm(device))


def _image(
    device: engine.Device,
    patches: torch.Tensor,
    positions: torch.Tensor,
) -> engine.encoder.Image:
    valid = ~(positions == -1).all(dim=-1)
    rows = patches[valid].to(torch.bfloat16)
    xy = positions[valid].tolist()
    return engine.encoder.Image(engine.HostTensor.from_dlpack(rows.detach()).to_hbm(device), xy)
