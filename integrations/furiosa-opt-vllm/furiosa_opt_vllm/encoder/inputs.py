"""Translate a processor's media features into engine encoder inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, cast

import torch

import furiosa_opt_models as engine
from furiosa_opt_vllm.bindings import POSITIONED

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec


class Positioned:
    """A processor whose patch rows carry position IDs, -1 where a row is padding."""

    def prepare_vision(
        self, feature: MultiModalFeatureSpec, device: engine.Device
    ) -> engine.encoder.Image:
        data = _tensors(feature)
        match feature.modality:
            case "image":
                patches, positions = data["pixel_values"], data["pixel_position_ids"]
            case "video":
                patches = data["pixel_values_videos"].flatten(0, -2)
                positions = data["pixel_position_ids_videos"].flatten(0, -2)
            case modality:
                raise NotImplementedError(f"the vision adapter embeds no {modality}")
        valid = ~(positions == -1).all(dim=-1)
        rows = patches[valid]
        return engine.encoder.Image(upload(rows, device), positions[valid].tolist())

    def prepare_audio(
        self, feature: MultiModalFeatureSpec, device: engine.Device
    ) -> engine.encoder.Clip:
        # vLLM preserves the processor's padded audio frames alongside their validity mask.
        data = _tensors(feature)
        valid = data["input_features_mask"].to(torch.bool)
        rows = data["input_features_padded"][valid]
        return engine.encoder.Clip(upload(rows, device))


ADAPTERS: Final = {POSITIONED: Positioned}


def adapter_for(architectures: Sequence[str]) -> Positioned:
    """The processor adapter of one of the checkpoint's `architectures`."""
    for architecture in architectures:
        if (adapter := ADAPTERS.get(architecture)) is not None:
            return adapter()
    raise NotImplementedError(
        f"no vLLM encoder input adapter is registered for architectures {tuple(architectures)}"
    )


def upload(rows: torch.Tensor, device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    return engine.Tensor.from_dlpack(rows.to(torch.bfloat16).detach()).to_device(device)


def _tensors(feature: MultiModalFeatureSpec) -> Mapping[str, torch.Tensor]:
    """The processor's fields of a scheduled `feature`, which vLLM types as nested tensors."""
    assert feature.data is not None, "the step schedules no feature without data"
    return cast("Mapping[str, torch.Tensor]", feature.data.get_data())
