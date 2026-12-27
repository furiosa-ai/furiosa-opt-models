"""Embed multimodal items for a decoder that carries a co-loaded media encoder (Qwen3-ASR)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import furiosa_opt_engine as engine

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec


def embed(
    encoder: engine.Encoder,
    weights: engine.Weights,
    device: engine.Device,
    feature: MultiModalFeatureSpec,
) -> engine.HbmTensor:
    """An item's rows from its processed inputs, one for each of its placeholder positions."""
    if feature.data is None:
        raise ValueError(f"item {feature.identifier} has no inputs to embed")
    data = feature.data.get_data()

    def tensor(key: str) -> torch.Tensor:
        value = data[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"the processor's {key} is no tensor")
        return value

    match feature.modality:
        case "image":
            patches = image(device, tensor("pixel_values"), tensor("pixel_position_ids"))
            (rows,) = encoder.vision(weights, [patches])
        case "video":
            frames = image(
                device,
                tensor("pixel_values_videos").flatten(0, -2),
                tensor("pixel_position_ids_videos").flatten(0, -2),
            )
            (rows,) = encoder.vision(weights, [frames])
        case "audio" if "input_audio_features" in data:
            # Mel bins by frames, as vLLM's Qwen3-ASR processor flattens a clip's features.
            features, length = tensor("input_audio_features"), tensor("audio_feature_lengths")
            frames = features.reshape(features.shape[-2], -1)[:, : int(length.sum())]
            clip = upload(device, frames.T.to(torch.bfloat16))
            (rows,) = encoder.audio(weights, [engine.encoder.Audio(clip)])
        case "audio":
            frames, mask = tensor("input_features_padded"), tensor("input_features_mask")
            valid = int(mask.sum())
            if not bool(mask[:valid].all()):
                raise ValueError("a clip's valid frames precede its padding")
            clip = upload(device, frames[:valid].to(torch.bfloat16))
            (rows,) = encoder.audio(weights, [engine.encoder.Audio(clip)])
        case modality:
            raise NotImplementedError(f"the media encoder embeds no {modality}")
    if (count := rows.shape[0]) != (positions := feature.mm_position.get_num_embeds()):
        raise ValueError(f"{feature.modality} has {count} rows for {positions} placeholders")
    return rows


def image(
    device: engine.Device, pixels: torch.Tensor, positions: torch.Tensor
) -> engine.encoder.Image:
    """The patches of a position, the processor's padding (both coordinates -1) left out."""
    valid = ~(positions == -1).all(dim=-1)
    patches = upload(device, pixels[valid].to(torch.bfloat16))
    return engine.encoder.Image(patches, positions[valid].tolist())


def upload(device: engine.Device, rows: torch.Tensor) -> engine.HbmTensor:
    return engine.HostTensor.from_dlpack(rows.detach().contiguous()).to_hbm(device)
