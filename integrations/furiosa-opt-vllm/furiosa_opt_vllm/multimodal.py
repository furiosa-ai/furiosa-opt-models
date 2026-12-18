"""A vision-language model's media encoder alone, as vLLM's encoder-only instance runs it: each step
embeds its requests' scheduled images, videos and audio on the device and hands the rows to the
encoder cache connector, which another instance's language model reads.

- vLLM schedules the items to embed and frees a hash once no request reads it; an item's rows stay
  on the device and on the host, where the connector saves them from, until then.
- An image's or a video's patches of a position, the processor's padding left out, embed as one
  image of the engine; a clip's valid frames as one clip.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import torch
from vllm.v1.outputs import make_empty_encoder_model_runner_output
from vllm.v1.worker.ec_connector_model_runner_mixin import ECConnectorModelRunnerMixin

import furiosa_opt_engine as engine

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu_input_batch import CachedRequestState


@dataclass(frozen=True, slots=True, eq=False)
class Media:
    """A loaded media encoder, its device, and the rows of every hash vLLM has not freed."""

    encoder: engine.Encoder
    device: engine.Device
    features: dict[str, engine.HbmTensor] = field(default_factory=dict)
    # Host rows by hash: what the encoder cache connector saves from.
    transfers: dict[str, torch.Tensor] = field(default_factory=dict)
    # An encoder-only instance holds no cache and allocates as it runs.
    workspace: ClassVar[int] = 0


def step(
    model: Media, scheduler: SchedulerOutput, requests: dict[str, CachedRequestState]
) -> ModelRunnerOutput:
    """An encoder-only step: the scheduled items embedded and each saved through the connector,
    then vLLM's output of a step that samples nothing, which finishes a request once embedded."""
    for identifier in scheduler.free_encoder_mm_hashes:
        _ = model.features.pop(identifier, None)
        _ = model.transfers.pop(identifier, None)
    pending: dict[str, MultiModalFeatureSpec] = {}
    with ECConnectorModelRunnerMixin.maybe_get_ec_connector_output(
        scheduler, encoder_cache=model.transfers
    ):
        for req_id, indices in scheduler.scheduled_encoder_inputs.items():
            for index in indices:
                feature = requests[req_id].mm_features[index]
                if feature.identifier in model.features:
                    continue
                pending.setdefault(feature.identifier, feature)
        embedded = embed(model, list(pending.values()))
        for identifier in pending:
            rows, host_rows = embedded[identifier]
            model.features[identifier] = rows
            model.transfers[identifier] = host_rows
            ECConnectorModelRunnerMixin.maybe_save_ec_to_connector(model.transfers, identifier)
        return make_empty_encoder_model_runner_output(scheduler)


def embed(
    model: Media, features: list[MultiModalFeatureSpec]
) -> dict[str, tuple[engine.HbmTensor, torch.Tensor]]:
    """Each scheduled item's device rows and host copy, batching items by encoder modality."""
    vision_ids: list[str] = []
    images: list[engine.vision_language.Image] = []
    audio_ids: list[str] = []
    clips: list[engine.vision_language.Audio] = []
    expected: dict[str, int] = {}

    for feature in features:
        if feature.data is None:
            raise ValueError(f"item {feature.identifier} has no inputs to embed")
        data = feature.data.get_data()
        expected[feature.identifier] = feature.mm_position.get_num_embeds()

        match feature.modality:
            case "image":
                media = image(
                    model,
                    tensor(data, "pixel_values"),
                    tensor(data, "pixel_position_ids"),
                )
                images.append(media)
                vision_ids.append(feature.identifier)
            case "video":
                media = image(
                    model,
                    tensor(data, "pixel_values_videos").flatten(0, -2),
                    tensor(data, "pixel_position_ids_videos").flatten(0, -2),
                )
                images.append(media)
                vision_ids.append(feature.identifier)
            case "audio":
                frames, mask = (
                    tensor(data, "input_features_padded"),
                    tensor(data, "input_features_mask"),
                )
                valid = int(mask.sum())
                if not bool(mask[:valid].all()):
                    raise ValueError("a clip's valid frames precede its padding")
                clip = upload(model, frames[:valid].to(torch.bfloat16))
                clips.append(engine.vision_language.Audio(clip))
                audio_ids.append(feature.identifier)
            case modality:
                raise NotImplementedError(f"the media encoder embeds no {modality}")

    embedded: dict[str, tuple[engine.HbmTensor, torch.Tensor]] = {}
    if images:
        submission = model.encoder.vision_tracked(images)
        add_outputs(embedded, vision_ids, submission, expected)
    if clips:
        submission = model.encoder.audio_tracked(clips)
        add_outputs(embedded, audio_ids, submission, expected)
    return embedded


def tensor(data: Mapping[str, object], key: str) -> torch.Tensor:
    """A processed modality field, which this encoder requires as a Torch tensor."""
    value = data[key]
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"the processor's {key} is no tensor")
    return value


def add_outputs(
    embedded: dict[str, tuple[engine.HbmTensor, torch.Tensor]],
    identifiers: list[str],
    submission: engine.vision_language.Submission,
    expected: dict[str, int],
) -> None:
    """Validate the encoder result against placeholder counts, then copy the batch to the host."""
    outputs = submission.outputs
    if len(identifiers) != len(outputs):
        raise RuntimeError("the media encoder returned a different output count than its inputs")
    for identifier, rows in zip(identifiers, outputs, strict=True):
        if (count := rows.shape[0]) != (positions := expected[identifier]):
            raise ValueError(f"media has {count} rows for {positions} placeholders")
    host_outputs = submission.to_host_bfloat16_bits()
    for identifier, rows, host_rows in zip(identifiers, outputs, host_outputs, strict=True):
        embedded[identifier] = (rows, torch.from_numpy(host_rows).view(torch.bfloat16))


def image(
    model: Media, pixels: torch.Tensor, positions: torch.Tensor
) -> engine.vision_language.Image:
    """The patches of a position, the processor's padding (both coordinates -1) left out."""
    valid = ~(positions == -1).all(dim=-1)
    patches = upload(model, pixels[valid].to(torch.bfloat16))
    return engine.vision_language.Image(patches, positions[valid].tolist())


def upload(model: Media, rows: torch.Tensor) -> engine.HbmTensor:
    return engine.HostTensor.from_dlpack(rows.detach().contiguous()).to_hbm(model.device)
