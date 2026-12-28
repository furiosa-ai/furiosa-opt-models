"""A model's media encoder alone, as vLLM's encoder-only instance runs it: each step
embeds its requests' scheduled images, videos and audio on the device and hands the rows to the
encoder cache connector, which another instance's language model reads.

- vLLM schedules the items to embed and frees a hash once no request reads it; host rows stay here
  for the connector until then, while each device output is released after its transfer.
- An image's or a video's patches of a position, the processor's padding left out, embed as one
  image of the engine; a clip's valid frames as one clip.
- Video input supplies sampled frames; audio is encoded when the framework supplies it as a separate
  audio item. This path does not extract a soundtrack from a video.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NoReturn, TypeVar, final

import torch
from vllm.platforms import current_platform
from vllm.v1.outputs import make_empty_encoder_model_runner_output
from vllm.v1.worker.ec_connector_model_runner_mixin import ECConnectorModelRunnerMixin
from vllm.v1.worker.utils import sanity_check_mm_encoder_outputs

import furiosa_opt_models as engine
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.encoder.adapt import adapter_for

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from vllm.config import VllmConfig
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.outputs import ModelRunnerOutput

    from furiosa_opt_vllm.encoder.adapt import Adapter

Stored = TypeVar("Stored")


def stored(
    checkpoint: engine.Checkpoint,
) -> tuple[engine.Vision[engine.host.Storage] | None, engine.Audio[engine.host.Storage] | None]:
    """The vision and audio encoders `checkpoint` serves on one chip, reading no weight."""
    refusals: list[NotImplementedError] = []

    def served(root: Callable[..., Stored]) -> Stored | None:
        try:
            return root(checkpoint, chips=1)
        except NotImplementedError as error:
            refusals.append(error)
            return None

    vision, audio = served(engine.Vision), served(engine.Audio)
    if vision is None and audio is None:
        raise refusals[0]
    return vision, audio


@dataclass(frozen=True, slots=True, eq=False)
class Media:
    """Loaded media encoders, processor adapter, and host rows vLLM has not freed."""

    vision: engine.Vision[engine.device.Dram] | None
    audio: engine.Audio[engine.device.Dram] | None
    device: engine.Device
    adapter: Adapter
    # Host rows by hash are both the processed-hash set and the connector's source.
    transfers: dict[str, torch.Tensor] = field(default_factory=dict)


@final
class Encoder:
    """The runner of an encoder-only instance, which holds no cache and samples nothing."""

    def __init__(self, config: VllmConfig) -> None:
        self.vllm_config = config
        self.model: Media | None = None
        # req_id -> its media items, which vLLM schedules by index.
        self.features: dict[str, Sequence[MultiModalFeatureSpec]] = {}

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        if load_dummy_weights:
            raise ValueError("the backend loads checkpoint parameters")
        model = self.vllm_config.model_config
        adapter = adapter_for(model.architectures)
        located = checkpoint.located(model, self.vllm_config.load_config.download_dir)
        vision, audio = stored(located.mapped())
        # Rank 0's chip holds the encoder.
        chips = [current_platform.device_id_to_physical_device_id(0)]
        device = engine.Device(engine.Placement(chips, range(engine.Placement.PE_COUNT)))
        self.model = Media(
            vision.to_device(device) if vision is not None else None,
            audio.to_device(device) if audio is not None else None,
            device,
            adapter,
        )

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {}

    def available_memory(self) -> int:
        return 0

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        if config.kv_cache_groups:
            raise ValueError("the encoder has no persistent cache")

    def execute_model(self, scheduler: SchedulerOutput) -> ModelRunnerOutput:
        if self.model is None:
            raise RuntimeError("load_model must precede execution")
        for req_id in scheduler.finished_req_ids:
            _ = self.features.pop(req_id, None)
        self.features |= {new.req_id: new.mm_features for new in scheduler.scheduled_new_reqs}
        return step(self.model, scheduler, self.features)

    def sample_tokens(self, _grammar: GrammarOutput | None) -> NoReturn:
        raise RuntimeError("an encoder-only step samples nothing")


def step(
    model: Media,
    scheduler: SchedulerOutput,
    features: Mapping[str, Sequence[MultiModalFeatureSpec]],
) -> ModelRunnerOutput:
    """An encoder-only step: the scheduled items embedded and each saved through the connector,
    then vLLM's output of a step that samples nothing, which finishes a request once embedded."""
    for identifier in scheduler.free_encoder_mm_hashes:
        _ = model.transfers.pop(identifier, None)
    with ECConnectorModelRunnerMixin.maybe_get_ec_connector_output(
        scheduler, encoder_cache=model.transfers
    ):
        # vLLM 0.31's _try_schedule_encoder_inputs omits cached and duplicate hashes, and its
        # _batch_mm_inputs_from_scheduler skips data-less specs, which this path mirrors.
        scheduled = [
            feature
            for req_id, indices in scheduler.scheduled_encoder_inputs.items()
            for index in indices
            if (feature := features[req_id][index]).data is not None
        ]
        audio = [feature for feature in scheduled if feature.modality == "audio"]
        vision = [feature for feature in scheduled if feature.modality in ("image", "video")]
        if len(audio) + len(vision) < len(scheduled):
            unserved = {feature.modality for feature in scheduled} - {"audio", "image", "video"}
            raise NotImplementedError(f"the media encoder embeds no {', '.join(sorted(unserved))}")
        for items, embed in ((vision, _embed_vision), (audio, _embed_audio)):
            if not items:
                continue
            host_rows = _host_rows(embed(model, items), items, model.device)
            # vLLM's helper requires torch tensors, so run it after the required host transfer.
            sanity_check_mm_encoder_outputs(host_rows, expected_num_items=len(items))
            # The upstream check above establishes one 2D output per feature.
            for feature, rows in zip(items, host_rows, strict=True):
                model.transfers[feature.identifier] = rows
                ECConnectorModelRunnerMixin.maybe_save_ec_to_connector(
                    model.transfers, feature.identifier
                )
        return make_empty_encoder_model_runner_output(scheduler)


def _embed_vision(
    model: Media, features: Sequence[MultiModalFeatureSpec]
) -> list[engine.Tensor[engine.device.Dram]]:
    if model.vision is None:
        raise NotImplementedError("the loaded encoder has no vision capability")
    items = [model.adapter.prepare_vision(feature, model.device) for feature in features]
    return model.vision.forward(model.device, items)


def _embed_audio(
    model: Media, features: Sequence[MultiModalFeatureSpec]
) -> list[engine.Tensor[engine.device.Dram]]:
    if model.audio is None:
        raise NotImplementedError("the loaded encoder has no audio capability")
    items = [model.adapter.prepare_audio(feature, model.device) for feature in features]
    return model.audio.forward(model.device, items)


def _host_rows(
    items: Sequence[engine.Tensor[engine.device.Dram]],
    features: Sequence[MultiModalFeatureSpec],
    device: engine.Device,
) -> list[torch.Tensor]:
    """Expose each feature's BF16 rows on the host without widening through NumPy, overlapping the
    transfers of several items."""
    # vLLM's helper checks item count and rank; it does not compare rows with each PlaceholderRange.
    for feature, rows in zip(features, items, strict=True):
        if (count := rows.shape[0]) != (positions := feature.mm_position.get_num_embeds()):
            raise ValueError(f"{feature.modality} has {count} rows for {positions} placeholders")
    hosts = [engine.Tensor.empty(rows.shape, "bfloat16") for rows in items]
    transfers = [rows.to_host(device, host) for rows, host in zip(items, hosts, strict=True)]
    for transfer in transfers:
        transfer.wait()
    # PyTorch shares each host tensor's memory while the encoder cache connector consumes it.
    return [torch.from_dlpack(host) for host in hosts]
