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

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, Final, Literal, NoReturn, cast, final

import torch
from torch.utils.dlpack import from_dlpack
from vllm.distributed.ec_transfer import has_ec_transfer
from vllm.platforms import current_platform
from vllm.v1.outputs import make_empty_encoder_model_runner_output
from vllm.v1.worker.cpu.ec_connector import NO_OP_EC_CONNECTOR, ActiveECConnector, ECConnector
from vllm.v1.worker.utils import sanity_check_mm_encoder_outputs

import furiosa_opt_models as engine
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.encoder.config import encoders

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
    from vllm.v1.outputs import ModelRunnerOutput


# The encoder that embeds each processor field holding an item's patches or frames.
FIELDS: Final[Mapping[str, Literal["vision", "audio"]]] = {
    "pixel_values": "vision",
    "pixel_values_videos": "vision",
    "input_features_padded": "audio",
}


@final
class Encoder:
    """The runner of an encoder-only instance, which holds no cache and samples nothing. It is the
    model vLLM asks for the width of its rows, too."""

    # Where vLLM makes the processor inputs it asks the width of.
    device: ClassVar[torch.device] = torch.device("cpu")

    def __init__(self, config: VllmConfig) -> None:
        self.vllm_config = config
        # The device the encoders lie on, once loaded.
        self.npu: engine.Device | None = None
        self.vision: engine.Vision[engine.device.Dram] | None = None
        self.audio: engine.Audio[engine.device.Dram] | None = None
        # Host rows by hash are both the processed-hash set and the connector's source.
        self.transfers: dict[str, torch.Tensor] = {}
        # Saves the rows a step adds to `transfers`.
        self.connector: ECConnector = NO_OP_EC_CONNECTOR
        # req_id -> its media items, which vLLM schedules by index.
        self.features: dict[str, Sequence[MultiModalFeatureSpec]] = {}

    @property
    def supports_mm_inputs(self) -> bool:
        """Whether vLLM may ask the loaded encoders for the width of their rows."""
        return self.npu is not None

    def get_model(self) -> Encoder:
        return self

    def embed_multimodal(self, **inputs: object) -> list[torch.Tensor]:
        """Rows without data for a dummy item's processor `inputs`, from which vLLM reads the
        encoder's output width; the engine states it, so the device runs nothing."""
        towers = {"vision": self.vision, "audio": self.audio}
        for name, tower in FIELDS.items():
            if name in inputs and (encoder := towers[tower]) is not None:
                return [torch.empty((1, encoder.spec.output), dtype=torch.bfloat16, device="meta")]
        raise NotImplementedError(f"the media encoder embeds no inputs named {sorted(inputs)}")

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        if load_dummy_weights:
            raise ValueError("the engine loads only checkpoint weights")
        config = self.vllm_config
        source = Source.of(config.model_config, config.load_config.download_dir)
        vision, audio = encoders(source.open())
        # Rank 0's chip holds the encoder.
        chips = [current_platform.device_id_to_physical_device_id(0)]
        device = engine.Device(engine.Placement(chips, range(engine.Placement.PE_COUNT)))
        # Together, so that a failed load keeps no encoder on the device.
        self.vision, self.audio, self.npu = (
            None if vision is None else vision.to_device(device),
            None if audio is None else audio.to_device(device),
            device,
        )
        if has_ec_transfer():
            self.connector = ActiveECConnector(config, self.transfers)

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return {}

    def available_memory(self) -> int:
        return 0

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        if config.kv_cache_groups:
            raise ValueError("the encoder has no persistent cache")

    def execute_model(self, scheduler: SchedulerOutput) -> ModelRunnerOutput:
        """Embed the scheduled items and save their rows through the connector, then return vLLM's
        output of a step that samples nothing, which finishes a request once embedded."""
        if self.npu is None:
            raise RuntimeError("load_model must precede execution")
        for req_id in scheduler.finished_req_ids:
            _ = self.features.pop(req_id, None)
        self.features |= {new.req_id: new.mm_features for new in scheduler.scheduled_new_reqs}
        for identifier in scheduler.free_encoder_mm_hashes:
            _ = self.transfers.pop(identifier, None)
        with self.connector.maybe_get_output(scheduler) as transferred:
            # As vLLM's encoder runner does, an item without data or with kept rows is skipped.
            scheduled = [
                feature
                for req_id, indices in scheduler.scheduled_encoder_inputs.items()
                for index in indices
                if (feature := self.features[req_id][index]).data is not None
                and feature.identifier not in self.transfers
            ]
            audio = [feature for feature in scheduled if feature.modality == "audio"]
            vision = [feature for feature in scheduled if feature.modality in ("image", "video")]
            if len(audio) + len(vision) < len(scheduled):
                unserved = {feature.modality for feature in scheduled} - {"audio", "image", "video"}
                raise NotImplementedError(
                    f"the media encoder embeds no {', '.join(sorted(unserved))}"
                )
            for items, embed in ((vision, self.embed_vision), (audio, self.embed_audio)):
                if not items:
                    continue
                host_rows = self.download(embed(items, self.npu), items, self.npu)
                # vLLM's helper requires torch tensors, so run it after the required host transfer.
                sanity_check_mm_encoder_outputs(host_rows, expected_num_items=len(items))
                # The upstream check above establishes one 2D output per feature.
                for feature, rows in zip(items, host_rows, strict=True):
                    self.transfers[feature.identifier] = rows
        output = make_empty_encoder_model_runner_output(scheduler)
        return output if transferred is None else replace(output, ec_connector_output=transferred)

    def embed_vision(
        self, features: Sequence[MultiModalFeatureSpec], device: engine.Device
    ) -> list[engine.Tensor[engine.device.Dram]]:
        """Embed the patches of each image and video that are no padding, by their positions."""
        if self.vision is None:
            raise NotImplementedError("the loaded encoder has no vision capability")
        images: list[engine.encoder.Image] = []
        for feature in features:
            data = self.fields(feature)
            if feature.modality == "video":
                patches = data["pixel_values_videos"].flatten(0, -2)
                positions = data["pixel_position_ids_videos"].flatten(0, -2)
            else:
                patches, positions = data["pixel_values"], data["pixel_position_ids"]
            # The processor positions a padding row at -1.
            valid = ~(positions == -1).all(dim=-1)
            rows = engine.Tensor.from_dlpack(patches[valid].to(torch.bfloat16).detach())
            images.append(engine.encoder.Image(rows.to_device(device), positions[valid].tolist()))
        metadata = self.vision.metadata(images).to_device(device)
        return self.vision.forward(device, images, metadata)

    def embed_audio(
        self, features: Sequence[MultiModalFeatureSpec], device: engine.Device
    ) -> list[engine.Tensor[engine.device.Dram]]:
        """Embed the frames of each clip that its mask marks valid."""
        if self.audio is None:
            raise NotImplementedError("the loaded encoder has no audio capability")
        clips: list[engine.encoder.Clip] = []
        for feature in features:
            data = self.fields(feature)
            frames = data["input_features_padded"][data["input_features_mask"].to(torch.bool)]
            rows = engine.Tensor.from_dlpack(frames.to(torch.bfloat16).detach())
            clips.append(engine.encoder.Clip(rows.to_device(device)))
        return self.audio.forward(device, clips)

    @staticmethod
    def fields(feature: MultiModalFeatureSpec) -> Mapping[str, torch.Tensor]:
        """The processor's fields of `feature`, which vLLM types as nested tensors."""
        assert feature.data is not None, "the step schedules no feature without data"
        return cast("Mapping[str, torch.Tensor]", feature.data.get_data())

    @staticmethod
    def download(
        items: Sequence[engine.Tensor[engine.device.Dram]],
        features: Sequence[MultiModalFeatureSpec],
        device: engine.Device,
    ) -> list[torch.Tensor]:
        """Expose each feature's BF16 rows on the host without widening through NumPy, overlapping
        the transfers of several items."""
        # vLLM's helper checks item count and rank; it does not compare rows with each
        # PlaceholderRange.
        for feature, rows in zip(features, items, strict=True):
            count, positions = rows.shape[0], feature.mm_position.get_num_embeds()
            if count != positions:
                raise ValueError(
                    f"{feature.modality} has {count} rows for {positions} placeholders"
                )
        hosts = [engine.Tensor.empty(rows.shape, "bfloat16") for rows in items]
        transfers = [rows.to_host(device, host) for rows, host in zip(items, hosts, strict=True)]
        for transfer in transfers:
            transfer.wait()
        # PyTorch shares each host tensor's memory while the encoder cache connector consumes it.
        return [from_dlpack(host) for host in hosts]

    def reset(self) -> None:
        """Forget the rows kept for the connector, and what it knows of them."""
        self.transfers.clear()
        self.connector.reset()

    def sample_tokens(self, _grammar: GrammarOutput | None) -> NoReturn:
        raise RuntimeError("an encoder-only step samples nothing")
