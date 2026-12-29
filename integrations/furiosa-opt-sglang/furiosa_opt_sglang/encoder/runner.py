"""A model's media encoder alone, as SGLang's encoder-only service runs it: SGLang keeps
preprocessing, caching and transport, and the engine embeds each item an adapter prepares."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Literal, final

import torch

import furiosa_opt_models as engine
from furiosa_opt_sglang import checkpoint
from furiosa_opt_sglang.encoder.adapt import ADAPTERS, adapter_for
from furiosa_opt_sglang.encoder.admit import stored

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor
    from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

    from furiosa_opt_sglang.encoder.adapt import EncoderResult, Positioned


@final
@dataclass(frozen=True, slots=True, eq=False)
class Media:
    """SGLang's encoder model: the loaded media encoders and the adapter of their processor."""

    vision: engine.Vision[engine.device.Dram] | None
    audio: engine.Audio[engine.device.Dram] | None
    device: engine.Device
    adapter: Positioned
    # SGLang reads only the dtype of a parameter; encoder weights live on the NPU.
    parameter: torch.Tensor = field(default_factory=lambda: torch.empty((), dtype=torch.bfloat16))

    def parameters(self) -> Iterator[torch.Tensor]:
        yield self.parameter

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return self.embed(items, "image")

    def get_video_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return self.embed(items, "video")

    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        if self.audio is None:
            raise NotImplementedError("the loaded encoder has no audio capability")
        spec = self.audio.spec
        clips = [self.adapter.prepare_audio(item, spec.input, self.device) for item in items]
        metadata = self.audio.metadata(clips).to_device(self.device)
        return host(self.device, self.audio.forward(self.device, metadata), spec.output)

    def embed(
        self, items: list[MultimodalDataItem], modality: Literal["image", "video"]
    ) -> torch.Tensor:
        if self.vision is None:
            raise NotImplementedError("the loaded encoder has no vision capability")
        spec = self.vision.spec
        images = [
            self.adapter.prepare_vision(item, modality, spec.input, self.device) for item in items
        ]
        # The engine returns one tensor per item; SGLang checks the flattened row count against the
        # preprocessing token counts.
        metadata = self.vision.metadata(images).to_device(self.device)
        return host(self.device, self.vision.forward(self.device, metadata), spec.output)


def host(
    device: engine.Device, rows: Sequence[engine.Tensor[engine.device.Dram]], width: int
) -> torch.Tensor:
    # Vision and Audio encoders guarantee BF16 [rows, width] tensors.
    joined = engine.Tensor.empty([sum(part.shape[0] for part in rows), width], "bfloat16")
    ends = accumulate(part.shape[0] for part in rows)
    transfers = [
        part.to_host(device, joined[end - part.shape[0] : end])
        for part, end in zip(rows, ends, strict=True)
    ]
    for transfer in transfers:
        transfer.wait()
    # PyTorch shares the host tensor's memory while SGLang consumes its rows.
    return torch.from_dlpack(joined)


def load(
    original: Callable[..., object],
    *,
    model_config: ModelConfig,
    load_config: object,
    device_config: DeviceConfig,
) -> object:
    """Replace the framework model on encoder-only workers with a registered encoder adapter."""
    from sglang.srt.runtime_context import get_disagg

    if not get_disagg().encoder_only:
        return original(
            model_config=model_config, load_config=load_config, device_config=device_config
        )
    adapter = adapter_for(model_config.hf_config.architectures or ())
    vision, audio = stored(checkpoint.located(model_config).mapped())
    device = engine.Device(
        engine.Placement.visible([int(device_config.gpu_id)], range(engine.Placement.PE_COUNT))
    )
    return Media(
        None if vision is None else vision.to_device(device),
        None if audio is None else audio.to_device(device),
        device,
        adapter,
    )


async def preprocess(
    original: Callable[..., Awaitable[EncoderResult]],
    preprocessor: EncoderPreprocessor,
    items: Sequence[object],
    modality: Modality,
) -> EncoderResult:
    """Use registered adapter preprocessing before SGLang's generic path."""
    for adapter in ADAPTERS:
        if preprocessor.model_type in adapter.model_types:
            result = await adapter.preprocess(preprocessor, items, modality)
            if result is not None:
                return result
    return await original(preprocessor, items, modality)
