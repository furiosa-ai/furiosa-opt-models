"""Run SGLang's encoder-only media service through a registered engine adapter."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, final

import torch

from furiosa_opt_sglang.encoder_adapter import (
    Adapter,
    AudioAdapter,
    EncoderPreprocessor,
    PreprocessResult,
    VisionAdapter,
    find_adapter,
    find_preprocessor,
    require_adapter,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

    import furiosa_opt_engine as engine


@final
class EncoderModel:
    """Generic SGLang EPD wrapper; a processor adapter supplies normalized media items."""

    def __init__(
        self,
        encoder: engine.Encoder,
        weights: engine.Weights,
        device: engine.Device,
        adapter: Adapter,
    ) -> None:
        self.encoder = encoder
        self.weights = weights
        self.device = device
        self.adapter = adapter
        self._parameter = torch.empty((), dtype=torch.bfloat16)

    def parameters(self) -> Iterator[torch.Tensor]:
        # SGLang reads only the dtype here; encoder weights live on the NPU.
        yield self._parameter

    def get_image_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return self._vision_feature(items, "image")

    def get_video_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        return self._vision_feature(items, "video")

    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        input_width = self.encoder.audio_input_width
        if input_width is None:
            raise NotImplementedError("the loaded encoder has no audio capability")
        if not isinstance(self.adapter, AudioAdapter):
            raise NotImplementedError("the SGLang adapter cannot prepare audio inputs")
        clips = [self.adapter.prepare_audio(item, input_width, self.device) for item in items]
        rows = self.encoder.audio(self.weights, clips)
        return _host_rows(rows, self.encoder.output_width)

    def _vision_feature(
        self,
        items: list[MultimodalDataItem],
        modality: Literal["image", "video"],
    ) -> torch.Tensor:
        input_width = self.encoder.vision_input_width
        if input_width is None:
            raise NotImplementedError("the loaded encoder has no vision capability")
        if not isinstance(self.adapter, VisionAdapter):
            raise NotImplementedError("the SGLang adapter cannot prepare vision inputs")
        images = [
            self.adapter.prepare_vision(item, modality, input_width, self.device) for item in items
        ]
        rows = self.encoder.vision(self.weights, images)
        # Engine returns one tensor per item; MMEncoder.slice_embedding checks
        # the flattened row count against preprocessing token_counts.
        return _host_rows(rows, self.encoder.output_width)


def load_encoder_model(
    original: Callable[..., object],
    *,
    model_config: ModelConfig,
    load_config: object,
    device_config: object,
) -> object:
    """Replace the framework model on encoder-only workers with a registered encoder adapter."""
    from sglang.srt.runtime_context import get_disagg, get_model

    if not get_disagg().encoder_only:
        return original(
            model_config=model_config,
            load_config=load_config,
            device_config=device_config,
        )

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.checkpoint import checkout
    from furiosa_opt_sglang.decoder import PES, Location

    architectures = getattr(model_config.hf_config, "architectures", ()) or ()
    adapter = require_adapter(architectures)
    settings = get_model()
    directory = checkout(settings.model_path, settings.revision)
    config = json.loads((Path(directory) / "config.json").read_bytes())
    config.update(model_config.model_override_args or {})
    checkpoint = Location(directory, config).mapped()
    encoder = engine.Encoder(checkpoint)
    device = engine.Device(engine.Placement.visible([int(device_config.gpu_id)], PES))
    weights = encoder.load(checkpoint, device)
    return EncoderModel(encoder, weights, device, adapter)


def allow_encoder_disaggregation(original: Callable[..., object], server_args: object) -> object:
    """Admit registered engine encoder adapters through SGLang's EPD architecture allowlist."""
    from sglang.srt.arg_groups.pd_disaggregation_hook import model_config_of, resolving_view

    config = resolving_view(server_args)
    if not config.encoder_only:
        return original(server_args)
    model_config = model_config_of(server_args)
    architectures = getattr(model_config.hf_config, "architectures", ()) or ()
    adapter = find_adapter(architectures)
    if adapter is None:
        return original(server_args)

    try:
        return original(server_args)
    except ValueError as error:
        # SGLang 0.5.22 raises this ValueError last in handle_encoder_disaggregation, after all
        # flag and transfer checks, and exposes no allowlist hook.
        if any(
            str(error).startswith(
                f"Model type {arch} is not supported for encoder disaggregation. "
                + "Supported architectures: "
            )
            for arch in adapter.architectures
        ):
            return None
        raise


async def preprocess_media(
    original: Callable[..., Awaitable[PreprocessResult]],
    preprocessor: EncoderPreprocessor,
    items: Sequence[object],
    modality: Modality,
) -> PreprocessResult:
    """Use registered adapter preprocessing before SGLang's generic path."""
    adapter = find_preprocessor(preprocessor.model_type)
    if adapter is not None:
        result = await adapter.preprocess_encoder_items(preprocessor, items, modality)
        if result is not None:
            return result
    return await original(preprocessor, items, modality)


def _host_rows(rows: Sequence[engine.HbmTensor], width: int) -> torch.Tensor:
    import furiosa_opt_engine as engine

    # Engine Encoder guarantees BF16 [rows, output_width] tensors.
    parts = [(row.buffer, len(row.buffer), row.shape[0]) for row in rows]
    row_count = sum(rows for _, _, rows in parts)
    total_size = sum(size for _, size, _ in parts)

    if total_size == 0:
        return torch.empty((row_count, width), dtype=torch.bfloat16)

    host = engine.HostBuffer(total_size)
    transfers = []
    # Retain each destination view until its asynchronous transfer finishes.
    host_slices = []
    offset = 0
    for buffer, size, _ in parts:
        if size:
            target = host.slice(offset, size)
            host_slices.append(target)
            transfers.append(buffer.to_host(target))
        offset += size

    for transfer in transfers:
        transfer.wait()

    # The tensor retains the buffer owner while SGLang consumes its host rows.
    return torch.frombuffer(memoryview(host), dtype=torch.bfloat16).reshape(row_count, width)
