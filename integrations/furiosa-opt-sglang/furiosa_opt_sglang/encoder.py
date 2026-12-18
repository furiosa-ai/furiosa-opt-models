"""Run SGLang's encoder-only media service through a registered engine adapter."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, final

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
    from sglang.srt.managers.schedule_batch import (
        Modality,
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )
    from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.decoder import Decoder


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

    @classmethod
    def for_decoder(cls, decoder: Decoder) -> EncoderModel:
        """Load the same checkpoint's encoder on the language decoder's device."""
        import furiosa_opt_engine as engine

        checkpoint = decoder.checkpoint.mapped()
        config = decoder.checkpoint.config
        if config is None:
            config = json.loads((Path(decoder.checkpoint.directory) / "config.json").read_bytes())
        adapter = require_adapter(config.get("architectures", ()) or ())
        encoder = engine.Encoder(checkpoint)
        weights = encoder.load(checkpoint, decoder.device)
        return cls(encoder, weights, decoder.device, adapter)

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


class _GemmaTokenizer(Protocol):
    bos_token_id: int | None

    def encode(self, text: str) -> list[int]: ...


class _GemmaProcessor(Protocol):
    mm_tokens: MultimodalSpecialTokens
    _tokenizer: _GemmaTokenizer
    IM_TOKEN_ID: int | None
    IM_START_TOKEN_ID: int
    IM_END_TOKEN_ID: int
    VIDEO_TOKEN_ID: int | None
    audio_token_id: int | None
    AUDIO_START_TOKEN_ID: int
    AUDIO_END_TOKEN_ID: int


def initialize_gemma_processor(
    original: Callable[..., None], processor: _GemmaProcessor, *args: object, **kwargs: object
) -> None:
    """Expose Gemma's native token IDs to SGLang's inherited EPD receiver path."""
    original(processor, *args, **kwargs)
    processor.IM_TOKEN_ID = processor.mm_tokens.image_token_id
    processor.VIDEO_TOKEN_ID = processor.mm_tokens.video_token_id
    processor.audio_token_id = processor.mm_tokens.audio_token_id


def rebuild_gemma_media(
    original: Callable[..., MultimodalProcessorOutput],
    processor: _GemmaProcessor,
    prompt: str | Sequence[int],
    embeddings: Mapping[Modality, torch.Tensor],
    **kwargs: object,
) -> MultimodalProcessorOutput:
    """Describe implicit Gemma media rows before the inherited EPD layout validation."""
    from sglang.srt.managers.schedule_batch import Modality

    ids = processor._tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
    tokens = processor.mm_tokens
    if any(
        id in (tokens.image_token_id, tokens.video_token_id, tokens.audio_token_id) for id in ids
    ):
        return original(processor, ids, embeddings, **kwargs)

    prefix: list[int] = []
    for modality, token, start, end, grid_name in (
        (
            Modality.IMAGE,
            tokens.image_token_id,
            processor.IM_START_TOKEN_ID,
            processor.IM_END_TOKEN_ID,
            "img_grid_thw",
        ),
        (
            Modality.VIDEO,
            tokens.video_token_id,
            processor.IM_START_TOKEN_ID,
            processor.IM_END_TOKEN_ID,
            "video_grid_thw",
        ),
        (
            Modality.AUDIO,
            tokens.audio_token_id,
            processor.AUDIO_START_TOKEN_ID,
            processor.AUDIO_END_TOKEN_ID,
            "audio_feature_lens",
        ),
    ):
        if modality not in embeddings:
            continue
        grid = kwargs.get(grid_name)
        if token is None or not isinstance(grid, torch.Tensor):
            raise ValueError(
                f"Gemma EPD {modality.name.lower()} needs token and item-count metadata"
            )
        invalid_shape = (
            grid.ndim != 1 if modality == Modality.AUDIO else grid.ndim != 2 or grid.shape[1] != 3
        )
        if invalid_shape:
            raise ValueError(f"Gemma EPD {modality.name.lower()} has invalid item-count metadata")
        for _ in range(grid.shape[0]):
            prefix.extend((start, token, end))
    # Keep the checkpoint's leading BOS; the caller's text and explicit layouts stay intact.
    at = 1 if ids and ids[0] == processor._tokenizer.bos_token_id else 0
    return original(processor, ids[:at] + prefix + ids[at:], embeddings, **kwargs)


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
    if not (config.encoder_only or config.language_only):
        return original(server_args)
    model_config = model_config_of(server_args)
    architectures = getattr(model_config.hf_config, "architectures", ()) or ()
    adapter = find_adapter(architectures)
    if adapter is None:
        return original(server_args)

    try:
        return original(server_args)
    except ValueError as error:
        # SGLang 0.5.22 exposes its EPD architecture allowlist as this ValueError; no structured
        # allowlist hook exists. Its refusal appends the supported architectures after this prefix.
        refusal = str(error)
        for architecture in adapter.architectures:
            expected_prefix = (
                f"Model type {architecture} is not supported for encoder disaggregation. "
                "Supported architectures: "
            )
            allowed_architectures = refusal.removeprefix(expected_prefix)
            if (
                allowed_architectures != refusal
                and allowed_architectures.endswith(".")
                and all(
                    name.replace("_", "a").replace("-", "a").replace(".", "a").isalnum()
                    for name in allowed_architectures[:-1].split(", ")
                )
            ):
                # Role, transfer and backend checks run before SGLang's architecture allowlist.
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
