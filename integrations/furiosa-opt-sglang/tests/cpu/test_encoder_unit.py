"""SGLang's encoder scheduling and preprocessing contracts without a device."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from furiosa_opt_sglang.encoder import EncoderModel
from furiosa_opt_sglang.encoder_adapters.positioned_encoder import PositionedEncoderAdapter

if TYPE_CHECKING:
    from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor


def _gemma_processor() -> BaseMultimodalProcessor:
    from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor

    from furiosa_opt_sglang.encoder import initialize_gemma_processor, rebuild_gemma_media

    class Tokenizer:
        bos_token_id = 99

        def encode(self, text: str) -> list[int]:
            assert text == "Describe the media."
            return [99, 7, 8]

    class Processor(BaseMultimodalProcessor):
        def __init__(self) -> None:
            self.hf_config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=1))
            self.IM_START_TOKEN_ID = 1
            self.IM_END_TOKEN_ID = 2
            self.AUDIO_START_TOKEN_ID = 3
            self.AUDIO_END_TOKEN_ID = 4
            self.mm_tokens = SimpleNamespace(
                image_token_id=12, video_token_id=34, audio_token_id=56
            )
            self._tokenizer = Tokenizer()

        async def process_mm_data_async(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("EPD consumes the already encoded rows")

        def get_mm_data(self, prompt, embeddings, **kwargs):
            return rebuild_gemma_media(
                BaseMultimodalProcessor.get_mm_data, self, prompt, embeddings, **kwargs
            )

    processor = Processor.__new__(Processor)
    initialize_gemma_processor(Processor.__init__, processor)
    return processor


@pytest.mark.parametrize("configured", [True, False])
def test_decoder_encoder_borrows_explicit_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configured: bool
) -> None:
    import json

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang import encoder as encoder_module

    config = {"architectures": ["Gemma4UnifiedForConditionalGeneration"]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    checkpoint, device, weights, adapter = object(), object(), object(), object()

    class NativeEncoder:
        def __init__(self, source: object) -> None:
            assert source is checkpoint

        def load(self, source: object, target: object) -> object:
            assert source is checkpoint
            assert target is device
            return weights

    def require(names: list[str]) -> object:
        assert names == config["architectures"]
        return adapter

    monkeypatch.setattr(engine, "Encoder", NativeEncoder)
    monkeypatch.setattr(encoder_module, "require_adapter", require)
    decoder = SimpleNamespace(
        checkpoint=SimpleNamespace(
            config=config if configured else None,
            directory=str(tmp_path),
            mapped=lambda: checkpoint,
        ),
        device=device,
    )

    loaded = EncoderModel.for_decoder(decoder)

    assert isinstance(loaded.encoder, NativeEncoder)
    assert loaded.weights is weights
    assert loaded.device is device
    assert loaded.adapter is adapter


def test_gemma_epd_reuses_native_processor_token_ids() -> None:
    """Explicit receiver layouts retain all three native token streams and embedding slices."""
    from sglang.srt.managers.schedule_batch import Modality

    processor = _gemma_processor()
    assert processor.IM_TOKEN_ID == processor.mm_tokens.image_token_id
    assert processor.VIDEO_TOKEN_ID == processor.mm_tokens.video_token_id
    assert processor.audio_token_id == processor.mm_tokens.audio_token_id
    embeddings = {
        Modality.IMAGE: torch.arange(8).reshape(2, 4),
        Modality.VIDEO: torch.arange(12).reshape(3, 4) + 100,
        Modality.AUDIO: torch.arange(16).reshape(4, 4) + 200,
    }
    output = processor.get_validated_mm_data(
        [7, 1, 12, 2, 8, 34, 9, 56, 10],
        embeddings,
        img_grid_thw=torch.tensor([[1, 1, 2]]),
        video_grid_thw=torch.tensor([[1, 1, 3]]),
        audio_feature_lens=torch.tensor([4]),
    )
    assert output.input_ids == [7, 1, 12, 12, 2, 8, 34, 34, 34, 9, 56, 56, 56, 56, 10]
    assert output.im_token_id == 12
    assert output.video_token_id == 34
    assert [item.offsets for item in output.mm_items] == [[(2, 3)], [(6, 8)], [(10, 13)]]
    assert [item.modality for item in output.mm_items] == list(embeddings)
    for item in output.mm_items:
        assert torch.equal(item.precomputed_embeddings, embeddings[item.modality])


@pytest.mark.parametrize(
    ("modality_name", "token", "start", "end", "grid_name"),
    [
        ("IMAGE", 12, 1, 2, "img_grid_thw"),
        ("VIDEO", 34, 1, 2, "video_grid_thw"),
        ("AUDIO", 56, 3, 4, "audio_feature_lens"),
    ],
    ids=["image", "video", "audio"],
)
def test_gemma_epd_plain_text_consumes_all_260_media_rows(
    modality_name: str, token: int, start: int, end: int, grid_name: str
) -> None:
    """The actual HTTP input has no media tokens; the receiver describes every supplied row."""
    from sglang.srt.managers.schedule_batch import Modality

    processor = _gemma_processor()
    modality = getattr(Modality, modality_name)
    rows = torch.arange(260 * 4).reshape(260, 4).to(torch.bfloat16)
    output = processor.get_validated_mm_data(
        "Describe the media.",
        {modality: rows},
        **{grid_name: torch.tensor([260] if modality == Modality.AUDIO else [[1, 1, 260]])},
    )
    assert output.input_ids == [99, start, *([token] * 260), end, 7, 8]
    assert len(output.mm_items) == 1
    (item,) = output.mm_items
    assert item.modality == modality
    assert item.offsets == [(2, 261)]
    assert torch.equal(item.precomputed_embeddings, rows)


def test_gemma_epd_padded_items_use_encoder_output_counts() -> None:
    """Physical patch grids stay with the encoder; wire counts split only its valid rows."""
    from sglang.srt.managers.schedule_batch import Modality

    from furiosa_opt_sglang.encoder_adapters.positioned_encoder import _visual_result

    result = _visual_result(
        {
            "pixel_values": torch.zeros((2, 4, 3)),
            "image_position_ids": torch.tensor(
                [[[0, 0], [0, 1], [-1, -1], [-1, -1]], [[0, 0], [0, 1], [1, 0], [-1, -1]]]
            ),
        },
        Modality.IMAGE,
        feature_key="pixel_values",
        position_key="image_position_ids",
        grid_key="image_grid_thw",
    )
    assert result.token_counts == [2, 3]
    assert result.mm_inputs["image_grid_thw"].tolist() == [[1, 1, 4], [1, 1, 4]]
    assert result.grid_thw.tolist() == [[1, 1, 2], [1, 1, 3]]
    rows = torch.arange(20).reshape(5, 4).to(torch.bfloat16)
    processor = _gemma_processor()
    output = processor.get_validated_mm_data(
        "Describe the media.", {Modality.IMAGE: rows}, img_grid_thw=result.grid_thw
    )
    assert output.input_ids == [99, 1, 12, 12, 2, 1, 12, 12, 12, 2, 7, 8]
    assert [item.offsets for item in output.mm_items] == [[(2, 3)], [(6, 8)]]
    assert torch.equal(output.mm_items[0].precomputed_embeddings, rows[:2])
    assert torch.equal(output.mm_items[1].precomputed_embeddings, rows[2:])
    with pytest.raises(RuntimeError, match="consumption mismatch.*received 6 rows, consumed 5"):
        processor.get_validated_mm_data(
            "Describe the media.",
            {Modality.IMAGE: torch.zeros((6, 4))},
            img_grid_thw=result.grid_thw,
        )


def test_encoder_load_uses_decoder_checkpoint_location(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The encoder loader uses the same checkpoint location contract as decoder loading."""
    from sglang.srt import runtime_context

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang import checkpoint, decoder, encoder

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "test"}')
    settings = SimpleNamespace(model_path="model-id", revision="revision")
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Gemma4UnifiedForConditionalGeneration"]),
        model_override_args={"override": True},
    )
    device_config = SimpleNamespace(gpu_id=3)
    loaded_weights = object()
    calls: dict[str, object] = {}

    class Location:
        def __init__(self, directory: str, config: dict[str, object]) -> None:
            calls["location"] = (directory, config)

        def mapped(self) -> object:
            return "mapped-checkpoint"

    class Placement:
        @staticmethod
        def visible(chips: list[int], pes: range) -> object:
            return chips, pes

    class Device:
        def __init__(self, placement: object) -> None:
            self.placement = placement
            calls["device"] = self

    class Encoder:
        def __init__(self, checkpoint_value: object) -> None:
            calls["encoder"] = self
            calls["encoder_checkpoint"] = checkpoint_value

        def load(self, checkpoint_value: object, device: object) -> object:
            calls["load"] = (checkpoint_value, device)
            return loaded_weights

    monkeypatch.setattr(runtime_context, "get_disagg", lambda: SimpleNamespace(encoder_only=True))
    monkeypatch.setattr(runtime_context, "get_model", lambda: settings)
    monkeypatch.setattr(checkpoint, "checkout", lambda *_args: str(model_dir))
    monkeypatch.setattr(decoder, "Location", Location)
    monkeypatch.setattr(engine, "Placement", Placement)
    monkeypatch.setattr(engine, "Device", Device)
    monkeypatch.setattr(engine, "Encoder", Encoder)

    loaded = encoder.load_encoder_model(
        lambda **_kwargs: pytest.fail("should not delegate"),
        model_config=model_config,
        load_config=object(),
        device_config=device_config,
    )

    assert calls["location"] == (str(model_dir), {"model_type": "test", "override": True})
    device = calls["device"]
    assert isinstance(device, Device)
    assert device.placement == ([3], decoder.PES)
    assert isinstance(calls["encoder"], Encoder)
    assert calls["encoder_checkpoint"] == "mapped-checkpoint"
    assert calls["load"] == ("mapped-checkpoint", calls["device"])
    assert isinstance(loaded, EncoderModel)
    assert loaded.encoder is calls["encoder"]
    assert loaded.weights is loaded_weights
    assert isinstance(loaded.adapter, PositionedEncoderAdapter)


def test_encoder_model_preserves_adapter_item_order_without_device() -> None:
    """The wrapper preserves one rowwise engine input per SGLang item, in order."""
    import furiosa_opt_engine as engine

    class Transfer:
        def wait(self) -> None:
            pass

    class Buffer:
        def __init__(self, values: torch.Tensor) -> None:
            self.raw = values.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()

        def __len__(self) -> int:
            return len(self.raw)

        def to_host(self, host: engine.HostBuffer) -> Transfer:
            memoryview(host)[:] = self.raw
            return Transfer()

    class Rows:
        def __init__(self, values: list[int]) -> None:
            self.shape = (len(values), 1)
            self.buffer = Buffer(torch.tensor(values).reshape(-1, 1))

    weights = object()

    class Encoder:
        vision_input_width = 1
        audio_input_width = 1
        output_width = 1

        def vision(self, loaded_weights: object, items: list[list[int]]) -> list[Rows]:
            assert loaded_weights is weights
            return [Rows(item) for item in items]

        def audio(self, loaded_weights: object, items: list[list[int]]) -> list[Rows]:
            assert loaded_weights is weights
            return [Rows(item) for item in items]

    class Adapter:
        def prepare_vision(
            self, item: object, _modality: str, _input_width: int, _device: object
        ) -> list[int]:
            return item.vision_rows

        def prepare_audio(self, item: object, _input_width: int, _device: object) -> list[int]:
            return item.audio_rows

    model = EncoderModel(Encoder(), weights, None, Adapter())
    first = SimpleNamespace(vision_rows=[2, 3], audio_rows=[7, 8])
    second = SimpleNamespace(vision_rows=[5], audio_rows=[9])

    vision = model.get_image_feature([first, second])
    audio = model.get_audio_feature([first, second])

    assert torch.equal(vision, torch.tensor([[2], [3], [5]], dtype=torch.bfloat16))
    assert torch.equal(audio, torch.tensor([[7], [8], [9]], dtype=torch.bfloat16))


@pytest.mark.parametrize("role", ["encoder_only", "language_only"])
def test_encoder_disaggregation_allowlist_bypasses_only_registered_architecture(
    monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    """EPD admits the registered Gemma producer/consumer but preserves unrelated refusals."""
    from sglang.srt.arg_groups import pd_disaggregation_hook

    from furiosa_opt_sglang.encoder import allow_encoder_disaggregation

    server_args = object()
    monkeypatch.setattr(
        pd_disaggregation_hook,
        "resolving_view",
        lambda _arguments: SimpleNamespace(
            encoder_only=role == "encoder_only", language_only=role == "language_only"
        ),
    )
    monkeypatch.setattr(
        pd_disaggregation_hook,
        "model_config_of",
        lambda _arguments: SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Gemma4UnifiedForConditionalGeneration"])
        ),
    )

    def rejected_by_architecture(_arguments: object) -> None:
        raise ValueError(
            "Model type Gemma4UnifiedForConditionalGeneration is not supported for encoder "
            "disaggregation. Supported architectures: Qwen2VL, Qwen3VL, Qwen3.5, InternS2, "
            "Qwen2Audio, Qwen2.5Omni, Dots3-Note, Kimi, MiMoV2, GLM5Next."
        )

    assert allow_encoder_disaggregation(rejected_by_architecture, server_args) is None

    def rejected_for_another_reason(_arguments: object) -> None:
        raise ValueError("encoder transfer backend is unsupported")

    with pytest.raises(ValueError, match="encoder transfer backend is unsupported"):
        allow_encoder_disaggregation(rejected_for_another_reason, server_args)

    def rejected_with_another_architecture_error(_arguments: object) -> None:
        raise ValueError(
            "Model type Gemma4UnifiedForConditionalGeneration is not supported for encoder "
            "disaggregation."
        )

    with pytest.raises(ValueError, match="Gemma4UnifiedForConditionalGeneration"):
        allow_encoder_disaggregation(rejected_with_another_architecture_error, server_args)
