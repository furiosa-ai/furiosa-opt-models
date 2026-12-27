"""SGLang's encoder scheduling and preprocessing contracts without a device."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from furiosa_opt_sglang.encoder import EncoderModel
from furiosa_opt_sglang.encoder_adapters.positioned_encoder import PositionedEncoderAdapter


def test_encoder_load_uses_decoder_checkpoint_location(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The encoder loader uses the same checkpoint location contract as decoder loading."""
    from sglang.srt import runtime_context

    import furiosa_opt_models as engine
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
    loaded_vision = object()
    loaded_audio = object()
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

    class Vision:
        @classmethod
        def from_checkpoint(cls, checkpoint_value: object) -> Vision:
            instance = cls()
            calls["vision"] = instance
            calls["vision_checkpoint"] = checkpoint_value
            return instance

        def to_device(self, device: object) -> object:
            calls["vision_to_device"] = device
            return loaded_vision

    class Audio:
        @classmethod
        def from_checkpoint(cls, checkpoint_value: object) -> Audio:
            instance = cls()
            calls["audio"] = instance
            calls["audio_checkpoint"] = checkpoint_value
            return instance

        def to_device(self, device: object) -> object:
            calls["audio_to_device"] = device
            return loaded_audio

    monkeypatch.setattr(runtime_context, "get_disagg", lambda: SimpleNamespace(encoder_only=True))
    monkeypatch.setattr(runtime_context, "get_model", lambda: settings)
    monkeypatch.setattr(checkpoint, "checkout", lambda *_args: str(model_dir))
    monkeypatch.setattr(decoder, "Location", Location)
    monkeypatch.setattr(engine, "Placement", Placement)
    monkeypatch.setattr(engine, "Device", Device)
    monkeypatch.setattr(engine, "Vision", Vision)
    monkeypatch.setattr(engine, "Audio", Audio)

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
    assert isinstance(calls["vision"], Vision)
    assert isinstance(calls["audio"], Audio)
    assert calls["vision_checkpoint"] == "mapped-checkpoint"
    assert calls["audio_checkpoint"] == "mapped-checkpoint"
    assert calls["vision_to_device"] is device
    assert calls["audio_to_device"] is device
    assert isinstance(loaded, EncoderModel)
    assert loaded.vision is loaded_vision
    assert loaded.audio is loaded_audio
    assert isinstance(loaded.adapter, PositionedEncoderAdapter)


def test_encoder_model_preserves_adapter_item_order_without_device() -> None:
    """The wrapper preserves one rowwise engine input per SGLang item, in order."""
    import furiosa_opt_models as engine

    class Transfer:
        def wait(self) -> None:
            pass

    class Buffer:
        def __init__(self, values: torch.Tensor) -> None:
            self.raw = values.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()

        def __len__(self) -> int:
            return len(self.raw)

        def to_host(self, device: object, host: engine.HostBuffer) -> Transfer:
            assert device is accelerator
            memoryview(host)[:] = self.raw
            return Transfer()

    class Rows:
        def __init__(self, values: list[int]) -> None:
            self.shape = (len(values), 1)
            self.buffer = Buffer(torch.tensor(values).reshape(-1, 1))

    class Encoder:
        spec = SimpleNamespace(input=1, output=1)

        def forward(self, device: object, items: list[list[int]]) -> list[Rows]:
            assert device is accelerator
            return [Rows(item) for item in items]

    class Adapter:
        def prepare_vision(
            self, item: object, _modality: str, _input_width: int, _device: object
        ) -> list[int]:
            return item.vision_rows

        def prepare_audio(self, item: object, _input_width: int, _device: object) -> list[int]:
            return item.audio_rows

    accelerator = object()
    model = EncoderModel(Encoder(), Encoder(), accelerator, Adapter())
    first = SimpleNamespace(vision_rows=[2, 3], audio_rows=[7, 8])
    second = SimpleNamespace(vision_rows=[5], audio_rows=[9])

    vision = model.get_image_feature([first, second])
    audio = model.get_audio_feature([first, second])

    assert torch.equal(vision, torch.tensor([[2], [3], [5]], dtype=torch.bfloat16))
    assert torch.equal(audio, torch.tensor([[7], [8], [9]], dtype=torch.bfloat16))


def test_encoder_disaggregation_allowlist_bypasses_only_registered_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hook skips SGLang's allowlist refusal without swallowing unrelated errors."""
    from sglang.srt.arg_groups import pd_disaggregation_hook

    from furiosa_opt_sglang.encoder import allow_encoder_disaggregation

    server_args = object()
    monkeypatch.setattr(
        pd_disaggregation_hook,
        "resolving_view",
        lambda _arguments: SimpleNamespace(encoder_only=True),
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
            "Model type Gemma4UnifiedForConditionalGeneration is not supported "
            "for encoder disaggregation. Supported architectures: Qwen3VL, Qwen3.5."
        )

    assert allow_encoder_disaggregation(rejected_by_architecture, server_args) is None

    def rejected_for_another_reason(_arguments: object) -> None:
        raise ValueError("encoder transfer backend is unsupported")

    with pytest.raises(ValueError, match="encoder transfer backend is unsupported"):
        allow_encoder_disaggregation(rejected_for_another_reason, server_args)
