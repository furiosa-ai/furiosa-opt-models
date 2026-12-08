"""SGLang's encoder scheduling and preprocessing contracts without a device."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality

from furiosa_opt_sglang.encoder import EncoderModel
from furiosa_opt_sglang.encoder_adapters.positioned_encoder import PositionedEncoderAdapter


def test_gemma4_audio_token_counts_follow_valid_frames() -> None:
    """SGLang's generic convolution estimate must not shorten Gemma 4's raw audio frames."""
    result = SimpleNamespace(
        mm_inputs={
            "feature_attention_mask": torch.tensor([[True, True, False], [True, False, False]])
        },
        grid_thw=torch.tensor([3, 3]),
        token_counts=[1, 1],
    )
    PositionedEncoderAdapter().update_token_counts(result, Modality.AUDIO)
    assert result.token_counts == [2, 1]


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
    model_config = SimpleNamespace(model_override_args={"override": True})
    adapter = object()
    loaded_encoder = object()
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

    class LoadOptions:
        def load(self, checkpoint_value: object, device: object) -> object:
            calls["load"] = (checkpoint_value, device)
            return loaded_encoder

    monkeypatch.setattr(runtime_context, "get_model", lambda: settings)
    monkeypatch.setattr(checkpoint, "checkout", lambda *_args: str(model_dir))
    monkeypatch.setattr(decoder, "Location", Location)
    monkeypatch.setattr(engine, "Placement", Placement)
    monkeypatch.setattr(engine, "Device", Device)
    monkeypatch.setattr(engine, "EncoderLoadOptions", LoadOptions)

    loaded = encoder._load_encoder_model(model_config, 3, adapter)

    assert calls["location"] == (str(model_dir), {"model_type": "test", "override": True})
    device = calls["device"]
    assert isinstance(device, Device)
    assert device.placement == ([3], decoder.PES)
    assert calls["load"] == ("mapped-checkpoint", calls["device"])
    assert loaded.encoder is loaded_encoder
    assert loaded.adapter is adapter


def test_encoder_model_preserves_adapter_item_order_without_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wrapper preserves one rowwise engine input per SGLang item, in order."""
    import furiosa_opt_engine as engine

    class HostBuffer(bytearray):
        def slice(self, offset: int, size: int) -> memoryview:
            return memoryview(self)[offset : offset + size]

    monkeypatch.setattr(engine, "HostBuffer", HostBuffer)

    class Transfer:
        def wait(self) -> None:
            pass

    class Buffer:
        def __init__(self, values: torch.Tensor) -> None:
            self.raw = values.to(torch.bfloat16).view(torch.uint8).numpy().tobytes()

        def __len__(self) -> int:
            return len(self.raw)

        def to_host(self, host: bytearray) -> Transfer:
            memoryview(host)[:] = self.raw
            return Transfer()

    class Rows:
        def __init__(self, values: list[int]) -> None:
            self.shape = (len(values), 1)
            self.buffer = Buffer(torch.tensor(values).reshape(-1, 1))

    class Encoder:
        vision_input_width = 1
        audio_input_width = 1
        output_width = 1

        def vision(self, items: list[list[int]]) -> list[Rows]:
            return [Rows(item) for item in items]

        def audio(self, items: list[list[int]]) -> list[Rows]:
            return [Rows(item) for item in items]

    class Adapter:
        def prepare_vision(
            self, item: object, _modality: str, _input_width: int, _device: object
        ) -> list[int]:
            return item.vision_rows

        def prepare_audio(self, item: object, _input_width: int, _device: object) -> list[int]:
            return item.audio_rows

    model = EncoderModel(Encoder(), None, Adapter())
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

    from furiosa_opt_sglang.encoder import allow_registered_encoder_disaggregation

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

    assert allow_registered_encoder_disaggregation(rejected_by_architecture, server_args) is None

    def rejected_for_another_reason(_arguments: object) -> None:
        raise ValueError("encoder transfer backend is unsupported")

    with pytest.raises(ValueError, match="encoder transfer backend is unsupported"):
        allow_registered_encoder_disaggregation(rejected_for_another_reason, server_args)
