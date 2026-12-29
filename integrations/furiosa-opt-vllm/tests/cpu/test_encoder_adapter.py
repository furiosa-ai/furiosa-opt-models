"""Framework media fields mapped to engine inputs without creating an NPU device."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_video_adapter_uses_processor_position_field(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import furiosa_opt_models as engine
    from furiosa_opt_vllm.encoder.adapt import Positioned

    data = {
        "pixel_values_videos": torch.tensor(
            [[[[1.0, 10.0], [2.0, 20.0]], [[3.0, 30.0], [4.0, 40.0]]]]
        ),
        "pixel_position_ids_videos": torch.tensor([[[[0, 0], [0, 1]], [[1, 0], [-1, -1]]]]),
    }
    feature = SimpleNamespace(
        identifier="video",
        modality="video",
        data=SimpleNamespace(get_data=lambda: data),
    )
    captured: dict[str, object] = {}
    device = object()
    uploaded = object()
    built = object()
    real_tensor = engine.Tensor

    class Tensor:
        def __init__(self, tensor: engine.Tensor[engine.host.Dram]) -> None:
            self.tensor: engine.Tensor[engine.host.Dram] = tensor

        @classmethod
        def from_dlpack(cls, rows: object) -> Tensor:
            return cls(real_tensor.from_dlpack(rows))

        def to_device(self, actual_device: object) -> object:
            captured["tensor"] = self.tensor
            captured["device"] = actual_device
            return uploaded

    def image(patches: object, positions: list[list[int]]) -> object:
        captured["patches"] = patches
        captured["positions"] = positions
        return built

    monkeypatch.setattr(engine, "Tensor", Tensor)
    monkeypatch.setattr(engine.encoder, "Image", image)

    result = Positioned().prepare_vision(feature, device)

    tensor = captured["tensor"]
    assert isinstance(tensor, real_tensor)
    assert tensor.dtype == "bfloat16"
    assert tensor.numpy().tolist() == [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
    assert captured["device"] is device
    assert captured["patches"] is uploaded
    assert captured["positions"] == [[0, 0], [0, 1], [1, 0]]
    assert result is built


def test_audio_adapter_filters_padded_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import furiosa_opt_models as engine
    from furiosa_opt_vllm.encoder.adapt import Positioned

    data = {
        "input_features_padded": torch.tensor([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]]),
        "input_features_mask": torch.tensor([[True, False, True]]),
    }
    feature = SimpleNamespace(
        identifier="audio",
        modality="audio",
        data=SimpleNamespace(get_data=lambda: data),
    )
    captured: dict[str, object] = {}
    device = object()
    uploaded = object()
    built = object()
    real_tensor = engine.Tensor

    class Tensor:
        def __init__(self, tensor: engine.Tensor[engine.host.Dram]) -> None:
            self.tensor: engine.Tensor[engine.host.Dram] = tensor

        @classmethod
        def from_dlpack(cls, rows: object) -> Tensor:
            return cls(real_tensor.from_dlpack(rows))

        def to_device(self, actual_device: object) -> object:
            captured["tensor"] = self.tensor
            captured["device"] = actual_device
            return uploaded

    def clip(frames: object) -> object:
        captured["frames"] = frames
        return built

    monkeypatch.setattr(engine, "Tensor", Tensor)
    monkeypatch.setattr(engine.encoder, "Clip", clip)

    result = Positioned().prepare_audio(feature, device)

    tensor = captured["tensor"]
    assert isinstance(tensor, real_tensor)
    assert tensor.dtype == "bfloat16"
    assert tensor.numpy().tolist() == [[1.0, 10.0], [3.0, 30.0]]
    assert captured["device"] is device
    assert captured["frames"] is uploaded
    assert result is built


@pytest.mark.parametrize(
    ("stored", "asked", "settings", "option"),
    [
        (None, None, None, None),
        ({"quant_method": "fp8"}, "fp8", None, None),
        (None, "fp8_per_tensor", None, "quantization"),
        (None, "online", {"ignore": ["lm_head"]}, "quantization"),
        ({"quant_method": "fp8"}, "fp8", {"linear": "fp8_per_tensor"}, "quantization_config"),
    ],
    ids=["bf16", "stored", "shorthand", "settings", "stored-settings"],
)
def test_refuses_online_quantization(
    stored: object, asked: str | None, settings: object, option: str | None
) -> None:
    """An encoder loads its checkpoint's own weights, and refuses to quantize any of them."""
    from furiosa_opt_vllm import Refused
    from furiosa_opt_vllm.encoder import admit

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        model_config=SimpleNamespace(
            model_arch_config=SimpleNamespace(quantization_config=stored),
            quantization=asked,
            quantization_config=settings,
        ),
    )
    try:
        admit.options(config)
    except Refused as refused:
        assert refused.option == option
    else:
        assert option is None
