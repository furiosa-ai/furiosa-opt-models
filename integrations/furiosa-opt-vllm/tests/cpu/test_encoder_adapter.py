"""Framework media fields mapped to engine inputs without creating an NPU device."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_video_adapter_uses_processor_position_field(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.encoder_adapters.positioned_encoder import PositionedEncoderAdapter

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
    real_host_tensor = engine.HostTensor

    class HostTensor:
        def __init__(self, tensor: engine.HostTensor) -> None:
            self.tensor: engine.HostTensor = tensor

        @classmethod
        def from_dlpack(cls, rows: object) -> HostTensor:
            return cls(real_host_tensor.from_dlpack(rows))

        def to_hbm(self, actual_device: object) -> object:
            captured["tensor"] = self.tensor
            captured["device"] = actual_device
            return uploaded

    def image(patches: object, positions: list[list[int]]) -> object:
        captured["patches"] = patches
        captured["positions"] = positions
        return built

    monkeypatch.setattr(engine, "HostTensor", HostTensor)
    monkeypatch.setattr(engine.encoder, "Image", image)

    result = PositionedEncoderAdapter().prepare_vision(feature, device)

    tensor = captured["tensor"]
    assert isinstance(tensor, real_host_tensor)
    assert tensor.dtype == "bfloat16"
    assert tensor.numpy().tolist() == [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
    assert captured["device"] is device
    assert captured["patches"] is uploaded
    assert captured["positions"] == [[0, 0], [0, 1], [1, 0]]
    assert result is built


def test_audio_adapter_filters_padded_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.encoder_adapters.positioned_encoder import PositionedEncoderAdapter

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
    real_host_tensor = engine.HostTensor

    class HostTensor:
        def __init__(self, tensor: engine.HostTensor) -> None:
            self.tensor: engine.HostTensor = tensor

        @classmethod
        def from_dlpack(cls, rows: object) -> HostTensor:
            return cls(real_host_tensor.from_dlpack(rows))

        def to_hbm(self, actual_device: object) -> object:
            captured["tensor"] = self.tensor
            captured["device"] = actual_device
            return uploaded

    def audio(frames: object) -> object:
        captured["frames"] = frames
        return built

    monkeypatch.setattr(engine, "HostTensor", HostTensor)
    monkeypatch.setattr(engine.encoder, "Audio", audio)

    result = PositionedEncoderAdapter().prepare_audio(feature, device)

    tensor = captured["tensor"]
    assert isinstance(tensor, real_host_tensor)
    assert tensor.dtype == "bfloat16"
    assert tensor.numpy().tolist() == [[1.0, 10.0], [3.0, 30.0]]
    assert captured["device"] is device
    assert captured["frames"] is uploaded
    assert result is built
