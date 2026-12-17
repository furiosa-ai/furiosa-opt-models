from types import SimpleNamespace

import numpy as np
import torch

from furiosa_opt_vllm import multimodal


class Feature:
    def __init__(self, identifier: str, modality: str, data: dict[str, torch.Tensor]) -> None:
        self.identifier = identifier
        self.modality = modality
        self.data = SimpleNamespace(get_data=lambda: data)
        self.mm_position = SimpleNamespace(get_num_embeds=lambda: 2)


class HbmTensor:
    def __init__(self, rows: int, bits: int = 0) -> None:
        self.shape = (rows, 4)
        self.bits = bits


class Submission:
    def __init__(self, outputs: list[HbmTensor]) -> None:
        self.outputs = outputs

    def to_host_bfloat16_bits(self) -> list[np.ndarray]:
        return [np.full((2, 4), output.bits, dtype=np.uint16) for output in self.outputs]


class Encoder:
    def __init__(self) -> None:
        self.vision_batches: list[list[object]] = []
        self.audio_batches: list[list[object]] = []

    def vision_tracked(self, images: list[object]) -> Submission:
        self.vision_batches.append(images)
        return Submission([HbmTensor(2, bits=index + 1) for index, _ in enumerate(images)])

    def audio_tracked(self, clips: list[object]) -> Submission:
        self.audio_batches.append(clips)
        return Submission([HbmTensor(2, bits=index + 3) for index, _ in enumerate(clips)])


def test_media_encoder_restores_interleaved_items_with_bfloat16_bits(monkeypatch) -> None:
    """Interleaved media share modality calls and keep each output paired with its input."""
    engine = SimpleNamespace(
        HbmTensor=HbmTensor,
        vision_language=SimpleNamespace(
            Image=lambda pixels, positions: (pixels, positions),
            Audio=lambda frames: frames,
        ),
    )
    monkeypatch.setattr(multimodal, "engine", engine)
    monkeypatch.setattr(multimodal, "image", lambda model, pixels, positions: (pixels, positions))
    monkeypatch.setattr(multimodal, "upload", lambda model, rows: HbmTensor(2))

    features = [
        Feature(
            "image",
            "image",
            {"pixel_values": torch.zeros(1), "pixel_position_ids": torch.zeros((1, 2))},
        ),
        Feature(
            "audio",
            "audio",
            {
                "input_features_padded": torch.zeros((2, 640)),
                "input_features_mask": torch.ones(2, dtype=torch.bool),
            },
        ),
        Feature(
            "video",
            "video",
            {
                "pixel_values_videos": torch.zeros((1, 1, 1, 2)),
                "pixel_position_ids_videos": torch.zeros((1, 1, 1, 2)),
            },
        ),
    ]
    encoder = Encoder()

    result = multimodal.embed(SimpleNamespace(encoder=encoder), features)

    assert [len(batch) for batch in encoder.vision_batches] == [2]
    assert [len(batch) for batch in encoder.audio_batches] == [1]
    assert set(result) == {"image", "audio", "video"}
    assert all(
        rows.shape == (2, 4) and host.dtype == torch.bfloat16 for rows, host in result.values()
    )
    assert result["image"][1].view(torch.uint16).unique().tolist() == [1]
    assert result["video"][1].view(torch.uint16).unique().tolist() == [2]
    assert result["audio"][1].view(torch.uint16).unique().tolist() == [3]
