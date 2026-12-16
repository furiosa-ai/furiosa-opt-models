"""Reference transcript and codec rows follow the Base streaming voice-clone contract."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from furiosa_opt_sglang.tts import Speech

pytestmark = pytest.mark.cpu


class Speaker:
    def __init__(self) -> None:
        self.frame_batches: list[int] = []

    @staticmethod
    def text(ids: list[int]) -> torch.Tensor:
        return torch.tensor(ids, dtype=torch.float32).reshape(-1, 1)

    @staticmethod
    def codec(ids: list[int]) -> torch.Tensor:
        return Speaker.text([1000 + token for token in ids])

    @staticmethod
    def add(pairs: list[tuple[torch.Tensor | None, torch.Tensor | None]]) -> torch.Tensor:
        return torch.cat([sum(row for row in pair if row is not None) for pair in pairs])

    def frame_rows(self, frames: list[list[int]], texts: list[torch.Tensor]) -> torch.Tensor:
        assert len(frames) == len(texts) <= 16
        self.frame_batches.append(len(frames))
        return torch.cat([text + sum(frame) for frame, text in zip(frames, texts, strict=True)])


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Speech:
    result = Speech.__new__(Speech)
    result.speaker = Speaker()
    result.pad, result.bos, result.text_eos = (torch.tensor([[float(n)]]) for n in (900, 901, 902))
    result.talker = SimpleNamespace(
        codec_language_id={},
        codec_nothink_id=40,
        codec_think_bos_id=41,
        codec_think_eos_id=42,
        codec_bos_id=43,
    )
    result.rate, result.directory, result.device = 24000, "/checkpoint", object()

    def tokenize(text: str) -> dict[str, list[int]]:
        if text == "<|im_start|>user\ncalm<|im_end|>\n":
            return {"input_ids": [41, 42, 43, 44, 45]}
        if text == "<|im_start|>assistant\nreference words<|im_end|>\n":
            return {"input_ids": [10, 11, 12, 21, 22, 23, 24, 97, 98]}
        assert text == "<|im_start|>assistant\ntarget words<|im_end|>\n<|im_start|>assistant\n"
        return {"input_ids": [10, 11, 12, 31, 32, 33, 94, 95, 96, 97, 98]}

    result.tokenizer = tokenize
    monkeypatch.setattr(
        "furiosa_opt_sglang.tts._reference_wave", lambda value, rate: np.zeros(5760, np.float32)
    )
    monkeypatch.setattr(Speech, "_voice", lambda self, samples: torch.tensor([[903.0]]))
    return result


def test_instructions_and_non_streaming_text_rows_follow_the_shared_prompt(model: Speech) -> None:
    prompt = model.build(
        {
            "text": "target words",
            "ref_audio": "clip",
            "instruct": "calm",
            "non_streaming_mode": True,
        },
        18,
    )
    assert prompt.rows.flatten().tolist() == [
        41,
        42,
        43,
        44,
        45,
        10,
        11,
        12,
        1940,
        1941,
        1942,
        1803,
        4049,
        3179,
        3180,
        3181,
        4050,
        1943,
    ]
    assert prompt.texts == [] and prompt.reference == []


@pytest.mark.parametrize("ref_text", [None, "", " \n"])
def test_empty_reference_transcript_preserves_x_vector_prompt(
    model: Speech, ref_text: str | None
) -> None:
    def encode(samples: np.ndarray) -> np.ndarray:
        raise AssertionError("x-vector prompts must not run the speech tokenizer encoder")

    model.speech_encoder = SimpleNamespace(encode=encode)
    prompt = model.build({"text": "target words", "ref_audio": "clip", "ref_text": ref_text}, 9)

    assert prompt.rows.flatten().tolist() == [10, 11, 12, 1940, 1941, 1942, 1803, 4049, 1074]
    assert [row.item() for row in prompt.texts] == [32, 33, 902]
    assert prompt.reference == []
    assert model.speaker.frame_batches == []


def test_transcript_and_codec_frames_align_before_target_text(model: Speech) -> None:
    frames = [[1] * 16, [2] * 16, [3] * 16]
    model.speech_encoder = SimpleNamespace(encode=lambda samples: np.asarray(frames, np.int32))
    prompt = model.build(
        {"text": "target words", "ref_audio": "clip", "ref_text": "reference words"}, 12
    )

    assert prompt.rows.flatten().tolist() == [
        10,
        11,
        12,
        1940,
        1941,
        1942,
        1803,
        4049,
        1064,
        38,
        55,
        72,
    ]
    assert [row.item() for row in prompt.texts] == [31, 32, 33, 902]
    assert prompt.reference == frames


def test_long_reference_frames_use_bounded_frame_batches_and_text_padding(model: Speech) -> None:
    frames = [[index + 1] * 16 for index in range(130)]
    model.speech_encoder = SimpleNamespace(encode=lambda samples: np.asarray(frames, np.int32))
    prompt = model.build(
        {"text": "target words", "ref_audio": "clip", "ref_text": "reference words"}, 139
    )

    assert model.speaker.frame_batches == [16] * 8 + [2]
    assert prompt.rows.shape[0] == 139
    assert prompt.rows[-1].item() == 16 * 130 + 900
    assert prompt.texts == []
    assert prompt.reference == frames


def test_reference_encoder_is_loaded_once_only_when_transcript_is_nonempty(
    model: Speech, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[tuple[object, object]] = []

    def encoder(checkpoint: object, device: object) -> SimpleNamespace:
        created.append((checkpoint, device))
        return SimpleNamespace(encode=lambda samples: np.ones((3, 16), np.int32))

    monkeypatch.setattr("furiosa_opt_sglang.tts.engine.Checkpoint", lambda path: path)
    monkeypatch.setattr("furiosa_opt_sglang.tts.engine.qwen3_tts.SpeechEncoder", encoder)
    model.speech_encoder = None
    model.build({"text": "target words", "ref_audio": "clip"}, 9)
    assert created == []
    for _ in range(2):
        model.build(
            {"text": "target words", "ref_audio": "clip", "ref_text": "reference words"}, 12
        )
    assert created == [(model.directory, model.device)]
