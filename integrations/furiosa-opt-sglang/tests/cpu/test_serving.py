"""The Qwen3-TTS HTTP route rejects incompatible models and invalid reference audio early."""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from furiosa_opt_sglang.serving import SpeechRequest, speech
from furiosa_opt_sglang.tts import Speech, _reference_wave

pytestmark = pytest.mark.cpu


@pytest.mark.feature("Qwen3-TTS speech generation")
def test_speech_route_refuses_non_tts_model_before_config_access() -> None:
    """A speech request on ASR gets a client error instead of a talker-config server error."""
    config = SimpleNamespace(architectures=["Qwen3ASRForConditionalGeneration"])
    manager = SimpleNamespace(model_config=SimpleNamespace(hf_config=config))
    raw_request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                openai_serving_completion=SimpleNamespace(tokenizer_manager=manager)
            )
        )
    )
    request = SpeechRequest(input="hello", ref_audio="not-base64")

    with pytest.raises(HTTPException) as raised:
        asyncio.run(speech(request, raw_request))

    assert raised.value.status_code == 400
    assert raised.value.detail == "/v1/audio/speech requires Qwen3TTSForConditionalGeneration"


@pytest.mark.feature("Qwen3-TTS speech generation")
def test_refuses_reference_text_before_tokenization_or_audio_decode() -> None:
    """Unsupported reference-text cloning fails before expensive request preparation."""
    model = object.__new__(Speech)

    with pytest.raises(ValueError, match="without ref_text"):
        model.build(
            {"text": "hello", "ref_text": "transcript", "ref_audio": "not-base64"},
            16,
        )


@pytest.mark.feature("Qwen3-TTS speech generation")
def test_refuses_malformed_reference_base64() -> None:
    with pytest.raises(ValueError, match="valid base64"):
        _reference_wave("data:audio/wav;base64,%%%", 24_000)


@pytest.mark.feature("Qwen3-TTS speech generation")
def test_refuses_oversized_reference_before_wave_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 2048-frame speaker limit is checked from WAV metadata before decoding samples."""
    output = io.BytesIO()
    with wave.open(output, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(24_000)
        clip.writeframes(bytes(24_000 * 23 * 2))
    reference = "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode("ascii")

    def decode_samples(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("oversized WAV samples were decoded before the metadata limit")

    monkeypatch.setattr("furiosa_opt_sglang.tts.sf.read", decode_samples)
    with pytest.raises(ValueError, match="5 to 2048 mel frames"):
        _reference_wave(reference, 24_000)
