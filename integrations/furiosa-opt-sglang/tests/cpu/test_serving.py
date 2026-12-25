"""The Qwen3-TTS HTTP route rejects incompatible models and invalid reference audio early."""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from fastapi import HTTPException

from furiosa_opt_sglang.serving import SpeechRequest, speech
from furiosa_opt_sglang.tts import Speech, _reference_wave

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sglang.srt.managers.io_struct import GenerateReqInput

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("task", ["CustomVoice", "VoiceDesign"])
def test_speech_request_refuses_unsupported_tasks(task: str) -> None:
    """A vLLM-style unsupported task field must not be ignored and served as Base."""
    with pytest.raises(ValueError, match="Base"):
        SpeechRequest(input="hello", ref_audio="clip", task_type=task)


@pytest.mark.parametrize("model_type", ["custom_voice", "voice_design"])
def test_speech_load_refuses_unsupported_checkpoint_modes(model_type: str) -> None:
    """Reject other TTS modes before accessing or loading their device stages."""
    with pytest.raises(ValueError, match="supports only Base"):
        Speech.load(object(), SimpleNamespace(tts_model_type=model_type))


@pytest.mark.feature("Speech generation")
@pytest.mark.filterwarnings(
    "ignore:Triton is not supported on current platform, roll back to CPU.:UserWarning"
)
def test_speech_route_registers_beside_included_routers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plugin installs its speech endpoint when FastAPI keeps included router records."""
    from fastapi import APIRouter, FastAPI
    from sglang.srt.entrypoints import http_server

    from furiosa_opt_sglang.hooks import register

    app = FastAPI()
    router = APIRouter()
    router.add_api_route("/existing", lambda: None)
    app.include_router(router)
    monkeypatch.setattr(http_server, "app", app)

    register()

    routes = [route for route in app.routes if getattr(route, "path", None) == "/v1/audio/speech"]
    assert len(routes) == 1
    assert routes[0].endpoint is speech


@pytest.mark.feature("Speech generation")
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


@pytest.mark.feature("Speech generation")
def test_speech_route_uses_the_tokenizer_eos_for_the_scheduled_response() -> None:
    """The published outer config omits EOS; the worker emits its text tokenizer's EOS."""
    from furiosa_opt_sglang.request import validate_request

    config = SimpleNamespace(
        architectures=["Qwen3TTSForConditionalGeneration"],
        eos_token_id=None,
        talker_config=SimpleNamespace(codec_language_id={}),
    )
    manager = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config, vocab_size=3072),
        tokenizer=SimpleNamespace(eos_token_id=151645),
        preferred_sampling_params=None,
    )
    submitted: list[GenerateReqInput] = []

    async def generate(
        request: GenerateReqInput, raw_request: object
    ) -> AsyncIterator[dict[str, object]]:
        validate_request(manager, request, request.input_ids)
        submitted.append(request)
        yield {"meta_info": {"furiosa_audio": [{"samples": [0.0, 0.25, -0.25], "rate": 24000}]}}

    manager.generate_request = generate
    raw_request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                openai_serving_completion=SimpleNamespace(tokenizer_manager=manager)
            )
        )
    )
    response = asyncio.run(
        speech(SpeechRequest(input="hello", ref_audio=_valid_reference()), raw_request)
    )
    assert response.media_type == "audio/wav"
    assert response.body[:4] == b"RIFF"
    assert submitted[0].sampling_params["stop_token_ids"] == [151645]
    assert submitted[0].sampling_params["max_new_tokens"] == 512


def _valid_reference() -> str:
    output = io.BytesIO()
    with wave.open(output, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(24000)
        clip.writeframes(bytes(4800))
    return "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode()


@pytest.mark.feature("Speech generation")
def test_refuses_invalid_reference_text_before_tokenization_or_audio_decode() -> None:
    """Malformed reference text fails before expensive request preparation."""
    model = object.__new__(Speech)

    with pytest.raises(ValueError, match="ref_text must be a string or null"):
        model.build(
            {"text": "hello", "ref_text": {}, "ref_audio": "not-base64"},
            16,
        )


@pytest.mark.feature("Speech generation")
def test_refuses_malformed_reference_base64() -> None:
    with pytest.raises(ValueError, match="valid base64"):
        _reference_wave("data:audio/wav;base64,%%%", 24_000)


@pytest.mark.feature("Speech generation")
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
