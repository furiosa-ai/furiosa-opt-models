"""The real Omni speech route applies the shared Base request contract before generation."""

from __future__ import annotations

import asyncio
import base64
import io
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from vllm.sampling_params import SamplingParams

from furiosa_opt_vllm.omni.speech import register
from furiosa_opt_vllm.platform import FuriosaPlatform

pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:`vllm.entrypoints.openai.api_server` is deprecated.*:DeprecationWarning"
    ),
    pytest.mark.filterwarnings("ignore:'audioop' is deprecated.*:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore::DeprecationWarning:vllm_omni\\..*"),
]


def speech_request(**fields: Any) -> Any:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

    return OpenAICreateSpeechRequest(**fields)


async def create_speech(server: Any, request: Any) -> Any:
    from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech

    return await OmniOpenAIServingSpeech.create_speech(server, request)


def reference() -> str:
    output = io.BytesIO()
    sf.write(output, np.zeros(2400, np.float32), 24000, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode()


@pytest.fixture
def boundary(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[Any], list[Any]]:
    from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
    from vllm_omni.entrypoints.openai.tts_adapters.qwen3_tts import Qwen3TTSAdapter

    monkeypatch.setattr(Qwen3TTSAdapter, "validate", Qwen3TTSAdapter.validate)
    monkeypatch.setattr(
        Qwen3TTSAdapter, "apply_sampling_overrides", Qwen3TTSAdapter.apply_sampling_overrides
    )
    register()
    monkeypatch.setattr(FuriosaPlatform, "host_sampled", True)
    requests: list[Any] = []
    captured: list[Any] = []

    def generate(**kwargs: Any) -> None:
        captured.extend(kwargs["sampling_params_list"])

    async def check_model(request: Any) -> None:
        return None

    server = SimpleNamespace(
        uploaded_speakers={"alice": {}},
        _max_instructions_length=512,
        engine_client=SimpleNamespace(
            errored=False,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(tts_model_type="base"),
                model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            ),
            default_sampling_params_list=[
                SamplingParams(temperature=0.9, top_k=50, repetition_penalty=1.05)
            ],
            generate=generate,
        ),
        model_config=SimpleNamespace(async_chunk=False),
        _diffusion_mode=False,
        _is_tts=True,
        _tts_model_type="qwen3_tts",
        _get_available_speakers=lambda: set(),
        _validate_ref_audio_format=lambda value: None,
        _validate_speech_sample_rate=lambda request: None,
        _check_model=check_model,
        _track_ref_audio_artifact_warmup=lambda *args, **kwargs: None,
        _tts_x_vector_only=OmniOpenAIServingSpeech._tts_x_vector_only,
        _speech_output_policies={},
        _build_speech_usage_headers=lambda value: {},
        create_error_response=lambda message, **kwargs: SimpleNamespace(
            status_code=kwargs.get("status_code", 400), detail=str(message)
        ),
    )
    server._prepare_speech_generation = MethodType(
        OmniOpenAIServingSpeech._prepare_speech_generation, server
    )
    adapter = Qwen3TTSAdapter(SimpleNamespace(server=server))

    async def build(request: Any, *args: Any) -> SimpleNamespace:
        requests.append(request)
        return SimpleNamespace(
            prompt={"prompt": request.input},
            tts_params={"task_type": ["Base"], "x_vector_only_mode": [request.x_vector_only_mode]},
            model_type="Base",
            warmup_artifact_key=None,
            output_policy=None,
        )

    adapter.build = build
    server._get_tts_adapter = lambda: adapter

    async def audio_bytes(request: Any, **kwargs: Any) -> tuple[bytes, str]:
        await OmniOpenAIServingSpeech._prepare_speech_generation(server, request)
        return b"RIFF", "audio/wav"

    server._generate_audio_bytes = audio_bytes
    return server, requests, captured


@pytest.mark.parametrize("transcript", [None, "", " ", "reference words"])
def test_public_default_mode_sampling_and_seed(boundary: Any, transcript: str | None) -> None:
    server, requests, captured = boundary
    request = speech_request(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="hello",
        ref_audio=reference(),
        ref_text=transcript,
        seed=17,
    )
    response = asyncio.run(create_speech(server, request))
    assert response.status_code == 200
    assert request.response_format == "wav"
    assert requests[0].x_vector_only_mode == (not transcript or not transcript.strip())
    (params,) = captured
    assert (
        params.temperature,
        params.top_k,
        params.top_p,
        params.repetition_penalty,
        params.seed,
    ) == (0.9, 50, 1.0, 1.05, 17)
    assert params.extra_args == {"tts_local_seed": 17}
    FuriosaPlatform.validate_request({"type": "tokens", "prompt_token_ids": [1]}, params)


def test_public_instructions_language_and_sampling_are_consumed(boundary: Any) -> None:
    server, requests, captured = boundary
    request = speech_request(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="hello",
        ref_audio=reference(),
        instructions="Speak calmly.",
        language="ENGLISH",
        extra_params={"temperature": 0.5, "top_k": 7, "top_p": 0.8, "repetition_penalty": 0.75},
    )
    response = asyncio.run(create_speech(server, request))
    assert response.status_code == 200
    assert (requests[0].instructions, requests[0].language) == ("Speak calmly.", "English")
    (params,) = captured
    assert (params.temperature, params.top_k, params.top_p, params.repetition_penalty) == (
        0.5,
        7,
        0.8,
        0.75,
    )
    assert not params.extra_args
    FuriosaPlatform.validate_request({"type": "tokens", "prompt_token_ids": [1]}, params)


def test_public_explicit_x_vector_ignores_reference_transcript(boundary: Any) -> None:
    server, requests, _ = boundary
    request = speech_request(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="hello",
        ref_audio=reference(),
        ref_text="reference words",
        x_vector_only_mode=True,
    )
    response = asyncio.run(create_speech(server, request))
    assert response.status_code == 200
    assert requests[0].x_vector_only_mode is True and requests[0].ref_text is None


@pytest.mark.parametrize(
    "fields",
    [
        {"x_vector_only_mode": False},
        {"task_type": "CustomVoice", "voice": "alice"},
        {"task_type": "VoiceDesign"},
        {"voice": "CustomVoice"},
        {"voice": "VoiceDesign"},
        {"language": "Unknown"},
        {"stream": True, "response_format": "wav"},
        {"stream_format": "audio"},
        {"speed": 2.0},
        {"extra_params": {"min_p": 0.1}},
    ],
)
def test_public_refuses_unsupported_controls_before_upstream_rewrite(
    boundary: Any, fields: dict[str, Any]
) -> None:
    server, requests, captured = boundary
    server._validate_speech_streaming_request = lambda *args, **kwargs: ("wav", None)
    request = speech_request(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base", input="hello", ref_audio=reference(), **fields
    )
    response = asyncio.run(create_speech(server, request))
    assert response.status_code == 400
    assert requests == [] and captured == []


def test_malformed_metadata_is_the_same_public_400(
    boundary: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, requests, captured = boundary
    clip = reference()
    monkeypatch.setattr(
        sf, "info", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("malformed metadata"))
    )
    request = speech_request(model="Qwen/Qwen3-TTS-12Hz-1.7B-Base", input="hello", ref_audio=clip)
    response = asyncio.run(create_speech(server, request))
    assert response.status_code == 400
    assert response.detail == "ref_audio must contain a readable audio clip"
    assert requests == [] and captured == []


def test_public_streaming_pcm_allowed_when_async_chunk_enabled(boundary: Any) -> None:
    server, requests, _ = boundary
    server.model_config.async_chunk = True
    clip = reference()
    request = speech_request(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="hello",
        ref_audio=clip,
        ref_text="reference words",
        stream=True,
        stream_format="audio",
        response_format="pcm",
    )
    asyncio.run(server._prepare_speech_generation(request))
    assert requests[0].response_format == "pcm"
    assert requests[0].stream is True
    assert requests[0].stream_format == "audio"
    # Second request with identical inline base64 clip hits cache with identical normalized WAV.
    request2 = speech_request(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="hello again",
        ref_audio=clip,
        ref_text="reference words",
        stream=True,
        response_format="pcm",
    )
    asyncio.run(server._prepare_speech_generation(request2))
    assert requests[1].ref_audio == requests[0].ref_audio


def test_public_refuses_remote_urls_and_local_paths(boundary: Any, tmp_path: Any) -> None:
    server, requests, _ = boundary
    clip = reference()
    path = tmp_path / "reference.wav"
    path.write_bytes(base64.b64decode(clip.partition(",")[2]))
    for bad in [
        "http://169.254.169.254/latest/meta-data/",
        "https://example.test/reference.wav",
        path.as_uri(),
        str(path),
        "/etc/passwd",
    ]:
        request = speech_request(
            model="Qwen/Qwen3-TTS-12Hz-1.7B-Base", input="hello", ref_audio=bad
        )
        response = asyncio.run(create_speech(server, request))
        assert response.status_code == 400
        assert "base64 audio clip or data URI" in response.detail
    assert requests == []


def test_public_clips_resampling_fir_overshoot(boundary: Any) -> None:
    server, requests, _ = boundary
    step = np.where((np.arange(1600) // 16) % 2 == 0, 1.0, -1.0).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, step, 16000, format="WAV", subtype="FLOAT")
    clip = "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    request = speech_request(model="Qwen/Qwen3-TTS-12Hz-1.7B-Base", input="hello", ref_audio=clip)
    asyncio.run(server._prepare_speech_generation(request))
    assert len(requests) == 1
    samples, rate = sf.read(
        io.BytesIO(base64.b64decode(requests[0].ref_audio.partition(",")[2])),
        dtype="float32",
        always_2d=True,
    )
    assert rate == 24000
    assert np.isfinite(samples).all()
    assert float(np.abs(samples).max()) <= 1.0
