"""The shared Base contract runs at the real SGLang public speech route."""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from furiosa_opt_sglang._speech_request import normalize
from furiosa_opt_sglang.serving import SpeechRequest, speech

pytestmark = pytest.mark.cpu


def reference() -> str:
    output = io.BytesIO()
    sf.write(output, np.zeros(2400, np.float32), 24000, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode()


def manager() -> tuple[Any, Any, list[Any]]:
    submitted: list[Any] = []
    model = SimpleNamespace(
        architectures=["Qwen3TTSForConditionalGeneration"],
        talker_config=SimpleNamespace(codec_language_id={"english": 1}),
        speaker_encoder_config=SimpleNamespace(sample_rate=24000),
    )
    managed = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=model),
        tokenizer=SimpleNamespace(
            eos_token_id=151645, __call__=lambda text: {"input_ids": [1] * 5}
        ),
    )

    class Tokenizer:
        eos_token_id = 151645

        def __call__(self, text: str) -> dict[str, list[int]]:
            # Only instruction headings need tokenization in the default prompt mode.
            return {"input_ids": [1] * (12 if text.endswith("<|im_start|>assistant\n") else 5)}

    managed.tokenizer = Tokenizer()

    async def generate(request: Any, raw: Any):
        submitted.append(request)
        yield {"meta_info": {"furiosa_audio": [{"samples": [0.0, 0.25, -0.25], "rate": 24000}]}}

    managed.generate_request = generate
    raw = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                openai_serving_completion=SimpleNamespace(tokenizer_manager=managed)
            )
        )
    )
    return managed, raw, submitted


@pytest.mark.parametrize("transcript", [None, "", "  ", "reference words"])
def test_public_default_mode_and_sampling_propagate(transcript: str | None) -> None:
    _, raw, submitted = manager()
    response = asyncio.run(
        speech(
            SpeechRequest(input="hello", ref_audio=reference(), ref_text=transcript, seed=17), raw
        )
    )
    assert response.status_code == 200
    params = submitted[0].sampling_params
    info = params["custom_params"]["furiosa_tts"]
    assert info["x_vector_only_mode"] == (not transcript or not transcript.strip())
    assert (
        params["temperature"],
        params["top_k"],
        params["top_p"],
        params["repetition_penalty"],
    ) == (0.9, 50, 1.0, 1.05)
    assert params["sampling_seed"] == 17


def test_public_instructions_language_and_nested_sampling_reach_worker() -> None:
    _, raw, submitted = manager()
    request = SpeechRequest(
        input="hello",
        ref_audio=reference(),
        instructions="Speak calmly.",
        language="ENGLISH",
        extra_params={"temperature": 0.5, "top_k": 7, "top_p": 0.8, "repetition_penalty": 0.75},
    )
    asyncio.run(speech(request, raw))
    params = submitted[0].sampling_params
    info = params["custom_params"]["furiosa_tts"]
    assert (info["instruct"], info["language"]) == ("Speak calmly.", "English")
    assert len(submitted[0].input_ids) == 15  # English control rows plus five heading rows.
    assert (
        params["temperature"],
        params["top_k"],
        params["top_p"],
        params["repetition_penalty"],
    ) == (0.5, 7, 0.8, 0.75)


def test_public_explicit_x_vector_ignores_reference_transcript() -> None:
    _, raw, submitted = manager()
    asyncio.run(
        speech(
            SpeechRequest(
                input="hello",
                ref_audio=reference(),
                ref_text="reference words",
                x_vector_only_mode=True,
            ),
            raw,
        )
    )
    info = submitted[0].sampling_params["custom_params"]["furiosa_tts"]
    assert info["x_vector_only_mode"] is True and info["ref_text"] is None


@pytest.mark.parametrize(
    "fields",
    [
        {"x_vector_only_mode": False},
        {"voice": "CustomVoice"},
        {"voice": "VoiceDesign"},
        {"language": "Unknown"},
        {"stream": True},
        {"speed": 2.0},
        {"extra_params": {"min_p": 0.1}},
        {"temperature": float("nan")},
    ],
)
def test_public_refuses_unsupported_controls_before_generation(fields: dict[str, Any]) -> None:
    from fastapi import HTTPException

    _, raw, submitted = manager()
    with pytest.raises(HTTPException) as error:
        asyncio.run(speech(SpeechRequest(input="hello", ref_audio=reference(), **fields), raw))
    assert error.value.status_code == 400
    assert submitted == []


def test_malformed_soundfile_metadata_is_a_public_400(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    _, raw, submitted = manager()
    clip = reference()
    monkeypatch.setattr(
        sf, "info", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("malformed metadata"))
    )
    with pytest.raises(HTTPException) as error:
        asyncio.run(speech(SpeechRequest(input="hello", ref_audio=clip), raw))
    assert error.value.status_code == 400
    assert error.value.detail == "ref_audio must contain a readable audio clip"
    assert submitted == []


@pytest.mark.parametrize(
    "fields",
    [
        {"task_type": "CustomVoice"},
        {"task_type": "VoiceDesign"},
        {"max_new_tokens": 0},
        {"max_new_tokens": 2},
        {"max_new_tokens": 2049},
        {"seed": 2**63},
        {"top_p": 0},
        {"top_k": -2},
        {"repetition_penalty": 0},
    ],
)
def test_shared_contract_rejects_unsupported_tasks_and_bounds(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        normalize({"input": "hello", "ref_audio": reference(), **fields}, ["English"])


def test_shared_reference_forms_resolve_one_clip() -> None:
    clip = reference()
    raw_base64 = clip.partition(",")[2]
    payload = base64.b64decode(raw_base64)
    forms = [clip, [clip], raw_base64]
    normalized = [
        normalize({"input": "hello", "ref_audio": form}, ["English"])["ref_audio"] for form in forms
    ]
    expected, input_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    assert input_rate == 24000
    # FLOAT WAV includes a PEAK timestamp; the model consumes its decoded samples.
    for value in normalized:
        samples, rate = sf.read(
            io.BytesIO(base64.b64decode(value.partition(",")[2])),
            dtype="float32",
            always_2d=True,
        )
        assert rate == 24000
        assert samples.shape == expected.shape == (2400, 1)
        assert samples.dtype == expected.dtype == np.dtype("float32")
        np.testing.assert_array_equal(samples, expected)


def test_shared_contract_refuses_remote_urls_and_local_paths(tmp_path: Any) -> None:
    clip = reference()
    payload = base64.b64decode(clip.partition(",")[2])
    path = tmp_path / "reference.wav"
    path.write_bytes(payload)
    for bad in [
        "http://169.254.169.254/latest/meta-data/",
        "https://example.test/reference.wav",
        path.as_uri(),
        str(path),
        "/etc/passwd",
        "data:audio/wav,not-base64",
    ]:
        with pytest.raises(ValueError, match="base64 audio clip or data URI"):
            normalize({"input": "hello", "ref_audio": bad}, ["English"])


def test_shared_contract_clips_resampling_fir_overshoot() -> None:
    # Full-scale square wave at 16 kHz triggers Gibbs ringing slightly above 1.0 when resampled to
    # 24 kHz with polyphase FIR; valid PCM must be clipped to [-1, 1] rather than rejected.
    step = np.where((np.arange(1600) // 16) % 2 == 0, 1.0, -1.0).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, step, 16000, format="WAV", subtype="FLOAT")
    clip = "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    normalized = normalize({"input": "hello", "ref_audio": clip}, ["English"])["ref_audio"]
    samples, rate = sf.read(
        io.BytesIO(base64.b64decode(normalized.partition(",")[2])),
        dtype="float32",
        always_2d=True,
    )
    assert rate == 24000
    assert np.isfinite(samples).all()
    assert float(np.abs(samples).max()) <= 1.0
