"""vLLM's audio routes serve Qwen3-ASR transcription and Qwen3-TTS Base voice cloning."""

from __future__ import annotations

import array
import base64
import io
import json
import math
import urllib.request
import wave

import pytest
from integrations.conftest import INVENTORY, REPO_ROOT
from integrations.speech_test_assets import assert_transcript, qwen3_asr_clip
from integrations.vllm_test_support import serve

ASR = "Qwen/Qwen3-ASR-1.7B-hf"
TTS = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TTS_DEPLOY = REPO_ROOT / "integrations/furiosa-opt-vllm/furiosa_opt_vllm/omni/qwen3_tts.yaml"


def _tone_wav(rate: int = 24_000, seconds: float = 1.0) -> bytes:
    """A deterministic, non-silent mono WAV clip for the speech endpoints."""
    samples = array.array(
        "h",
        (
            round(
                32767
                * (
                    0.12 * math.sin(2 * math.pi * 180 * at / rate)
                    + 0.025 * math.sin(2 * math.pi * 360 * at / rate)
                )
            )
            for at in range(round(rate * seconds))
        ),
    )
    output = io.BytesIO()
    with wave.open(output, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(samples.tobytes())
    return output.getvalue()


def _multipart_transcription(clip: bytes, model: str) -> tuple[bytes, str]:
    boundary = "furiosa-qwen3-asr"
    body = b"\r\n".join(
        [
            f"--{boundary}".encode(),
            b'Content-Disposition: form-data; name="file"; filename="speech.wav"',
            b"Content-Type: audio/wav",
            b"",
            clip,
            f"--{boundary}".encode(),
            b'Content-Disposition: form-data; name="model"',
            b"",
            model.encode(),
            f"--{boundary}".encode(),
            b'Content-Disposition: form-data; name="response_format"',
            b"",
            b"json",
            f"--{boundary}--".encode(),
            b"",
        ]
    )
    return body, f"multipart/form-data; boundary={boundary}"


@pytest.mark.feature("Speech transcription")
def test_qwen3_asr_transcribes_wav_over_vllm() -> None:
    """The OpenAI transcription route returns the pinned clip's expected transcript."""
    directory = INVENTORY.test_snapshot(ASR)
    clip, expected = qwen3_asr_clip()
    body, content_type = _multipart_transcription(clip, ASR)
    with serve(
        [
            directory,
            "--trust-remote-code",
            "--max-model-len",
            "1024",
            "--served-model-name",
            ASR,
        ]
    ) as url:
        response = urllib.request.urlopen(
            urllib.request.Request(
                f"{url}/v1/audio/transcriptions",
                body,
                {"Content-Type": content_type},
            ),
            timeout=300,
        )
        with response:
            result = json.load(response)
    assert_transcript(result.get("text", ""), expected)


@pytest.mark.feature("Speech generation")
def test_qwen3_tts_returns_wav_over_vllm_omni() -> None:
    """The two-stage vLLM-Omni speech route returns a non-silent WAV voice clone."""
    _tts_wav(_tone_wav(), "A short reference sentence.")


@pytest.mark.feature("Speech generation")
def test_qwen3_tts_clones_pinned_reference_over_vllm_omni() -> None:
    """The pinned 74-frame reference and transcript exercise native codec-row blocks."""
    clip, transcript = qwen3_asr_clip()
    _tts_wav(clip, transcript, instructions="Speak calmly and clearly.", sampling=True)


@pytest.mark.feature("Speech generation")
def test_qwen3_tts_returns_wav_without_reference_text() -> None:
    """Omitting the transcript preserves Base x-vector cloning in vLLM-Omni."""
    _tts_wav(_tone_wav(), None)


def _tts_wav(
    clip: bytes, transcript: str | None, *, instructions: str | None = None, sampling: bool = False
) -> None:
    directory = INVENTORY.test_snapshot(TTS)
    reference = "data:audio/wav;base64," + base64.b64encode(clip).decode("ascii")
    fields = {
        "model": TTS,
        "input": "A short test sentence.",
        "task_type": "Base",
        "ref_audio": reference,
        "ref_text": transcript,
        "instructions": instructions,
        "language": "English",
        "response_format": "wav",
        # The 12 Hz codec needs room to finish the sentence and emit codec EOS.
        "max_new_tokens": 512,
        "seed": 17,
    }
    if sampling:
        fields.update(temperature=0, top_k=0, top_p=1, repetition_penalty=1)
    body = json.dumps(fields).encode()
    with serve(
        [
            directory,
            "--omni",
            "--trust-remote-code",
            "--deploy-config",
            str(TTS_DEPLOY),
            "--served-model-name",
            TTS,
        ],
        chips=2,
    ) as url:
        response = urllib.request.urlopen(
            urllib.request.Request(
                f"{url}/v1/audio/speech",
                body,
                {"Content-Type": "application/json"},
            ),
            timeout=300,
        )
        with response:
            payload = response.read()
    with wave.open(io.BytesIO(payload), "rb") as audio:
        assert audio.getframerate() == 24_000
        assert audio.getnframes() > 0
        samples = array.array("h")
        samples.frombytes(audio.readframes(audio.getnframes()))
    assert max(abs(sample) for sample in samples) > 32
