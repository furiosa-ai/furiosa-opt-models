"""OpenAI-compatible speech routes backed by SGLang's scheduled model worker."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import soundfile as sf
from fastapi import HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sglang.srt.managers.io_struct import GenerateReqInput

from furiosa_opt_sglang.request import TTS
from furiosa_opt_sglang.tts import reference_frame_count

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tokenizer_manager import TokenizerManager


def initialize_speech_tokenizer(
    original: Callable[[TokenizerManager], None], manager: TokenizerManager
) -> None:
    """Initialize TTS scheduling tokens while its speech worker processes the reference voice."""
    if "Qwen3TTSForConditionalGeneration" not in (
        manager.model_config.hf_config.architectures or []
    ):
        original(manager)
        return
    from sglang.srt.managers import tokenizer_manager as module

    serving, model = module.get_serving(), module.get_model()
    manager.mm_processor = manager.processor = None
    manager.tokenizer = (
        None
        if serving.skip_tokenizer_init
        else module.get_tokenizer(
            serving.tokenizer_path,
            tokenizer_mode=serving.tokenizer_mode,
            trust_remote_code=model.trust_remote_code,
            revision=model.revision,
            tokenizer_backend=serving.tokenizer_backend,
        )
    )
    manager.async_dynamic_batch_tokenizer = (
        module.AsyncDynamicbatchTokenizer(
            manager.tokenizer,
            max_batch_size=serving.dynamic_batch_tokenizer_batch_size,
            batch_wait_timeout_s=serving.dynamic_batch_tokenizer_batch_timeout,
        )
        if serving.enable_dynamic_batch_tokenizer and not serving.skip_tokenizer_init
        else None
    )


def respond_to_speech_health(scheduler: Scheduler, requests: list[object]) -> None:
    """Use SGLang's scheduler heartbeat for TTS probes that cannot supply a reference voice."""
    if "Qwen3TTSForConditionalGeneration" not in (
        scheduler.model_config.hf_config.architectures or []
    ):
        return
    from sglang.srt.managers.utils import is_health_check_generate_req

    ordinary = []
    for request in requests:
        if is_health_check_generate_req(request):
            scheduler.return_health_check_ipcs.append(getattr(request, "http_worker_ipc", None))
            scheduler.maybe_send_health_check_signal()
        else:
            ordinary.append(request)
    requests[:] = ordinary


class SpeechRequest(BaseModel):
    """A Base clone with optional reference transcript; audio is a base64 WAV data URI."""

    model: str = "default"
    input: str
    voice: Literal["Base"] = "Base"
    ref_audio: str
    ref_text: str | None = None
    language: str = "Auto"
    response_format: Literal["wav"] = "wav"
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    max_new_tokens: int = Field(default=512, ge=2, le=2048)
    seed: int | None = None


async def speech(request: SpeechRequest, raw_request: Request) -> Response:
    """Submit a TTS-tagged request through TokenizerManager and return its decoded waveform."""
    manager = raw_request.app.state.openai_serving_completion.tokenizer_manager
    config = (
        raw_request.app.state.openai_serving_completion.tokenizer_manager.model_config.hf_config
    )
    architectures = getattr(config, "architectures", None) or []
    if "Qwen3TTSForConditionalGeneration" not in architectures:
        raise HTTPException(
            status_code=400,
            detail="/v1/audio/speech requires Qwen3TTSForConditionalGeneration",
        )
    languages = cast("dict[str, int]", config.talker_config.codec_language_id)
    language = request.language.lower()
    control_rows = 4 if language in languages else 3
    placeholder_count = 3 + control_rows + 2 + 1
    if request.ref_text and request.ref_text.strip():
        rate = int(getattr(getattr(config, "speaker_encoder_config", None), "sample_rate", 24000))
        try:
            placeholder_count += reference_frame_count(request.ref_audio, rate)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    params: dict[str, Any] = {
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "repetition_penalty": request.repetition_penalty,
        # The worker enforces the TTS two-frame minimum before it accepts codec EOS.
        "min_new_tokens": 0,
        "max_new_tokens": request.max_new_tokens,
        # The outer speech config has no text EOS; the worker emits the tokenizer's EOS.
        "stop_token_ids": _eos_ids(manager.tokenizer.eos_token_id),
        "custom_params": {
            TTS: {
                "text": request.input,
                "ref_audio": request.ref_audio,
                "ref_text": request.ref_text,
                "language": request.language,
            }
        },
    }
    if request.seed is not None:
        params["sampling_seed"] = request.seed
    generated = GenerateReqInput(
        input_ids=[0] * placeholder_count,
        sampling_params=params,
        stream=False,
    )
    encoded: Any = None
    async for result in manager.generate_request(generated, raw_request):
        metadata = result.get("meta_info", {})
        if TTS_AUDIO := metadata.get("furiosa_audio"):
            encoded = _last_audio(TTS_AUDIO)
    if encoded is None:
        raise HTTPException(status_code=500, detail="Qwen3-TTS returned no waveform")
    samples, rate = encoded
    output = io.BytesIO()
    sf.write(output, samples, rate, format="WAV", subtype="PCM_16")
    return Response(output.getvalue(), media_type="audio/wav")


def _last_audio(value: Any) -> tuple[np.ndarray, int] | None:
    if isinstance(value, dict) and "samples" in value and "rate" in value:
        return np.asarray(value["samples"], dtype=np.float32), int(value["rate"])
    if isinstance(value, (list, tuple)):
        for item in reversed(value):
            found = _last_audio(item)
            if found is not None:
                return found
    return None


def _eos_ids(value: object) -> list[int]:
    if isinstance(value, int):
        return [value]
    if isinstance(value, list) and value and all(isinstance(token, int) for token in value):
        return value
    raise ValueError("Qwen3-TTS config must define at least one text EOS token")
