"""OpenAI-compatible speech routes backed by SGLang's scheduled model worker."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import soundfile as sf
from fastapi import HTTPException, Request
from fastapi.responses import Response
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from sglang.srt.managers.io_struct import GenerateReqInput

from furiosa_opt_engine._speech_request import normalize
from furiosa_opt_sglang.request import TTS
from furiosa_opt_sglang.tts import (
    _assistant_text,
    _instruct_text,
    _reference_text,
    reference_frame_count,
)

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
    """A Base clone with optional transcript and one URL, file or base64 reference clip."""

    model_config = ConfigDict(extra="allow")
    model: str = "default"
    input: str
    voice: str | dict[str, str] | None = Field(
        default="Base", validation_alias=AliasChoices("voice", "speaker")
    )
    task_type: Literal["Base"] | None = None
    ref_audio: str | list[str]
    ref_text: str | None = None
    instructions: str | None = None
    x_vector_only_mode: bool | None = None
    non_streaming_mode: bool | None = None
    language: str | None = "Auto"
    response_format: Literal["wav"] = "wav"
    temperature: float | None = Field(default=None, strict=True)
    top_p: float | None = Field(default=None, strict=True)
    top_k: int | None = Field(default=None, strict=True)
    repetition_penalty: float | None = Field(default=None, strict=True)
    extra_params: dict[str, Any] | None = None
    max_new_tokens: int = Field(default=512, ge=3, le=2048)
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
    try:
        values = normalize(request.model_dump(exclude_unset=True), languages)
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    language = values["language"].lower()
    control_rows = 4 if language in languages else 3
    placeholder_count = 3 + control_rows + 2 + 1
    context = not values["x_vector_only_mode"]
    if context:
        rate = int(getattr(getattr(config, "speaker_encoder_config", None), "sample_rate", 24000))
        try:
            placeholder_count += reference_frame_count(values["ref_audio"], rate)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    if values["instructions"]:
        placeholder_count += len(
            manager.tokenizer(_instruct_text(values["instructions"]))["input_ids"]
        )
    if values["non_streaming_mode"]:
        text_rows = len(manager.tokenizer(_assistant_text(values["input"]))["input_ids"][3:-5]) + 1
        if context:
            text_rows += len(
                manager.tokenizer(_reference_text(values["ref_text"]))["input_ids"][3:-2]
            )
        placeholder_count += text_rows
    params: dict[str, Any] = {
        "temperature": values["temperature"],
        "top_p": values["top_p"],
        "top_k": values["top_k"],
        "repetition_penalty": values["repetition_penalty"],
        # The worker enforces the TTS two-frame minimum before it accepts codec EOS.
        "min_new_tokens": 0,
        "max_new_tokens": values["max_new_tokens"],
        # The outer speech config has no text EOS; the worker emits the tokenizer's EOS.
        "stop_token_ids": _eos_ids(manager.tokenizer.eos_token_id),
        "custom_params": {
            TTS: {
                "text": values["input"],
                "ref_audio": values["ref_audio"],
                "ref_text": values["ref_text"],
                "task_type": values["task_type"],
                "voice": values["voice"],
                "language": values["language"],
                "instruct": values["instructions"],
                "x_vector_only_mode": values["x_vector_only_mode"],
                "non_streaming_mode": values["non_streaming_mode"],
            }
        },
    }
    if values["seed"] is not None:
        params["sampling_seed"] = values["seed"]
    generated = GenerateReqInput(
        input_ids=[0] * placeholder_count,
        sampling_params=params,
        stream=False,
    )
    encoded: Any = None
    async for result in manager.generate_request(generated, raw_request):
        metadata = result.get("meta_info", {})
        if TTS_AUDIO := metadata.get("furiosa_audio"):
            error = _audio_error(TTS_AUDIO)
            if error:
                raise HTTPException(status_code=503, detail=error)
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


def _audio_error(value: Any) -> str | None:
    if isinstance(value, dict) and "error" in value:
        return str(value["error"])
    if isinstance(value, (list, tuple)):
        for item in reversed(value):
            if found := _audio_error(item):
                return found
    return None


def _eos_ids(value: object) -> list[int]:
    if isinstance(value, int):
        return [value]
    if isinstance(value, list) and value and all(isinstance(token, int) for token in value):
        return value
    raise ValueError("Qwen3-TTS config must define at least one text EOS token")
