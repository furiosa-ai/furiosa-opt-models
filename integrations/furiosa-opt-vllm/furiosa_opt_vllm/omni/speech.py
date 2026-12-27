"""Apply the shared Base request contract at vLLM-Omni's public TTS adapter boundary."""

from __future__ import annotations

from functools import wraps
from typing import Any

from furiosa_opt_vllm.omni._speech_request import normalize


def register() -> None:
    """Install only the Qwen3-TTS Base adapter rules after platform initialization."""
    from vllm_omni.entrypoints.openai.tts_adapters.qwen3_tts import Qwen3TTSAdapter

    original = Qwen3TTSAdapter.validate
    original_sampling = Qwen3TTSAdapter.apply_sampling_overrides
    if getattr(original, "_furiosa_base_contract", False):
        return

    @wraps(original)
    def validate(adapter: Any, request: Any) -> str | None:
        # This precedes the upstream stored-voice normalization, which can otherwise turn
        # a requested CustomVoice task into Base. Public controls must reach the worker.
        if adapter._get_model_variant() not in (None, "Base"):
            return "Both integrations support only Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        try:
            server = getattr(getattr(adapter, "ctx", None), "server", None)
            allow_streaming = bool(
                getattr(getattr(server, "model_config", None), "async_chunk", False)
            )
            values = normalize(
                request.model_dump(exclude_unset=True),
                adapter.capabilities.supported_languages,
                allow_streaming=allow_streaming,
            )
        except (ValueError, OSError) as error:
            return str(error)
        for name in (
            "input",
            "task_type",
            "ref_audio",
            "ref_text",
            "language",
            "instructions",
            "x_vector_only_mode",
            "non_streaming_mode",
            "response_format",
            "max_new_tokens",
            "seed",
        ):
            setattr(request, name, values[name])
        # Reference audio chooses the Base voice. An OpenAI default voice is an alias, not a
        # CustomVoice speaker selector. Stage sampling controls are carried in extra_params.
        request.voice = None
        request.sample_rate, request.speed = 24000, 1.0
        request.extra_params = {
            name: values[name] for name in ("temperature", "top_k", "top_p", "repetition_penalty")
        }
        return original(adapter, request)

    validate._furiosa_base_contract = True

    @wraps(original_sampling)
    def sampling(adapter: Any, stages: list[Any], request: Any, *args: Any) -> list[Any]:
        stages = original_sampling(adapter, stages, request, *args)
        if stages and request.extra_params:
            for name in ("temperature", "top_k", "top_p", "repetition_penalty"):
                if name in request.extra_params:
                    setattr(stages[0], name, request.extra_params[name])
            # The public orchestrator copies all extra_params into logit-control extras.
            # These four are actual sampler fields, so consume them before native admission.
            if stages[0].extra_args is not None:
                stages[0].extra_args = {
                    name: value
                    for name, value in stages[0].extra_args.items()
                    if name not in {"temperature", "top_k", "top_p", "repetition_penalty"}
                }
        return stages

    Qwen3TTSAdapter.validate = validate
    Qwen3TTSAdapter.apply_sampling_overrides = sampling
