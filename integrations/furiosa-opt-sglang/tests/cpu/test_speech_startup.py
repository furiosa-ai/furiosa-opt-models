"""Speech startup dispatches reference audio to the worker and ASR audio to its processor."""

from collections import deque
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.filterwarnings(
        "ignore:Triton is not supported on current platform, roll back to CPU.:UserWarning"
    ),
]


@pytest.mark.parametrize("tts", [True, False], ids=["tts", "asr"])
def test_tokenizer_startup_preserves_speech_dispatch(
    monkeypatch: pytest.MonkeyPatch, tts: bool
) -> None:
    from sglang.srt.managers import tokenizer_manager as module

    from furiosa_opt_sglang.platform import _speech_defaults
    from furiosa_opt_sglang.serving import initialize_speech_tokenizer

    args = SimpleNamespace(language_model_only=False, skip_server_warmup=False)
    if tts:
        _speech_defaults(cast("ServerArgs", args))
    serving = SimpleNamespace(
        skip_tokenizer_init=False,
        tokenizer_path="checkpoint",
        tokenizer_mode="auto",
        revision=None,
        tokenizer_backend="huggingface",
        enable_dynamic_batch_tokenizer=False,
    )
    tokenizer, processor = object(), object()
    calls: list[str] = []

    def tokenize(*args: object, **kwargs: object) -> object:
        calls.append("tokenizer")
        return tokenizer

    def process(*args: object, **kwargs: object) -> object:
        calls.append("processor")
        if tts:
            raise ValueError("No processor registered for Qwen3TTSForConditionalGeneration")
        return processor

    monkeypatch.setattr(module, "get_disagg", lambda: args)
    monkeypatch.setattr(module, "get_serving", lambda: serving)
    monkeypatch.setattr(
        module, "get_model", lambda: SimpleNamespace(trust_remote_code=False, revision=None)
    )
    monkeypatch.setattr(module, "get_tokenizer", tokenize)
    monkeypatch.setattr(module, "import_processors", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "get_processor_wrapper", lambda: object())
    monkeypatch.setattr(module, "determine_tensor_transport_mode", lambda: "inline")
    monkeypatch.setattr(module, "get_mm_processor", process)
    monkeypatch.setattr(module, "get_tokenizer_from_processor", lambda _: tokenizer)
    manager = module.TokenizerManager.__new__(module.TokenizerManager)
    manager.server_args = cast("ServerArgs", args)
    architecture = "Qwen3TTSForConditionalGeneration" if tts else "Qwen3ASRForConditionalGeneration"
    manager.model_config = SimpleNamespace(
        is_multimodal=True, hf_config=SimpleNamespace(architectures=[architecture])
    )
    initialize_speech_tokenizer(module.TokenizerManager.init_tokenizer_and_processor, manager)

    assert manager.tokenizer is tokenizer
    assert manager.mm_processor is (None if tts else processor)
    assert calls == (["tokenizer"] if tts else ["processor"])
    assert manager.model_config.is_multimodal
    assert not args.language_model_only
    assert args.skip_server_warmup is tts


def test_tts_health_checks_reach_the_scheduler_without_a_reference_voice() -> None:
    """Native health probes test scheduler transport; they do not synthesize a codec frame."""
    from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
    from sglang.srt.managers.io_struct import GenerateReqInput, HealthCheckOutput
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    from furiosa_opt_sglang.request import validate_request

    config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Qwen3TTSForConditionalGeneration"]),
        vocab_size=32,
    )
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.model_config = config
    manager.preferred_sampling_params = {"repetition_penalty": 1.05, "temperature": 0.9}
    probe = GenerateReqInput(
        rid=f"{HEALTH_CHECK_RID_PREFIX}_probe",
        input_ids=[0],
        sampling_params={"max_new_tokens": 1, "temperature": 0.0},
        log_metrics=False,
    )
    validate_request(manager, probe, [0])
    from furiosa_opt_sglang.serving import respond_to_speech_health

    # A client generation request still needs the complete Base voice-cloning contract.
    ordinary = GenerateReqInput(input_ids=[0], sampling_params={"temperature": 0})
    with pytest.raises(ValueError, match="requires the /v1/audio/speech request contract"):
        validate_request(manager, ordinary, [0])

    outputs: list[HealthCheckOutput] = []
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.model_config = config
    scheduler.return_health_check_ipcs = deque()
    scheduler.ipc_channels = SimpleNamespace(
        send_to_tokenizer=SimpleNamespace(send_output=outputs.append)
    )
    requests = [probe, ordinary]
    respond_to_speech_health(scheduler, requests)
    assert requests == [ordinary]
    assert len(outputs) == 1 and isinstance(outputs[0], HealthCheckOutput)
    assert not scheduler.return_health_check_ipcs

    # ASR keeps the native inference health check and its multimodal request handling.
    config.hf_config.architectures = ["Qwen3ASRForConditionalGeneration"]
    requests = [probe, ordinary]
    respond_to_speech_health(scheduler, requests)
    assert requests == [probe, ordinary]
    assert len(outputs) == 1
