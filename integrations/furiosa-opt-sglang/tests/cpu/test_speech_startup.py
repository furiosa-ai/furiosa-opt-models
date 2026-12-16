"""Speech startup dispatches reference audio to the worker and ASR audio to its processor."""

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
