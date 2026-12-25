"""Translate framework requests into the checkpoint's input contract."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Final, Literal, assert_never, cast

from jinja2.sandbox import ImmutableSandboxedEnvironment
from pydantic import Field
from sglang.srt.entrypoints.openai.protocol import RerankContent
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.srt.sampling.sampling_params import SamplingParams

from furiosa_opt_engine.batch import admit
from furiosa_opt_sglang.load import is_sequence_classifier
from furiosa_opt_sglang.platform import Served, Unset

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from transformers import PretrainedConfig


# Every generation request reads its tokens from a decoder call, which returns no scores.
GREEDY: Final = "serves only greedy decoding, without logprobs or logit changes"
EMBEDS: Final = "takes token IDs, not input embeddings"
OVERRIDES: Final = "takes token IDs, without embedding overrides"
TTS: Final = "furiosa_tts"


class Generation(Served):
    """The fields of a generation request the plugin serves."""

    sampling_params: dict[str, object] = Field(
        description="requires per-request sampling parameters"
    )
    return_hidden_states: Unset
    session_params: Unset
    # SGLang dispatches on these fields' presence, so even an empty value counts.
    token_indices_to_pool: None
    input_embeds: None = Field(description=EMBEDS)
    positional_embed_overrides: None = Field(description=OVERRIDES)
    image_data: Unset
    video_data: Unset
    return_logprob: Unset = Field(description=GREEDY)
    return_sampling_mask: Unset = Field(description=GREEDY)
    custom_logit_processor: Unset = Field(description=GREEDY)


class Greedy(Served):
    """The sampling parameters the plugin serves: plain greedy decoding, the token a decoder call
    selects on the device."""

    # SGLang turns a zero temperature into top_k 1.
    top_k: Literal[1] = Field(description=f"requires temperature 0 or top_k 1: {GREEDY}")
    repetition_penalty: Literal[1] = Field(description=GREEDY)
    frequency_penalty: Unset = Field(description=GREEDY)
    presence_penalty: Unset = Field(description=GREEDY)
    min_new_tokens: Unset = Field(description=GREEDY)
    # SGLang biases the scores of a request given any logit bias, even an empty one.
    logit_bias: None = Field(description=GREEDY)
    regex: Unset = Field(description=GREEDY)
    json_schema: Unset = Field(description=GREEDY)
    ebnf: Unset = Field(description=GREEDY)
    structural_tag: Unset = Field(description=GREEDY)
    beam_width: Unset = Field(description=GREEDY)
    watermark: Unset = Field(description=GREEDY)


class Embedding(Served):
    """The fields of an embedding request the plugin serves."""

    # SGLang dispatches on these fields' presence, so even an empty value counts.
    token_indices_to_pool: None
    decision_layout: None
    input_embeds: None = Field(description=EMBEDS)
    positional_embed_overrides: None = Field(description=OVERRIDES)
    embed_overrides: None = Field(description=OVERRIDES)
    image_data: Unset
    video_data: Unset
    audio_data: Unset


def validate_request(
    manager: TokenizerManager,
    obj: GenerateReqInput | EmbeddingReqInput,
    input_ids: list[int] | None,
) -> None:
    """Refuse a request before tokenization when it carries inputs the plugin does not serve."""
    match obj:
        case GenerateReqInput(audio_data=audio):
            generation = Generation.parse(obj)
            # SGLang's sampling parameters parse the request's untyped values over the server's
            # preferred ones, which it declares a string and parses from JSON, as tokenization does.
            sampling = cast("Callable[..., SamplingParams]", SamplingParams)
            preferred = cast("dict[str, object] | None", manager.preferred_sampling_params) or {}
            params = sampling(**(preferred | generation.sampling_params))
            custom = cast("dict[str, object] | None", params.custom_params) or {}
            speech = custom.get(TTS)
            architectures = (
                cast("PretrainedConfig", manager.model_config.hf_config).architectures or []
            )
            is_tts = "Qwen3TTSForConditionalGeneration" in architectures
            health = is_tts and is_health_check_generate_req(obj)
            if is_tts and speech is None and not health:
                raise ValueError("Qwen3-TTS requires the /v1/audio/speech request contract")
            if health:
                # Native health probes carry no reference voice. The scheduler responds with
                # its heartbeat signal rather than executing the model's codec-frame path.
                _ = Greedy.parse(sampling(**generation.sampling_params))
            elif speech is None:
                if audio and "Qwen3ASRForConditionalGeneration" in architectures:
                    # SGLang's Qwen3-ASR adapter uses temperature 0.01 by default. The engine
                    # returns device argmax rather than scores, so express that near-greedy
                    # adapter choice as the equivalent top-1 request before SGLang reparses it.
                    chosen = cast("dict[str, object]", obj.sampling_params or {})
                    obj.sampling_params = chosen | {"temperature": 0, "top_k": 1}
                    params = sampling(
                        **(preferred | cast("dict[str, object]", obj.sampling_params))
                    )
                _ = Greedy.parse(params)
            else:
                _validate_tts(manager, params, speech)
        case EmbeddingReqInput():
            audio = None
            _ = Embedding.parse(obj)
            if is_sequence_classifier(
                cast("PretrainedConfig", manager.model_config.hf_config).architectures or []
            ):
                if obj.dimensions is not None:
                    raise ValueError("a score head does not support embedding dimensions")
                if obj.return_pooled_hidden_states:
                    raise ValueError("a score head does not return pooled hidden states")
        case _:
            assert_never(obj)
    # SGLang leaves the checkpoint's Transformers config untyped. This plugin only loads the
    # Qwen3-ASR audio tower; the framework's other audio processors use different encoders.
    architectures = cast("PretrainedConfig", manager.model_config.hf_config).architectures or []
    if audio and "Qwen3ASRForConditionalGeneration" not in architectures:
        raise ValueError("audio inputs require Qwen3ASRForConditionalGeneration")
    if not input_ids and not audio:
        raise ValueError("furiosa-opt-sglang requires token IDs or audio")
    # SGLang admits any token ID, and the engine's own refusal would stop the scheduler while it
    # runs a step; audio requests carry SGLang's placeholder IDs instead.
    if input_ids and not audio:
        admit(input_ids, manager.model_config.vocab_size)


def _validate_tts(manager: TokenizerManager, params: SamplingParams, speech: object) -> None:
    """Admit only this plugin's bounded Base voice-clone request and sampling fields."""
    architectures = cast("PretrainedConfig", manager.model_config.hf_config).architectures or []
    if "Qwen3TTSForConditionalGeneration" not in architectures:
        raise ValueError("furiosa_tts requests require Qwen3TTSForConditionalGeneration")
    if not isinstance(speech, dict):
        raise ValueError("furiosa_tts parameters must be an object")
    if speech.get("task_type", "Base") != "Base" or speech.get("voice", "Base") != "Base":
        raise ValueError(
            "Qwen3-TTS supports only Base; CustomVoice and VoiceDesign are unsupported"
        )
    text = speech.get("text")
    reference = speech.get("ref_audio")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Qwen3-TTS requires nonempty text")
    if not isinstance(reference, str) or not reference:
        raise ValueError("Qwen3-TTS Base requires ref_audio")
    if speech.get("ref_text") is not None and not isinstance(speech.get("ref_text"), str):
        raise ValueError("ref_text must be a string or null")
    language = speech.get("language", "Auto")
    if not isinstance(language, str) or (
        language.lower() != "auto"
        and language.lower() not in manager.model_config.hf_config.talker_config.codec_language_id
    ):
        raise ValueError(f"unsupported language: {language}")
    x_vector = speech.get("x_vector_only_mode")
    if x_vector is not None and not isinstance(x_vector, bool):
        raise ValueError("x_vector_only_mode must be a boolean or null")
    if x_vector is False and (
        not isinstance(speech.get("ref_text"), str) or not speech["ref_text"].strip()
    ):
        raise ValueError("in-context cloning requires nonempty ref_text")
    if params.temperature < 0 or params.temperature > 2 or params.top_p <= 0 or params.top_p > 1:
        raise ValueError("Qwen3-TTS temperature and top_p are outside their supported range")
    if (
        params.top_k < -1
        or params.top_k > 3072
        or params.repetition_penalty <= 0
        or params.repetition_penalty > 2
    ):
        raise ValueError("Qwen3-TTS top_k or repetition_penalty is outside its supported range")
    if params.max_new_tokens is not None and not 3 <= params.max_new_tokens <= 2048:
        raise ValueError("Qwen3-TTS needs a budget of 3 to 2048 tokens including codec EOS")


def render(
    chat_template: str,
    *,
    query: RerankContent,
    document: RerankContent,
    instruct: str | None,
) -> str:
    """Render a rerank query and document through the checkpoint's chat template.

    The checkpoint templates read `query` and `document` roles and an optional system instruction,
    unlike SGLang's generic renderer, so the plugin replaces it."""

    def text(content: RerankContent) -> str:
        match content:
            case str():
                return content
            case list():
                return "".join(part.text for part in content if part.type == "text")
            case _:
                assert_never(content)

    messages = [
        {"role": role, "content": text(content)}
        for role, content in [("query", query), ("document", document)]
    ]
    if instruct:
        messages.insert(0, {"role": "system", "content": instruct})
    return (
        ImmutableSandboxedEnvironment()
        .from_string(chat_template)
        .render(messages=messages, **({"instruct": instruct} if instruct else {}))
    )
