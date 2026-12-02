"""Translate framework requests into the checkpoint's input contract."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Final, Literal, assert_never, cast

from jinja2.sandbox import ImmutableSandboxedEnvironment
from pydantic import Field
from sglang.srt.entrypoints.openai.protocol import RerankContent
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.sampling.sampling_params import SamplingParams

from furiosa_opt_sglang.batch import admit
from furiosa_opt_sglang.platform import Served, Unset

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from transformers import PretrainedConfig


# Beam search needs SGLang's separate beam-row and KV-cache scheduler path.
BEAM_SEARCH: Final = "serves no beam search"
EMBEDS: Final = "takes token IDs, not input embeddings"
OVERRIDES: Final = "takes token IDs, without embedding overrides"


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
    return_logprob: bool | None = None
    return_sampling_mask: bool | list[bool] | None = None
    custom_logit_processor: str | None = None


class Sampling(Served):
    """Sampling parameters the plugin can process from vocabulary logits."""

    repetition_penalty: float
    frequency_penalty: float
    presence_penalty: float
    min_new_tokens: int
    # SGLang accepts an empty map and still follows the native bias path.
    logit_bias: dict[str, float] | None
    regex: str | None = None
    json_schema: str | None = None
    ebnf: str | None = None
    structural_tag: str | None = None
    beam_width: Literal[1] | None = Field(description=BEAM_SEARCH)
    watermark: object | None = None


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
            _ = Sampling.parse(sampling(**(preferred | generation.sampling_params)))
        case EmbeddingReqInput():
            audio = None
            _ = Embedding.parse(obj)
        case _:
            assert_never(obj)
    acoustic = manager.model_config.is_encoder_decoder and hasattr(
        # SGLang leaves the checkpoint's Transformers config untyped.
        cast("PretrainedConfig", manager.model_config.hf_config),
        "num_mel_bins",
    )
    if audio and not acoustic:
        raise ValueError("audio inputs require an acoustic encoder-decoder model")
    if not input_ids and not audio:
        raise ValueError("furiosa-opt-sglang requires token IDs or audio")
    # SGLang admits any token ID, and the engine's own refusal would stop the scheduler while it
    # runs a step; audio requests carry SGLang's placeholder IDs instead.
    if input_ids and not audio:
        admit(input_ids, manager.model_config.vocab_size)


def validate_sampling_mask_batch(_result: object, request: GenerateReqInput) -> None:
    """Check per-request mask flags after native batch normalization and before indexing."""
    masks = request.return_sampling_mask
    if not isinstance(masks, list):
        return
    expected = 1 if request.is_single else request.batch_size * request.parallel_sample_num
    if len(masks) != expected:
        raise ValueError(
            f"return_sampling_mask has {len(masks)} flags for expanded batch size {expected}."
        )
    if request.is_single:
        # Single-request tokenization expects a scalar; SGLang leaves a one-item list unchanged.
        request.return_sampling_mask = masks[0]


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
