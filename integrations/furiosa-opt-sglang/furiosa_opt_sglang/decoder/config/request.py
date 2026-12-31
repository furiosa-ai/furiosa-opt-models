"""The requests a decoder serves: token IDs or audio, decoded greedily or embedded on the device."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final, assert_never

from furiosa_opt_sglang.config import Contract, refuse

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
    from sglang.srt.managers.tokenizer_manager import TokenizerManager


# Every generation request reads its tokens from a decoder call, which returns no scores.
GREEDY: Final = "serves only greedy decoding, without logprobs or logit changes"
EMBEDS: Final = "takes token IDs, not input embeddings"
OVERRIDES: Final = "takes token IDs, without embedding overrides"

GENERATION: Final = (
    Contract(
        "sampling_params",
        lambda value: isinstance(value, dict),
        "requires per-request sampling parameters",
    ),
    Contract.off("return_hidden_states"),
    Contract.off("session_params"),
    # SGLang dispatches on these fields' presence, so even an empty value counts.
    Contract.absent("token_indices_to_pool"),
    Contract.absent("input_embeds", EMBEDS),
    Contract.absent("positional_embed_overrides", OVERRIDES),
    Contract.off("image_data"),
    Contract.off("video_data"),
    Contract.off("return_logprob", GREEDY),
    Contract.off("return_sampling_mask", GREEDY),
    Contract.off("custom_logit_processor", GREEDY),
)

# Plain greedy decoding, the token a decoder call selects on the device.
SAMPLING: Final = (
    # SGLang turns a zero temperature into top_k 1.
    Contract("top_k", Contract.one_of(1), f"requires temperature 0 or top_k 1: {GREEDY}"),
    Contract("repetition_penalty", Contract.one_of(1), GREEDY),
    Contract.off("frequency_penalty", GREEDY),
    Contract.off("presence_penalty", GREEDY),
    Contract.off("min_new_tokens", GREEDY),
    # SGLang biases the scores of a request given any logit bias, even an empty one.
    Contract.absent("logit_bias", GREEDY),
    Contract.off("regex", GREEDY),
    Contract.off("json_schema", GREEDY),
    Contract.off("ebnf", GREEDY),
    Contract.off("structural_tag", GREEDY),
    Contract.off("beam_width", GREEDY),
    Contract.off("watermark", GREEDY),
)

EMBEDDING: Final = (
    # SGLang dispatches on these fields' presence, so even an empty value counts.
    Contract.absent("token_indices_to_pool"),
    Contract.absent("decision_layout"),
    Contract.absent("input_embeds", EMBEDS),
    Contract.absent("positional_embed_overrides", OVERRIDES),
    Contract.absent("embed_overrides", OVERRIDES),
    Contract.off("image_data"),
    Contract.off("video_data"),
    Contract.off("audio_data"),
)


def sequence_classifier(model_config: ModelConfig) -> bool:
    """Whether the checkpoint declares a sequence-classification architecture."""
    architectures: list[str] = model_config.hf_config.architectures or []
    return any(name.endswith("ForSequenceClassification") for name in architectures)


def verify_ids(ids: Sequence[int], vocabulary: int) -> None:
    """Refuse token IDs outside `vocabulary`: the engine never reads an ID, and one past its table
    reads other device memory."""
    if any(not 0 <= id < vocabulary for id in ids):
        raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")


def validate_request(
    manager: TokenizerManager,
    obj: GenerateReqInput | EmbeddingReqInput,
    input_ids: list[int] | None,
) -> None:
    """Refuse a request before tokenization when it carries inputs the plugin does not serve."""
    from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    config, audio = manager.model_config, None
    match obj:
        case GenerateReqInput():
            audio = obj.audio_data
            refuse(GENERATION, obj)
            # SGLang's sampling parameters parse the request's untyped values over the server's
            # preferred ones, which it declares a string and parses from JSON, as tokenization does.
            preferred: dict[str, Any] = manager.preferred_sampling_params or {}
            refuse(SAMPLING, SamplingParams(**(preferred | obj.sampling_params)))
        case EmbeddingReqInput():
            refuse(EMBEDDING, obj)
            if sequence_classifier(config):
                if obj.dimensions is not None:
                    raise ValueError("a score head does not support embedding dimensions")
                if obj.return_pooled_hidden_states:
                    raise ValueError("a score head does not return pooled hidden states")
        case _:
            assert_never(obj)
    acoustic = config.is_encoder_decoder and hasattr(config.hf_config, "num_mel_bins")
    if audio and not acoustic:
        raise ValueError("audio inputs require an acoustic encoder-decoder model")
    if not input_ids and not audio:
        raise ValueError("furiosa-opt-sglang requires token IDs or audio")
    # SGLang admits any token ID, and the engine's own refusal would stop the scheduler while it
    # runs a step; audio requests carry SGLang's placeholder IDs instead.
    if input_ids and not audio:
        verify_ids(input_ids, config.vocab_size)
