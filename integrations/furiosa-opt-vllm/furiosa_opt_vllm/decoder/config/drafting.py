"""What a decoder serves of vLLM's speculative options, with a draft model beside it or without."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from furiosa_opt_vllm.bindings import RECURRENT
from furiosa_opt_vllm.config import CACHE_DTYPES, Contract
from furiosa_opt_vllm.decoder.config.online import online_quantization

if TYPE_CHECKING:
    from vllm.config import ModelConfig, SpeculativeConfig


ROLLBACK: Final = (
    "speculative decoding requires an attention-cache rollback path; recurrent-state rollback "
    "is unsupported"
)

SPECULATION: Final[tuple[Contract[SpeculativeConfig], ...]] = (
    Contract(
        "speculative_config.rejection_sample_method",
        lambda s: s.rejection_sample_method == "standard",
        "requires speculative_config.rejection_sample_method=standard",
    ),
    Contract(
        "speculative_config.enable_adaptive_verification",
        lambda s: not s.enable_adaptive_verification,
        "requires speculative_config.enable_adaptive_verification=false",
    ),
    Contract("speculative_config", lambda s: not recurrent(s.target_model_config), ROLLBACK),
    *(
        Contract(
            option,
            lambda s, option=option: not getattr(s.target_model_config, option),
            f"does not support {option} with speculative decoding",
        )
        for option in ("return_sampling_mask", "enable_trace_replay")
    ),
    Contract(
        "speculative_config.suffix_decoding_corpus_tokens",
        lambda s: s.suffix_decoding_corpus_tokens == type(s).suffix_decoding_corpus_tokens,
        "takes no suffix_decoding_corpus_tokens",
    ),
)

# What a draft model beside the target asks past `SPECULATION`; a setting left unset is the
# target's, which `SERVED` admits.
DRAFT_MODEL: Final[tuple[Contract[SpeculativeConfig], ...]] = (
    Contract("speculative_config.model", lambda s: not recurrent(s.draft_model_config), ROLLBACK),
    Contract(
        "speculative_config.draft_sample_method",
        lambda s: s.draft_sample_method == "greedy",
        "speculative_config.draft_sample_method requires greedy drafting",
    ),
    Contract(
        "speculative_config.draft_load_config",
        lambda s: s.draft_load_config is None or s.draft_load_config.load_format == "auto",
        "speculative_config.draft_load_config requires load_format auto",
    ),
    Contract(
        "speculative_config.kv_cache_dtype",
        lambda s: not s.kv_cache_dtype or s.kv_cache_dtype in CACHE_DTYPES,
        "names the engine a draft cache dtype only for auto, bfloat16, fp8 or fp8_e4m3",
    ),
    Contract(
        "speculative_config.quantization",
        lambda s: online_quantization(s.draft_model_config, "speculative_config.") is None,
        "quantizes no draft model at load",
    ),
)


def recurrent(model: ModelConfig) -> bool:
    """Whether `model` keeps recurrent state, which no speculative method can roll back."""
    return model.is_hybrid or model.hf_text_config.model_type in RECURRENT
