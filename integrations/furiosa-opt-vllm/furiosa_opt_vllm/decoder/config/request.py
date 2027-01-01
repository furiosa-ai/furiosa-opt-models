"""The requests a decoder serves: token IDs decoded greedily (`greedy`) or drawn on the device
(`drawn`)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused

if TYPE_CHECKING:
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams


def greedy(params: SamplingParams) -> bool:
    """Whether a request takes the unmodified greedy tokens a decoder call returns, whose calls
    return no scores."""
    from vllm.sampling_params import SamplingType

    return (
        params.sampling_type == SamplingType.GREEDY
        and (params.min_tokens == 0 or params.ignore_eos)
        and unmodified(params)
    )


def drawn(params: SamplingParams) -> bool:
    """Whether the device can draw a request's tokens, from unmodified scores by its temperature,
    top k and top p alone."""
    from vllm.sampling_params import SamplingType

    return (
        params.sampling_type in (SamplingType.RANDOM, SamplingType.RANDOM_SEED)
        and math.isfinite(params.temperature)
        and params.min_p == 0
        and unmodified(params)
    )


def unmodified(params: SamplingParams) -> bool:
    """Whether a request changes no score, asks for none and carries no argument but a hand-off's,
    which the KV connector and the scheduler take before sampling."""
    extras = params.extra_args or {}
    return (
        params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.thinking_token_budget is None
        and params.repetition_penalty == 1
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and params.structured_outputs is None
        and params.trace_decode_token_ids is None
        and all(
            name == "kv_transfer_params" and isinstance(value, dict)
            for name, value in extras.items()
        )
    )


def draws(spec: engine.decoder.Spec) -> bool:
    """Whether a decoder of `spec` draws tokens on the device by their sequence's parameters, as
    those of partitioned caches do; the others pick greedily and refuse the parameters."""
    return any(isinstance(cache, engine.decoder.cache.Spec.Partitioned) for cache in spec.cache)


def validate_request(
    inputs: EngineInput, params: SamplingParams | PoolingParams, *, draws: bool
) -> None:
    """Refuse a request before the engine core schedules it when the plugin does not serve it, on a
    decoder that `draws` tokens or only picks them greedily."""
    from vllm.sampling_params import SamplingParams

    if isinstance(params, SamplingParams) and not (greedy(params) or draws and drawn(params)):
        raise Refused(
            "sampling_params",
            "serves only greedy decoding, without logprobs or logit changes"
            if not draws
            else "draws tokens by temperature, top_k, top_p and seed alone, without logprobs or "
            + "logit changes",
        )
    if inputs["type"] == "embeds":
        raise Refused("prompt_embeds", "takes token IDs, not prompt embeddings")
