"""The requests a decoder serves: token IDs decoded greedily, which its calls select."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
        and params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.thinking_token_budget is None
        and params.repetition_penalty == 1
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and params.min_tokens == 0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and params.structured_outputs is None
        and params.trace_decode_token_ids is None
        and not params.extra_args
    )


def validate_request(inputs: EngineInput, params: SamplingParams | PoolingParams) -> None:
    """Refuse a request before the engine core schedules it when the plugin does not serve it."""
    from vllm.sampling_params import SamplingParams

    if isinstance(params, SamplingParams) and not greedy(params):
        raise Refused(
            "sampling_params", "serves only greedy decoding, without logprobs or logit changes"
        )
    if inputs["type"] == "embeds":
        raise Refused("prompt_embeds", "takes token IDs, not prompt embeddings")
