"""The host's batch of requests as the runner holds one between steps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from furiosa_opt_vllm.decoder.inputs import CachedRequestState, InputBatch, State

if TYPE_CHECKING:
    from vllm import SamplingParams
    from vllm.config import VllmConfig
    from vllm.config.model import LogprobsMode


def admitted(
    req_id: str, prompt: list[int], params: SamplingParams, *, generated: Sequence[int] = ()
) -> CachedRequestState:
    """The runner's state of a request vLLM just scheduled."""
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=params,
        block_ids=([0],),
        num_computed_tokens=len(prompt) + len(generated) if generated else 0,
        output_token_ids=list(generated),
    )


def batch(
    requests: Sequence[CachedRequestState],
    drafts: Mapping[str, list[int]] | None = None,
    *,
    vocabulary: int = 8,
    config: VllmConfig | None = None,
    logprobs_mode: LogprobsMode | None = None,
) -> InputBatch:
    """The batch of `requests` in order, each with the `drafts` vLLM schedules for it."""
    batch = InputBatch(
        max_num_reqs=max(len(requests), 2),
        max_model_len=16,
        vocab_size=vocabulary,
        vllm_config=config,
        logprobs_mode=logprobs_mode,
    )
    for request in requests:
        _ = batch.add_request(request)
        batch.update_req_spec_token_ids(request, dict(drafts or {}))
    return batch


def scheduled(
    requests: Sequence[CachedRequestState], drafts: Mapping[str, list[int]] | None = None
) -> State:
    """The host state of a step that schedules `requests` in order."""
    return State(
        batch(requests, drafts), requests={request.req_id: request for request in requests}
    )
