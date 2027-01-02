"""vLLM's batch of requests as its runner holds one between steps."""

from collections.abc import Mapping, Sequence

import torch
from vllm import SamplingParams
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

from furiosa_opt_vllm.decoder.inputs import State


def admitted(
    req_id: str, prompt: list[int], params: SamplingParams, *, generated: Sequence[int] = ()
) -> CachedRequestState:
    """The runner's state of a request vLLM just scheduled."""
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=params,
        generator=None if params.seed is None else torch.Generator().manual_seed(params.seed),
        block_ids=([0],),
        num_computed_tokens=len(prompt) + len(generated) if generated else 0,
        output_token_ids=list(generated),
    )


def batch(
    requests: Sequence[CachedRequestState],
    drafts: Mapping[str, list[int]] | None = None,
    *,
    vocabulary: int = 8,
) -> InputBatch:
    """vLLM's batch of `requests` in order, each with the `drafts` vLLM schedules for it."""
    batch = InputBatch(
        max_num_reqs=max(len(requests), 2),
        max_model_len=16,
        max_num_batched_tokens=8,
        device=torch.device("cpu"),
        vocab_size=vocabulary,
        block_sizes=[4],
        kernel_block_sizes=[4],
        max_num_blocks_per_req=[4],
        num_spec_tokens=2,
        logitsprocs_need_output_token_ids=True,
    )
    for request in requests:
        _ = batch.add_request(request)
        batch.update_req_spec_token_ids(request, dict(drafts or {}))
    batch.refresh_metadata()
    return batch


def scheduled(
    requests: Sequence[CachedRequestState],
    drafts: Mapping[str, list[int]] | None = None,
    *,
    vocabulary: int = 8,
) -> State:
    """The host state of a step that schedules `requests` in order."""
    live = {request.req_id: request for request in requests}
    return State(batch(requests, drafts, vocabulary=vocabulary), live)
