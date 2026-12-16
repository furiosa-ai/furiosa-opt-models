from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

import torch
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.cpu.logprob import compute_token_logprobs

from furiosa_opt_vllm import generation
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.multimodal import Media
from furiosa_opt_vllm.states import CachedRequestState

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    from furiosa_opt_vllm.runner import Runner


def retire(runner: Runner, req_id: str) -> None:
    runner.selection.retire(req_id)
    _ = runner.prompt_scores.pop(req_id, None)


def update(runner: Runner, scheduler: SchedulerOutput) -> None:
    if scheduler.kv_cache_block_copies:
        raise RuntimeError("startup refuses every configuration that copies cache blocks")
    cached = scheduler.scheduled_cached_reqs
    # Requests vLLM sends in full; Model Runner V2's scheduler sends a resumed one as new.
    resent = {new.req_id for new in scheduler.scheduled_new_reqs}
    # A step in flight for a request vLLM resends carries tokens vLLM drops: read it now, so that
    # they extend the request's earlier state and not the tokens vLLM sends.
    if any(req_id in step.tokens.values for step in runner.issued for req_id in resent):
        generation.flush(runner)
    model = runner.model
    scheduled = scheduler.num_scheduled_tokens
    retired = scheduler.finished_req_ids | (scheduler.preempted_req_ids or set())
    for req_id in sorted(retired):
        _ = runner.requests.pop(req_id, None)
        _ = runner.selecting.pop(req_id, None)
        _ = runner.input_batch.remove_request(req_id)
        retire(runner, req_id)
    for req_id in resent:
        _ = runner.input_batch.remove_request(req_id)
        retire(runner, req_id)
    match model:
        case Media():
            media = True
        case None | Decoder():
            media = False
        case _:
            assert_never(model)
    for new in scheduler.scheduled_new_reqs:
        if new.mm_features and not media:
            raise ValueError("media features require a multimodal model")
        request = runner.requests[new.req_id] = admit(
            new, lambda: runner.vllm_config.model_config.get_vocab_size()
        )
        if (
            runner.pooler is not None
            and request.pooling_params is not None
            and (task := request.pooling_params.task) is not None
        ):
            runner.pooler.get_pooling_updates(task).apply(request.pooling_params)
        if (asked := TokenScores.ask(request)) is not None:
            runner.prompt_scores[new.req_id] = asked
        _ = runner.input_batch.add_request(request)
    for index, req_id in enumerate(cached.req_ids):
        request = runner.requests[req_id]
        request.num_computed_tokens = cached.num_computed_tokens[index]
        del request.output_token_ids[cached.num_output_tokens[index] :]
        if (blocks := cached.new_block_ids[index]) is not None:
            for existing, added in zip(request.block_ids, blocks, strict=True):
                existing.extend(added)
    runner.input_batch.set_scheduled(scheduled)
    # vLLM's batch rows, which the samplers and proposers read, hold the tokens `Runner.extend`
    # writes; a rolled back output only shortens its row, and each step brings its drafts.
    for req_id in scheduled:
        request = runner.requests[req_id]
        index = runner.input_batch.req_id_to_index[req_id]
        runner.input_batch.num_tokens_no_spec[index] = request.num_tokens
        runner.input_batch.num_computed_tokens_cpu[index] = request.num_computed_tokens
        runner.input_batch.update_req_spec_token_ids(
            request, scheduler.scheduled_spec_decode_tokens
        )


def admit(new: NewRequestData, vocabulary: Callable[[], int]) -> CachedRequestState:
    """Build host state for a newly admitted or resumed request from scheduler data."""
    params = new.sampling_params
    # The tokens a resumed request generated, which only Model Runner V2's scheduler sends.
    generated = (new.prefill_token_ids or [])[new.prompt_len :]
    request = CachedRequestState(
        req_id=new.req_id,
        prompt_token_ids=(list(new.prompt_token_ids) if new.prompt_token_ids is not None else None),
        prompt_embeds=new.prompt_embeds,
        prompt_is_token_ids=new.prompt_is_token_ids,
        mm_features=list(new.mm_features),
        sampling_params=params,
        pooling_params=new.pooling_params,
        block_ids=tuple(list(group) for group in new.block_ids),
        num_computed_tokens=new.num_computed_tokens,
        output_token_ids=generated,
        lora_request=new.lora_request,
    )
    prompt = params.prompt_logprobs if params is not None else None
    # A resumed request reported its prompt logprobs with its first token.
    if new.prompt_token_ids is not None and prompt is not None and not generated:
        count = vocabulary() if prompt == -1 else prompt
        request.in_progress_prompt_logprobs_cpu = LogprobsTensors.empty_cpu(
            request.num_prompt_tokens - 1, count + 1
        )
    return request


@dataclass(frozen=True, slots=True)
class TokenScores:
    """Requested 2D token scores from prompt row `start` on, reported with the first output."""

    token_ids: torch.Tensor
    pad: torch.Tensor
    start: int
    values: torch.Tensor

    @classmethod
    def ask(cls, request: CachedRequestState) -> TokenScores | None:
        params = request.sampling_params
        if params is None or params.prompt_logprob_token_ids is None or request.output_token_ids:
            return None
        start = params.prompt_logprob_start or 0
        if request.num_computed_tokens > start:
            return None
        raw = params.prompt_logprob_token_ids
        if not raw.flags.writeable:
            raw = raw.copy()
        ids = torch.as_tensor(raw, dtype=torch.int64)
        if ids.ndim != 2:
            raise ValueError(f"prompt_logprob_token_ids must be 2D, got shape {tuple(ids.shape)}")
        return cls(ids.clamp_min(0), ids < 0, start, torch.empty_like(ids, dtype=torch.float32))

    def record(self, position: int, scores: torch.Tensor, *, logits_mode: bool) -> None:
        row = position - self.start
        if row < 0 or row >= self.token_ids.shape[0]:
            return
        ids = self.token_ids[row : row + 1]
        vals = (
            scores.float().gather(-1, ids) if logits_mode else compute_token_logprobs(scores, ids)
        )
        _ = self.values[row : row + 1].copy_(vals.masked_fill(self.pad[row : row + 1], -torch.inf))
