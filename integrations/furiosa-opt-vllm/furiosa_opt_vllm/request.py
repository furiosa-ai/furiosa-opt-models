from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

import torch
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.cpu.logprob import compute_token_logprobs

import furiosa_opt_engine as engine
from furiosa_opt_vllm import generation, paging, spread
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.multimodal import Media
from furiosa_opt_vllm.states import CachedRequestState

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    from furiosa_opt_vllm.runner import Runner


def groups(runner: Runner) -> list[engine.decoder.Group]:
    """The cache groups of the runner's decoder, none for another model."""
    match runner.model:
        case Decoder(model=engine.Decoder(cache=cache)):
            return cache.groups
        case _:
            return []


def retire(runner: Runner, req_id: str) -> None:
    runner.selection.retire(req_id)
    _ = runner.prompt_scores.pop(req_id, None)


def update(runner: Runner, scheduler: SchedulerOutput) -> None:
    if scheduler.kv_cache_block_copies:
        raise RuntimeError("startup refuses every configuration that copies cache blocks")
    cached = scheduler.scheduled_cached_reqs
    new_reqs = scheduler.scheduled_new_reqs
    # Requests vLLM sends in full; Model Runner V2's scheduler sends a resumed one as new.
    if new_reqs:
        resent = {new.req_id for new in new_reqs}
        # A step in flight for a resent request carries tokens vLLM drops: read it now so they
        # extend the request's earlier state instead of the tokens vLLM sends.
        if runner.issued and any(
            step.tokens.selects(req_id) for step in runner.issued for req_id in resent
        ):
            generation.flush(runner)
    else:
        resent = set()
    model = runner.model
    scheduled = scheduler.num_scheduled_tokens
    finished = scheduler.finished_req_ids
    preempted = scheduler.preempted_req_ids or set()
    ended = finished | preempted
    if ended:
        for req_id in ended:
            _ = runner.slots.pop(req_id, None)
            _ = runner.restores.pop(req_id, None)
        forget(runner, runner.sequences.end(ended))
    runner.leases = scheduler.mirrors if isinstance(scheduler, spread.Mirrored) else {}
    if runner.mirrors is not None and runner.mirrors.covered:
        unleased = {
            req_id
            for req_id in runner.mirrors.covered
            if req_id in scheduled and req_id not in runner.leases
        }
        for req_id in ended | resent | unleased:
            runner.mirrors.forget(req_id)
    batch, requests_map = runner.input_batch, runner.requests
    req_id_to_index = batch.req_id_to_index
    for req_id in sorted(ended):
        _ = runner.draws.pop(req_id, None)
        _ = runner.draw_base.pop(req_id, None)
        _ = requests_map.pop(req_id, None)
        _ = runner.greedy.pop(req_id, None)
        _ = runner.sampling_info.pop(req_id, None)
        _ = runner.selecting.pop(req_id, None)
        runner.prompt_embeds_reqs.discard(req_id)
        runner.prompt_logprobs_reqs.discard(req_id)
        _ = batch.remove_request(req_id)
        retire(runner, req_id)
    for req_id in resent:
        _ = batch.remove_request(req_id)
        retire(runner, req_id)
    if new_reqs:
        match model:
            case Media():
                media = True
            case None | Decoder():
                media = False
            case _:
                assert_never(model)
        for new in new_reqs:
            earlier = requests_map.get(new.req_id)
            if earlier is not None:
                runner.acknowledge(earlier, len((new.prefill_token_ids or [])[new.prompt_len :]))
            if new.mm_features and not media:
                raise ValueError("media features require a multimodal model")
            request = requests_map[new.req_id] = admit(
                new,
                lambda: runner.vllm_config.model_config.get_vocab_size(),
                earlier,
            )
            if (
                runner.pooler is not None
                and request.pooling_params is not None
                and (task := request.pooling_params.task) is not None
            ):
                runner.pooler.get_pooling_updates(task).apply(request.pooling_params)
            if request.prompt_embeds is not None:
                runner.prompt_embeds_reqs.add(new.req_id)
            else:
                runner.prompt_embeds_reqs.discard(new.req_id)
            if request.in_progress_prompt_logprobs_cpu is not None:
                runner.prompt_logprobs_reqs.add(new.req_id)
            else:
                runner.prompt_logprobs_reqs.discard(new.req_id)
            forget(
                runner, [held] if (held := runner.sequences.start(new.req_id)) is not None else []
            )
            if runner.paging.restores and new.num_computed_tokens:
                runner.restores[new.req_id] = new.num_computed_tokens
            if (asked := TokenScores.ask(request)) is not None:
                runner.prompt_scores[new.req_id] = asked
            _ = batch.add_request(request)
    if cached.req_ids:
        has_draws, seq_append = bool(runner.draws), runner.sequences.append
        for req_id, num_comp, num_out, blocks in zip(
            cached.req_ids,
            cached.num_computed_tokens,
            cached.num_output_tokens,
            cached.new_block_ids,
            strict=True,
        ):
            request = requests_map[req_id]
            if has_draws and req_id in runner.draws:
                runner.acknowledge(request, num_out)
            request.num_computed_tokens = num_comp
            if len(request.output_token_ids) > num_out:
                del request.output_token_ids[num_out:]
            if blocks is not None:
                for existing, added in zip(request.block_ids, blocks, strict=True):
                    if added:
                        existing.extend(added)
                seq_append(req_id, blocks)
    all_paged = (
        all(runner.paged) if runner.paged else all(paging.is_paged(g) for g in groups(runner))
    )
    if not all_paged:
        for req_id in scheduled:
            if req_id not in runner.slots:
                held = set(runner.slots.values())
                runner.slots[req_id] = next(
                    slot for slot in range(1, len(held) + 2) if slot not in held
                )
    batch.set_scheduled(scheduled)
    drafts = scheduler.scheduled_spec_decode_tokens
    num_tokens_mv = memoryview(batch.num_tokens_no_spec)
    num_computed_mv = memoryview(batch.num_computed_tokens_cpu)
    for req_id in scheduled:
        request = requests_map[req_id]
        index = req_id_to_index[req_id]
        num_tokens_mv[index] = request.num_tokens
        num_computed_mv[index] = request.num_computed_tokens
        if drafts or request.prev_num_draft_len:
            batch.update_req_spec_token_ids(request, drafts)


def forget(runner: Runner, numbers: list[int]) -> None:
    """The cache forgets the sequences of `numbers`, which ended or start again."""
    if numbers and runner.cache is not None:
        runner.cache.forget(numbers)


def admit(
    new: NewRequestData,
    vocabulary: Callable[[], int],
    earlier: CachedRequestState | None = None,
) -> CachedRequestState:
    """Build host state for a newly admitted or resumed request from scheduler data."""
    params = new.sampling_params
    # The tokens a resumed request generated, which only Model Runner V2's scheduler sends.
    generated = (new.prefill_token_ids or [])[new.prompt_len :]
    if earlier is not None:
        generator = earlier.generator
    elif params is not None and params.seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(params.seed)
    else:
        generator = None
    request = CachedRequestState(
        req_id=new.req_id,
        prompt_token_ids=(list(new.prompt_token_ids) if new.prompt_token_ids is not None else None),
        prompt_embeds=new.prompt_embeds,
        prompt_is_token_ids=new.prompt_is_token_ids,
        mm_features=list(new.mm_features),
        sampling_params=params,
        pooling_params=new.pooling_params,
        generator=generator,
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
