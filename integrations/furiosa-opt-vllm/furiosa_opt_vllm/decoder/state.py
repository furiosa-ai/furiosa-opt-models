"""The scheduled requests as the host knows them: vLLM's batch, and what each request has generated,
drawn and asked to score."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never

import torch
from vllm.v1.outputs import LogprobsTensors, ModelRunnerOutput
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.sample.sampler import Sampler
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from vllm.config import VllmConfig
    from vllm.config.model import LogprobsMode
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import LogprobsLists, SamplingMaskLists

    from furiosa_opt_vllm.decoder.tokens import Token


@dataclass(frozen=True, slots=True)
class TokenScores:
    """Requested token scores from prompt row `start` on, reported with the first output token."""

    token_ids: torch.Tensor
    start: int
    values: torch.Tensor

    @classmethod
    def requested(cls, request: CachedRequestState) -> TokenScores | None:
        """Unset scores for what `request` asks, or none if it asks for none or a prefix hit skips
        its first row."""
        params = request.sampling_params
        if params is None or params.prompt_logprob_token_ids is None or request.output_token_ids:
            return None
        start = params.prompt_logprob_start or 0
        if request.num_computed_tokens > start:
            return None
        ids = torch.tensor(params.prompt_logprob_token_ids, dtype=torch.long)
        rows = max(request.num_prompt_tokens - 1 - start, 0)
        return cls(ids, start, torch.empty((rows, len(ids)), dtype=torch.float32))

    def record(self, position: int, scores: torch.Tensor) -> None:
        if position >= self.start:
            _ = self.values[position - self.start].copy_(scores[self.token_ids])


@dataclass(slots=True)
class State:
    """The live requests by ID, beside the `batch` whose rows vLLM's samplers and proposers read."""

    batch: InputBatch
    requests: dict[str, CachedRequestState] = field(default_factory=dict)
    # The logprobs of fixed token IDs a request asks for at its prompt rows.
    prompt_scores: dict[str, TokenScores] = field(default_factory=dict)
    # A seeded request's generator state before the draw at each output position.
    draws: dict[str, dict[int, torch.Tensor]] = field(default_factory=dict)
    # The uncollected call output that selects a request's next token.
    selecting: dict[str, Token] = field(default_factory=dict)

    @classmethod
    def allocate(cls, config: VllmConfig, assigned: KVCacheConfig) -> State:
        """No requests, in a batch sized for `config` over the cache groups vLLM `assigned`."""
        model, scheduler, host = config.model_config, config.scheduler_config, torch.device("cpu")
        blocks = [group.kv_cache_spec.block_size for group in assigned.kv_cache_groups]
        batch = InputBatch(
            max_num_reqs=scheduler.max_num_seqs,
            max_model_len=model.max_model_len,
            max_num_batched_tokens=scheduler.max_num_batched_tokens,
            device=host,
            vocab_size=model.get_vocab_size(),
            block_sizes=blocks,
            kernel_block_sizes=blocks,
            max_num_blocks_per_req=[-(-model.max_model_len // block) for block in blocks],
            logitsprocs=build_logitsprocs(
                config, host, False, False, custom_logitsprocs=model.logits_processors or ()
            ),
            logitsprocs_need_output_token_ids=True,
            is_pooling_model=model.runner_type == "pooling",
            reasoning_config=config.reasoning_config,
            num_spec_tokens=config.num_speculative_tokens,
        )
        return cls(batch)

    def update(self, scheduler: SchedulerOutput) -> set[str]:
        """Bring the requests and the batch to the scheduler's step; returns the requests that
        ended or whose tokens or blocks changed owner, which caches keyed by request ID forget."""
        if scheduler.kv_cache_block_copies:
            raise RuntimeError("startup refuses every configuration that copies cache blocks")
        cached, scheduled = scheduler.scheduled_cached_reqs, scheduler.num_scheduled_tokens
        resent = resends(scheduler)
        for req_id in scheduler.finished_req_ids:
            for state in (self.draws, self.requests, self.selecting):
                _ = state.pop(req_id, None)
            _ = self.batch.remove_request(req_id)
        for req_id in tuple(self.batch.req_id_to_index):
            if req_id not in scheduled or req_id in resent:
                _ = self.batch.remove_request(req_id)
        retired = scheduler.finished_req_ids | resent
        for req_id in retired:
            _ = self.prompt_scores.pop(req_id, None)
        for new in scheduler.scheduled_new_reqs:
            self._admit(new)
        for index, req_id in enumerate(cached.req_ids):
            request, known = self.requests[req_id], cached.num_output_tokens[index]
            self._confirm(request, known)
            request.num_computed_tokens = cached.num_computed_tokens[index]
            del request.output_token_ids[known:]
            if (blocks := cached.new_block_ids[index]) is None:
                continue
            if req_id in cached.resumed_req_ids:
                request.block_ids = tuple(map(list, blocks))
            else:
                for existing, added in zip(request.block_ids, blocks, strict=True):
                    existing.extend(added)
        self._fill(scheduler)
        return retired

    def extend(self, request: CachedRequestState, tokens: Sequence[int]) -> None:
        """Append `tokens` to `request`'s output and to its batch row, if it has one; the batch
        copies earlier tokens when it admits a request."""
        if (index := self.batch.req_id_to_index.get(request.req_id)) is not None:
            start = request.num_tokens
            self.batch.token_ids_cpu[index, start : start + len(tokens)] = tokens
            self.batch.num_tokens_no_spec[index] = start + len(tokens)
        request.output_token_ids.extend(tokens)

    def report(
        self,
        sampled: Mapping[str, list[int]],
        logprobs: LogprobsLists | None = None,
        masks: SamplingMaskLists | None = None,
    ) -> ModelRunnerOutput:
        """Report step output in request order; the first token releases completed prompt scores."""
        prompt_logprobs: dict[str, LogprobsTensors | None] = {}
        token_scores: dict[str, torch.Tensor] = {}
        for req_id, tokens in sampled.items():
            # A finished request's state is gone; a live one's output grows in step order.
            if (request := self.requests.get(req_id)) is None or not tokens:
                continue
            self.extend(request, tokens)
            if request.in_progress_prompt_logprobs_cpu is not None:
                prompt_logprobs[req_id] = request.in_progress_prompt_logprobs_cpu
                request.in_progress_prompt_logprobs_cpu = None
            if (scores := self.prompt_scores.pop(req_id, None)) is not None:
                token_scores[req_id] = scores.values
        return ModelRunnerOutput(
            req_ids=list(sampled),
            req_id_to_index={req_id: index for index, req_id in enumerate(sampled)},
            sampled_token_ids=list(sampled.values()),
            logprobs=logprobs,
            prompt_logprobs_dict=prompt_logprobs,
            prompt_token_id_logprobs_dict=token_scores,
            sampling_masks=masks,
        )

    def scores_prompt(self, request: CachedRequestState) -> bool:
        """Whether `request` asks for prompt logprobs, or those of fixed token IDs."""
        return (
            request.in_progress_prompt_logprobs_cpu is not None
            or request.req_id in self.prompt_scores
        )

    def record(
        self, request: CachedRequestState, position: int, scores: torch.Tensor, mode: LogprobsMode
    ) -> None:
        """Store what `request` asks for of prompt row `position` from that row's vocabulary
        `scores`, `[1, vocab]`, as vLLM's logprobs `mode` reports them."""
        # Prompt rows skip the sampler's processing, so a processed mode reports a raw one's scores.
        match mode:
            case "raw_logits" | "processed_logits":
                values = scores.float()
            case "raw_logprobs" | "processed_logprobs":
                values = Sampler.compute_logprobs(scores)
            case _:
                assert_never(mode)
        if (prompt := request.in_progress_prompt_logprobs_cpu) is not None:
            target = torch.tensor([request.get_token_id(position + 1)], dtype=torch.long)
            part = Sampler.gather_logprobs(values, prompt.logprobs.shape[1] - 1, target)
            for kept, row in (
                (prompt.logprob_token_ids, part.logprob_token_ids),
                (prompt.logprobs, part.logprobs),
                (prompt.selected_token_ranks, part.selected_token_ranks),
            ):
                _ = kept[position : position + 1].copy_(row)
        if (asked := self.prompt_scores.get(request.req_id)) is not None:
            asked.record(position, values[0])

    def _admit(self, new: NewRequestData) -> None:
        """Take a request vLLM sends in full, keeping the random stream of one it resends."""
        if new.mm_features:
            raise ValueError("media features require a multimodal model")
        if new.prompt_embeds is not None:
            raise ValueError("a decoder requires token IDs, not embedding rows")
        # Only Model Runner V2's scheduler sends tokens past the prompt, those of a resumed request.
        outputs, params = (new.prefill_token_ids or [])[new.prompt_len :], new.sampling_params
        generator = None
        if (earlier := self.requests.get(new.req_id)) is not None:
            self._confirm(earlier, len(outputs))
            generator = earlier.generator
        elif params is not None and params.seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(params.seed)
        request = CachedRequestState(
            req_id=new.req_id,
            prompt_token_ids=None if new.prompt_token_ids is None else list(new.prompt_token_ids),
            mm_features=[],
            sampling_params=params,
            pooling_params=new.pooling_params,
            generator=generator,
            block_ids=tuple(map(list, new.block_ids)),
            num_computed_tokens=new.num_computed_tokens,
            output_token_ids=outputs,
            lora_request=new.lora_request,
        )
        asked = None if params is None else params.prompt_logprobs
        # A resumed request reported its prompt logprobs with its first token.
        if new.prompt_token_ids is not None and asked is not None and not outputs:
            count = self.batch.vocab_size if asked == -1 else asked
            request.in_progress_prompt_logprobs_cpu = LogprobsTensors.empty_cpu(
                request.num_prompt_tokens - 1, count + 1
            )
        self.requests[new.req_id] = request
        if (scores := TokenScores.requested(request)) is not None:
            self.prompt_scores[new.req_id] = scores

    def _confirm(self, request: CachedRequestState, count: int) -> None:
        """Rewind `request`'s random stream to its `count` confirmed outputs, and drop the generator
        states before them."""
        states = self.draws.pop(request.req_id, {})
        if count < len(request.output_token_ids) and request.generator is not None:
            if (state := states.get(count)) is not None:
                _ = request.generator.set_state(state)
        if remaining := {at: state for at, state in states.items() if at >= count}:
            self.draws[request.req_id] = remaining

    def _fill(self, scheduler: SchedulerOutput) -> None:
        """Give each scheduled request a batch row with its known tokens and this step's drafts."""
        batch, scheduled = self.batch, scheduler.num_scheduled_tokens
        for req_id in scheduled:
            if req_id not in batch.req_id_to_index:
                _ = batch.add_request(self.requests[req_id])
        # Adding first fills removed indices; condensing an emptied batch keeps stale ones.
        batch.condense()
        for req_id in scheduled:
            request, index = self.requests[req_id], batch.req_id_to_index[req_id]
            batch.num_tokens_no_spec[index] = request.num_tokens
            batch.num_computed_tokens_cpu[index] = request.num_computed_tokens
            batch.update_req_spec_token_ids(request, scheduler.scheduled_spec_decode_tokens)
        batch.refresh_metadata()


def resends(scheduler: SchedulerOutput) -> set[str]:
    """The requests a step gives a new history or block table: Model Runner V2's scheduler sends a
    resumed one as new, V1's names it."""
    new = {request.req_id for request in scheduler.scheduled_new_reqs}
    return new | scheduler.scheduled_cached_reqs.resumed_req_ids
