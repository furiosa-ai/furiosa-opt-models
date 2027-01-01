"""What a step of the decoder takes from vLLM: the scheduled requests as the host knows them, and
the token operands and calls the engine runs them in.

- `Step` runs a scheduled step in one engine call, letting the engine partition its launches. A
  step's rows take their tokens from one operand on the device, except that a decoding run's last
  row may take the `Token` an uncollected call selects there.
- `State` holds vLLM's batch, and what each request has generated, drawn and asked to score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, TypeVar, assert_never

import numpy as np
import torch
from vllm.v1.outputs import LogprobsTensors, ModelRunnerOutput
from vllm.v1.sample.sampler import Sampler
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.cache import States

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from vllm.config import VllmConfig
    from vllm.config.model import LogprobsMode
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from furiosa_opt_vllm.decoder.model import Decoder

Key = TypeVar("Key")

# vLLM's draft at a scheduled position it has no draft for, which rejection refuses.
PLACEHOLDER: Final = -1


@dataclass(frozen=True, slots=True)
class Step:
    """The scheduled rows of `scheduler`, run on `decoder` and its `caches`."""

    decoder: Decoder
    caches: Sequence[engine.decoder.Cache]
    # The adapter of each request that names one.
    adapters: Mapping[str, engine.Adapter[engine.device.Dram]]
    state: State
    scheduler: SchedulerOutput

    def run(self, *, every: bool = False) -> tuple[engine.Tensor[engine.device.Dram], list[str]]:
        """Append each request's scheduled tokens to the caches in one engine call, past which its
        computed tokens advance. Returns the output rows that select a token, those past a request's
        known tokens but the last, or `every` row, and the request of each."""
        model, device, requests = self.decoder.active, self.decoder.device, self.state.requests
        if not self.caches:
            raise RuntimeError("initialize_kv_cache must precede paged execution")
        scheduled = self.scheduler.num_scheduled_tokens
        sequences: list[engine.decoder.Sequence] = []
        tokens: list[int | Token] = []
        kept: list[str] = []
        for req_id, count in scheduled.items():
            request = requests[req_id]
            start = request.num_computed_tokens
            first = 0 if every else min(max(request.num_tokens - 1 - start, 0), count)
            sequences.append(
                engine.decoder.Sequence(
                    count,
                    start,
                    self._tables(request),
                    keep=engine.decoder.Keep.Range(first, count),
                    adapter=self.adapters.get(req_id),
                )
            )
            tokens += [self._token(request, start + offset) for offset in range(count)]
            kept += [req_id] * (count - first)
        metadata = model.metadata(sequences, self.caches).to_device(device)
        operand = engine.decoder.Input.ids(self._operand(tokens))
        output = model.forward(device, operand, metadata, self.caches)
        for req_id, count in scheduled.items():
            requests[req_id].num_computed_tokens += count
        return output, kept

    def _tables(self, request: CachedRequestState) -> list[engine.decoder.cache.Table]:
        """The entries `request` holds of each cache: the blocks vLLM's tables list of a paged one,
        and its own of a recurrent one, read once earlier tokens wrote it."""
        blocks = iter(request.block_ids)
        tables: list[engine.decoder.cache.Table] = []
        for spec in self.decoder.model.spec.cache:
            if isinstance(spec, engine.decoder.cache.Spec.Recurrent):
                state = self.state.states.of(request.req_id)
                read = state if request.num_computed_tokens > 0 else None
                tables.append(engine.decoder.cache.Table.Recurrent([state], read=read))
            else:
                tables.append(engine.decoder.cache.Table.Paged(next(blocks)))
        return tables

    def _token(self, request: CachedRequestState, position: int) -> int | Token:
        """The token of `request` at `position`: one the host knows or drafted, else the one an
        uncollected call selects on the device."""
        if position < request.num_tokens:
            return request.get_token_id(position)
        drafts = self.scheduler.scheduled_spec_decode_tokens.get(request.req_id, ())
        offset = position - request.num_tokens
        return drafts[offset] if offset < len(drafts) else self.state.selecting[request.req_id]

    def _operand(self, tokens: Sequence[int | Token]) -> engine.Tensor[engine.device.Dram]:
        """`tokens` on the decoder's device; the host sends nothing when a call selects them all."""
        decoder = self.decoder
        fed = {row: token for row, token in enumerate(tokens) if isinstance(token, Token)}
        if len(fed) == len(tokens):
            return Token.gather(list(fed.values()), decoder.device)
        # No sampled token depends on a fed row's ID or a draft placeholder's, which rejection
        # refuses, so either embeds as token 0.
        ids = [0 if isinstance(token, Token) or token == PLACEHOLDER else token for token in tokens]
        known = Token.upload(ids, decoder.vocabulary, decoder.device)
        if fed:
            _ = decoder.device.copy(
                [(token.operand(), known[row : row + 1]) for row, token in fed.items()]
            )
        return known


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
    # The recurrent entries the running requests hold.
    states: States = field(init=False)

    def __post_init__(self) -> None:
        self.states = States(self.batch.max_num_reqs)

    @classmethod
    def allocate(cls, config: VllmConfig, assigned: KVCacheConfig) -> State:
        """No requests, in a batch sized for `config` over the cache groups vLLM `assigned`."""
        model, scheduler = config.model_config, config.scheduler_config
        blocks = [group.kv_cache_spec.block_size for group in assigned.kv_cache_groups]
        batch = InputBatch(
            max_num_reqs=scheduler.max_num_seqs,
            max_model_len=model.max_model_len,
            max_num_batched_tokens=scheduler.max_num_batched_tokens,
            device=torch.device("cpu"),
            vocab_size=model.get_vocab_size(),
            block_sizes=blocks,
            kernel_block_sizes=blocks,
            max_num_blocks_per_req=[-(-model.max_model_len // block) for block in blocks],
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
        resent = self.resent(scheduler)
        for req_id in scheduler.finished_req_ids:
            for state in (self.draws, self.requests, self.selecting):
                _ = state.pop(req_id, None)
            _ = self.batch.remove_request(req_id)
            self.states.release(req_id)
        # A preempted request computes its tokens again from the first one.
        for req_id in scheduler.preempted_req_ids or ():
            self.states.release(req_id)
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

    @staticmethod
    def resent(scheduler: SchedulerOutput) -> set[str]:
        """The requests a step gives a new history or block table: Model Runner V2's scheduler sends
        a resumed one as new, V1's names it."""
        new = {request.req_id for request in scheduler.scheduled_new_reqs}
        return new | scheduler.scheduled_cached_reqs.resumed_req_ids

    def extend(self, request: CachedRequestState, tokens: Sequence[int]) -> None:
        """Append `tokens` to `request`'s output and to its batch row, if it has one; the batch
        copies earlier tokens when it admits a request."""
        if (index := self.batch.req_id_to_index.get(request.req_id)) is not None:
            start = request.num_tokens
            self.batch.token_ids_cpu[index, start : start + len(tokens)] = tokens
            self.batch.num_tokens_no_spec[index] = start + len(tokens)
        request.output_token_ids.extend(tokens)

    def report(self, sampled: Mapping[str, list[int]]) -> ModelRunnerOutput:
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
            prompt_logprobs_dict=prompt_logprobs,
            prompt_token_id_logprobs_dict=token_scores,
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


@dataclass(frozen=True, slots=True)
class Token:
    """A selected token: row `row` of a call's output on the device."""

    output: engine.Tensor[engine.device.Dram]
    row: int

    def operand(self) -> engine.Tensor[engine.device.Dram]:
        return self.output[self.row : self.row + 1]

    @staticmethod
    def gather(tokens: Sequence[Token], device: engine.Device) -> engine.Tensor[engine.device.Dram]:
        """The selected `tokens` in order as a call's I32 input, without a copy through the host;
        consecutive rows of one output are a view of it."""
        first = tokens[0]
        if all(
            token.output is first.output and token.row == first.row + offset
            for offset, token in enumerate(tokens)
        ):
            return first.output[first.row : first.row + len(tokens)]
        joined = engine.Tensor.empty([len(tokens)], "int32", device=device)
        _ = device.copy(
            [(token.operand(), joined[row : row + 1]) for row, token in enumerate(tokens)]
        )
        return joined

    @staticmethod
    def upload(
        ids: Sequence[int], vocabulary: int, device: engine.Device
    ) -> engine.Tensor[engine.device.Dram]:
        """`ids` on `device` as a call's I32 input; refuses one outside `vocabulary`, since the
        engine embeds an ID unread."""
        if any(not 0 <= token < vocabulary for token in ids):
            raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")
        return engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)

    @staticmethod
    def read(tokens: Mapping[Key, Sequence[Token]], device: engine.Device) -> dict[Key, list[int]]:
        """Each sequence's `tokens` on `device` read to the host, in order; each call output is
        copied once."""
        outputs = {id(token.output): token.output for rows in tokens.values() for token in rows}
        hosts = {key: output.to_host(device).numpy() for key, output in outputs.items()}
        return {
            key: [int(hosts[id(token.output)][token.row]) for token in rows]
            for key, rows in tokens.items()
        }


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
