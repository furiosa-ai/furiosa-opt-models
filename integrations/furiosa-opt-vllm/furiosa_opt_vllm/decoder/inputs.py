# pyright: reportImportCycles=false
"""What a step of the decoder takes from vLLM: the scheduled requests as the host knows them, and
the token operands and calls the engine runs them in.

- `Step` runs a scheduled step in one engine call, letting the engine partition its launches. A
  step's rows take their tokens from one operand on the device, except that a decoding run's last
  row may take the `Token` an uncollected call selects there.
- `State` holds vLLM's batch, and what each request has generated and asked to score.
- `InputBatch` gives each live request a slot of the state vLLM's CPU sampler reads, and lists the
  slots of those a step schedules.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Final, TypeVar, assert_never, final

import numpy as np
import torch
from typing_extensions import override
from vllm.config import VllmConfig
from vllm.v1.outputs import LogprobsTensors, ModelRunnerOutput
from vllm.v1.pool.metadata import PoolingStates
from vllm.v1.watermarking import create_watermarker
from vllm.v1.worker.cpu.logprob import compute_token_logprobs, compute_topk_scores
from vllm.v1.worker.cpu.sampler import CPUSampler, CPUWatermarkSampler
from vllm.v1.worker.cpu.states import CPURequestState

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.cache import Entries

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray
    from vllm.config.model import LogprobsMode
    from vllm.lora.request import LoRARequest
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    from furiosa_opt_vllm.decoder.cache import Layout
    from furiosa_opt_vllm.decoder.model import Decoder

Key = TypeVar("Key")

# vLLM's draft at a scheduled position it has no draft for, which rejection refuses.
PLACEHOLDER: Final = -1

# The rows a call returns of a sequence that selects one token.
LAST: Final = engine.decoder.Keep.Last()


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
        requests, scheduled = self.state.requests, self.scheduler.num_scheduled_tokens
        sequences: list[engine.decoder.Sequence] = []
        tokens: list[int | Token] = []
        kept: list[str] = []
        for req_id, count in scheduled.items():
            request = requests[req_id]
            start = request.num_computed_tokens
            first = 0 if every else min(max(request.num_tokens - 1 - start, 0), count)
            keep = engine.decoder.Keep.Range(first, count)
            sequences.append(self._sequence(request, count, keep, draws=first < count))
            tokens += [self._token(request, start + offset) for offset in range(count)]
            kept += [req_id] * (count - first)
        output = self._forward(self._operand(tokens), sequences)
        for req_id, count in scheduled.items():
            requests[req_id].num_computed_tokens += count
        return output, kept

    def steady(self) -> Steady | None:
        """What the step shares with the last one when it decodes one row of each request, whose
        output selects its next token; none otherwise."""
        state, scheduled = self.state, self.scheduler.num_scheduled_tokens
        if (
            state.mirrored
            or self.scheduler.scheduled_spec_decode_tokens
            or sum(scheduled.values()) != len(scheduled)
        ):
            return None
        held = state.steady
        if held is not None and held.rows.keys() == scheduled.keys():
            return held
        requests = [state.requests[req_id] for req_id in scheduled]
        if any(request.num_computed_tokens + 1 < request.num_tokens for request in requests):
            return None
        rows = {req_id: row for row, req_id in enumerate(scheduled)}
        prompts = [request.num_prompt_tokens for request in requests]
        state.steady = Steady(rows, requests, prompts)
        return state.steady

    def repeat(self, steady: Steady) -> Single:
        """Run the step's call, each row taking its token from the last one's output where the host
        knows none."""
        state, single = self.state, self.state.single
        known: dict[int, int] = {}
        sequences: list[engine.decoder.Sequence] = []
        for row, (request, prompt) in enumerate(zip(steady.requests, steady.prompts, strict=True)):
            start = request.num_computed_tokens
            if start < prompt + len(request.output_token_ids):
                known[row] = request.get_token_id(start)
            sequences.append(self._sequence(request, 1, LAST, draws=True))
        if single is not None and single.rows is steady.rows and not known:
            # The last call's output holds the rows' tokens in their order.
            tokens = single.output
        else:
            state.materialize()
            tokens = self._operand(
                [
                    known[row] if row in known else state.selecting[req_id]
                    for req_id, row in steady.rows.items()
                ]
            )
        output = self._forward(tokens, sequences)
        for request in steady.requests:
            request.num_computed_tokens += 1
        return Single(output, steady.rows)

    def _sequence(
        self, request: CachedRequestState, count: int, keep: engine.decoder.Keep, *, draws: bool
    ) -> engine.decoder.Sequence:
        """The part of the call that runs the next `count` rows of `request`, one of which `draws`
        its next token."""
        req_id, state, start = request.req_id, self.state, request.num_computed_tokens
        # A draw takes one variate, so a call that selects none leaves the request's stream.
        draw = state.draws.get(req_id) if draws else None
        return engine.decoder.Sequence(
            count,
            start,
            state.entries.named(request, start, start + count),
            keep=keep,
            adapter=self.adapters.get(req_id),
            sampling=None if draw is None else draw.next(),
        )

    def _forward(
        self,
        tokens: engine.Tensor[engine.device.Dram],
        sequences: Sequence[engine.decoder.Sequence],
    ) -> engine.Tensor[engine.device.Dram]:
        """The decoder's output of the kept rows of `sequences`, which take `tokens` in turn."""
        model, device = self.decoder.active, self.decoder.device
        if not self.caches:
            raise RuntimeError("initialize_kv_cache must precede paged execution")
        metadata = model.metadata(sequences, self.caches).to_device(device)
        return model.forward(device, engine.decoder.Input.ids(tokens), metadata, self.caches)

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
                [
                    (token.output[token.row : token.row + length], known[row : row + length])
                    for row, token, length in Token.runs(fed.items())
                ]
            )
        return known


@dataclass(slots=True)
class State:
    """The live requests by ID, beside the `batch` whose rows vLLM's samplers and proposers read."""

    batch: InputBatch
    # Whether anything reads the batch's rows: a causal model whose calls select every token leaves
    # them unread, and so unfilled.
    mirrored: bool = True
    # The cache entries each request holds.
    entries: Entries = field(default_factory=Entries)
    requests: dict[str, CachedRequestState] = field(default_factory=dict)
    # The logprobs of fixed token IDs a request asks for at its prompt rows.
    prompt_scores: dict[str, TokenScores] = field(default_factory=dict)
    # The uncollected call output that selects a request's next token.
    selecting: dict[str, Token] = field(default_factory=dict)
    # The latest step's selection while one call holds it, before `materialize` lists it above.
    single: Single | None = None
    # The last steady step, until a request joins or leaves.
    steady: Steady | None = None
    # How the device draws each request it selects tokens for, or none for one it picks greedily.
    draws: dict[str, Draw | None] = field(default_factory=dict)
    # The stream every request without a seed draws from.
    stream: random.Random = field(default_factory=random.Random)

    @classmethod
    def allocate(cls, config: VllmConfig, layout: Layout, *, mirrored: bool) -> State:
        """No requests, in a batch sized for `config` over caches paged as `layout` says."""
        model, seats = config.model_config, config.scheduler_config.max_num_seqs
        batch = InputBatch(
            max_num_reqs=seats,
            max_model_len=model.max_model_len,
            vocab_size=model.get_vocab_size(),
            vllm_config=config,
            is_pooling_model=model.runner_type == "pooling",
        )
        return cls(batch, mirrored, Entries(layout, seats))

    def update(self, scheduler: SchedulerOutput) -> set[str]:
        """Bring the requests and the batch to the scheduler's step; returns the requests that
        ended or whose tokens or blocks changed owner, which caches keyed by request ID forget."""
        ended = scheduler.finished_req_ids | (scheduler.preempted_req_ids or set())
        for req_id in ended:
            _ = self.requests.pop(req_id, None)
            _ = self.selecting.pop(req_id, None)
        # A set orders strings by a per-process hash, and slots are taken in the order they free.
        retired = ended | self.resent(scheduler)
        if retired:
            self.steady = None
        for req_id in sorted(retired):
            if self.mirrored:
                _ = self.batch.remove_request(req_id)
            self.entries.retire(req_id)
            _ = self.prompt_scores.pop(req_id, None)
            _ = self.draws.pop(req_id, None)
        for new in scheduler.scheduled_new_reqs:
            self._admit(new)
        cached = scheduler.scheduled_cached_reqs
        for req_id, computed, outputs, blocks in zip(
            cached.req_ids,
            cached.num_computed_tokens,
            cached.num_output_tokens,
            cached.new_block_ids,
            strict=True,
        ):
            request = self.requests[req_id]
            request.num_computed_tokens = computed
            if len(request.output_token_ids) > outputs:
                del request.output_token_ids[outputs:]
            if blocks is not None and any(blocks):
                for existing, added in zip(request.block_ids, blocks, strict=True):
                    existing.extend(added)
                self.entries.grow(request, blocks)
        self.batch.set_scheduled(scheduler.num_scheduled_tokens)
        if self.mirrored:
            self._fill(scheduler)
        return retired

    @staticmethod
    def resent(scheduler: SchedulerOutput) -> set[str]:
        """The requests a step gives a new history or block table: vLLM sends a resumed one as
        new."""
        return {request.req_id for request in scheduler.scheduled_new_reqs}

    def extend(self, request: CachedRequestState, tokens: Sequence[int]) -> None:
        """Append `tokens` to `request`'s output and to its batch row, if the batch is `mirrored`;
        the batch copies earlier tokens when it admits a request."""
        if (index := self.batch.req_id_to_index.get(request.req_id)) is not None:
            start = request.num_tokens
            self.batch.token_ids_cpu[index, start : start + len(tokens)] = tokens
            self.batch.num_tokens_no_spec[index] = start + len(tokens)
        request.output_token_ids.extend(tokens)

    def materialize(self) -> None:
        """List the latest step's `single` selection by request in `selecting`."""
        if (single := self.single) is not None:
            self.single = None
            for req_id, row in single.rows.items():
                self.selecting[req_id] = Token(single.output, row)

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
                logits = True
            case "raw_logprobs" | "processed_logprobs":
                logits = False
            case _:
                assert_never(mode)
        if (prompt := request.in_progress_prompt_logprobs_cpu) is not None:
            target = torch.tensor([request.get_token_id(position + 1)], dtype=torch.long)
            count = prompt.logprobs.shape[1] - 1
            part = compute_topk_scores(scores, count, target, logits_mode=logits)
            for kept, row in (
                (prompt.logprob_token_ids, part.logprob_token_ids),
                (prompt.logprobs, part.logprobs),
                (prompt.selected_token_ranks, part.selected_token_ranks),
            ):
                _ = kept[position : position + 1].copy_(row)
        if (asked := self.prompt_scores.get(request.req_id)) is not None:
            asked.record(position, scores, logits=logits)

    def _admit(self, new: NewRequestData) -> None:
        """Take a request vLLM sends in full, a new one or one it resends."""
        if new.mm_features:
            raise ValueError("media features require a multimodal model")
        if new.prompt_embeds is not None:
            raise ValueError("a decoder requires token IDs, not embedding rows")
        # Past the prompt, vLLM sends the tokens a resumed request generated.
        outputs, params = (new.prefill_token_ids or [])[new.prompt_len :], new.sampling_params
        request = CachedRequestState(
            req_id=new.req_id,
            prompt_token_ids=None if new.prompt_token_ids is None else list(new.prompt_token_ids),
            mm_features=[],
            sampling_params=params,
            pooling_params=new.pooling_params,
            block_ids=tuple(map(list, new.block_ids)),
            num_computed_tokens=new.num_computed_tokens,
            output_token_ids=outputs,
            lora_request=new.lora_request,
        )
        asked = None if params is None else params.prompt_logprobs
        # A resumed request reported its prompt logprobs with its first token.
        if new.prompt_token_ids is not None and asked is not None and not outputs:
            count = self.batch.req_states.vocab_size if asked == -1 else asked
            request.in_progress_prompt_logprobs_cpu = LogprobsTensors.empty_cpu(
                request.num_prompt_tokens - 1, count + 1
            )
        self.requests[new.req_id] = request
        if (scores := TokenScores.requested(request)) is not None:
            self.prompt_scores[new.req_id] = scores
        if self.mirrored:
            _ = self.batch.add_request(request)

    def _fill(self, scheduler: SchedulerOutput) -> None:
        """Give each scheduled request's batch row its known tokens and this step's drafts."""
        batch = self.batch
        for req_id in scheduler.num_scheduled_tokens:
            request, index = self.requests[req_id], batch.req_id_to_index[req_id]
            batch.num_tokens_no_spec[index] = request.num_tokens
            batch.num_computed_tokens_cpu[index] = request.num_computed_tokens
            batch.update_req_spec_token_ids(request, scheduler.scheduled_spec_decode_tokens)


@final
class InputBatch:
    """The live requests in persistent slots of the state vLLM's CPU sampler reads, and those a step
    schedules."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        vocab_size: int,
        *,
        vllm_config: VllmConfig | None = None,
        is_pooling_model: bool = False,
        logprobs_mode: LogprobsMode | None = None,
    ) -> None:
        device, config = torch.device("cpu"), vllm_config or VllmConfig()
        rs = self.req_states = CPURequestState(
            max_num_reqs, max_model_len, max_model_len, vocab_size, device
        )
        self.req_id_to_index: dict[str, int] = rs.req_id_to_index
        self.req_ids: list[str] = []
        self.token_ids_cpu: NDArray[np.int32] = rs.all_token_ids.numpy()
        self.num_tokens_no_spec: NDArray[np.int32] = rs.total_len.numpy()
        self.num_prompt_tokens: NDArray[np.int32] = rs.prompt_len_np
        self.num_computed_tokens_cpu: NDArray[np.int32] = rs.num_computed_tokens_np
        self.req_output_token_ids: list[list[int] | None] = [None] * max_num_reqs
        self.spec_token_ids: list[list[int]] = [[] for _ in range(max_num_reqs)]
        self.pooling_params: dict[int, PoolingParams] = {}
        self.pooling_states: dict[int, PoolingStates] = {}

        model = vllm_config.model_config if vllm_config is not None else None
        mode: LogprobsMode = logprobs_mode or (model.logprobs_mode if model else "raw_logprobs")
        wm = vllm_config.watermark_config if vllm_config is not None else None
        make = (
            partial(
                WatermarkSampler,
                create_watermarker(wm),
                deduplicate_contexts=wm.deduplicate_contexts,
                deduplicate_contexts_max_history=wm.deduplicate_contexts_max_history,
            )
            if wm is not None
            else CPUSampler
        )
        self.sampler: CPUSampler = make(
            config,
            max_num_reqs,
            vocab_size,
            device,
            rs,
            logprobs_mode=mode,
            use_fp64_gumbel=model.use_fp64_gumbel if model else False,
            enable_trace_replay=model.enable_trace_replay if model else False,
            return_sampling_mask=model.return_sampling_mask if model else False,
        )

    def add_request(self, request: CachedRequestState) -> int:
        if not self.req_states.free_indices:
            raise RuntimeError(f"batch capacity {self.req_states.max_num_reqs} exceeded")
        n_prompt, params = request.num_prompt_tokens, request.sampling_params
        prompt = request.prompt_token_ids or [0] * n_prompt
        max_tok = (params.max_tokens or 0) if params is not None else 0
        self.req_states.add_request(
            request.req_id,
            n_prompt,
            [*prompt, *request.output_token_ids],
            request.num_computed_tokens,
            max_tok,
        )
        slot = self.req_id_to_index[request.req_id]
        self.req_ids.append(request.req_id)
        self.req_output_token_ids[slot], self.spec_token_ids[slot] = request.output_token_ids, []
        if params is not None:
            self.sampler.add_request(slot, params)
        if request.pooling_params is not None:
            self.pooling_params[slot] = request.pooling_params
            self.pooling_states[slot] = PoolingStates()
        else:
            _ = self.pooling_params.pop(slot, None)
            _ = self.pooling_states.pop(slot, None)
        return slot

    def remove_request(self, req_id: str) -> int | None:
        if (slot := self.req_states.remove_request(req_id)) is None:
            return None
        self.req_ids = [rid for rid in self.req_ids if rid != req_id]
        self.req_output_token_ids[slot], self.spec_token_ids[slot] = None, []
        _ = self.pooling_params.pop(slot, None)
        if (state := self.pooling_states.pop(slot, None)) is not None:
            state.clean()
        return slot

    def set_scheduled(self, req_ids: Iterable[str]) -> None:
        self.req_ids = list(req_ids)

    def update_req_spec_token_ids(
        self, request: CachedRequestState, drafts: Mapping[str, list[int]]
    ) -> None:
        slot = self.req_id_to_index[request.req_id]
        tokens = list(drafts.get(request.req_id, ()))
        self.spec_token_ids[slot], request.prev_num_draft_len = tokens, len(tokens)
        if tokens:
            start = int(self.num_tokens_no_spec[slot])
            self.token_ids_cpu[slot, start : start + len(tokens)] = tokens

    def step_context(self, rows: Sequence[int] | None = None) -> StepContext:
        idx_np = np.fromiter(
            (self.req_id_to_index[r] for r in self.req_ids), np.intp, len(self.req_ids)
        )
        idx = torch.from_numpy(idx_np)
        exp = idx if rows is None else idx.repeat_interleave(torch.tensor(rows, dtype=torch.int64))
        local_pos = (
            torch.zeros(len(idx_np), dtype=torch.int32)
            if rows is None
            else torch.cat([torch.arange(c, dtype=torch.int32) for c in rows])
        )
        rs = self.req_states
        pos = (rs.total_len[exp].to(torch.int64) + local_pos.to(torch.int64) - 1).clamp(min=0)
        input_ids = rs.all_token_ids[exp, pos.clamp(max=rs.max_model_len - 1)]
        return StepContext(
            idx_np, idx, exp, local_pos, pos, input_ids, self.num_tokens_no_spec[idx_np]
        )


@dataclass(slots=True)
class CachedRequestState:
    """Per-request host state kept across steps while the request is live."""

    req_id: str
    prompt_token_ids: list[int] | None
    mm_features: list[MultiModalFeatureSpec]
    sampling_params: SamplingParams | None
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int
    output_token_ids: list[int]
    prompt_embeds: torch.Tensor | None = None
    prompt_is_token_ids: list[bool] | None = None
    pooling_params: PoolingParams | None = None
    lora_request: LoRARequest | None = None
    in_progress_prompt_logprobs_cpu: LogprobsTensors | None = None
    prev_num_draft_len: int = 0

    @property
    def num_prompt_tokens(self) -> int:
        if self.prompt_token_ids is not None:
            return len(self.prompt_token_ids)
        return self.prompt_embeds.shape[0] if self.prompt_embeds is not None else 0

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + len(self.output_token_ids)

    def get_token_id(self, idx: int) -> int:
        if idx < (n_prompt := self.num_prompt_tokens):
            return self.prompt_token_ids[idx] if self.prompt_token_ids is not None else -1
        offset = idx - n_prompt
        return self.output_token_ids[offset] if 0 <= offset < len(self.output_token_ids) else -1


@dataclass(frozen=True, slots=True)
class Token:
    """A selected token: row `row` of a call's output on the device."""

    output: engine.Tensor[engine.device.Dram]
    row: int

    @staticmethod
    def runs(fed: Iterable[tuple[int, Token]]) -> list[tuple[int, Token, int]]:
        """The rows `fed` tokens as `(row, token, length)` runs that each move in one copy: rows of
        a call that step by one with the rows of one output they take."""
        runs: list[tuple[int, Token, int]] = []
        for row, token in fed:
            if runs:
                start, first, length = runs[-1]
                if (
                    token.output is first.output
                    and token.row == first.row + length
                    and row == start + length
                ):
                    runs[-1] = start, first, length + 1
                    continue
            runs.append((row, token, 1))
        return runs

    @staticmethod
    def gather(tokens: Sequence[Token], device: engine.Device) -> engine.Tensor[engine.device.Dram]:
        """The selected `tokens` in order as a call's I32 input, without a copy through the host;
        consecutive rows of one output are a view of it."""
        runs = Token.runs(enumerate(tokens))
        if len(runs) == 1:
            ((_, first, length),) = runs
            return first.output[first.row : first.row + length]
        joined = engine.Tensor.empty([len(tokens)], "int32", device=device)
        _ = device.copy(
            [
                (token.output[token.row : token.row + length], joined[row : row + length])
                for row, token, length in runs
            ]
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
class Single:
    """The one call that selects every token of a step: its `output`, and each request's row
    there."""

    output: engine.Tensor[engine.device.Dram]
    rows: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class Steady:
    """What a step that decodes one row of each request shares with the next while the same requests
    decode: the requests in row order, each one's row, and their prompts' lengths."""

    rows: dict[str, int]
    requests: list[CachedRequestState]
    prompts: list[int]


@dataclass(frozen=True, slots=True)
class Draw:
    """How the device draws a request's tokens: the parameters of each draw, and the `stream` its
    variates come from."""

    temperature: float
    top_k: int
    top_p: float
    stream: random.Random

    @classmethod
    def of(cls, params: SamplingParams, shared: random.Random) -> Draw:
        """The draws `params` ask for, of their seed's own stream or else from the `shared` one."""
        stream = shared if params.seed is None else random.Random(params.seed)
        return cls(params.temperature, max(0, params.top_k), params.top_p, stream)

    def next(self) -> engine.decoder.Sampling:
        """The parameters of the next token's draw."""
        # A variate takes the bits a float32 holds, so none rounds up to 1.
        uniform = self.stream.getrandbits(24) / (1 << 24)
        return engine.decoder.Sampling(self.temperature, self.top_k, self.top_p, uniform)


@dataclass(frozen=True, slots=True)
class TokenScores:
    """Requested token scores from prompt row `start` on, reported with the first output token."""

    # The IDs each row scores, one row a position, and where `pad` fills a shorter one.
    token_ids: torch.Tensor
    pad: torch.Tensor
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
        asked = params.prompt_logprob_token_ids
        # PyTorch warns of memory it could not write.
        ids = torch.tensor(asked if asked.flags.writeable else asked.copy(), dtype=torch.int64)
        if ids.ndim != 2:
            raise ValueError(f"prompt_logprob_token_ids must be 2D, got shape {tuple(ids.shape)}")
        return cls(ids.clamp_min(0), ids < 0, start, torch.empty_like(ids, dtype=torch.float32))

    def record(self, position: int, scores: torch.Tensor, *, logits: bool) -> None:
        """Keep what row `position` asks of its vocabulary `scores`, `[1, vocab]`, as they are for
        `logits` or else as logprobs."""
        row = position - self.start
        if not 0 <= row < len(self.token_ids):
            return
        ids, pad = self.token_ids[row : row + 1], self.pad[row : row + 1]
        values = scores.float().gather(-1, ids) if logits else compute_token_logprobs(scores, ids)
        _ = self.values[row : row + 1].copy_(values.masked_fill(pad, -torch.inf))


@dataclass(frozen=True, slots=True)
class StepContext:
    """Per-step indexing views into `CPURequestState` for sampling and rejection."""

    idx_np: NDArray[np.intp]
    idx: torch.Tensor
    expanded_idx: torch.Tensor
    local_pos: torch.Tensor
    pos: torch.Tensor
    input_ids: torch.Tensor
    seq_lens_ub: NDArray[np.int32]


class WatermarkSampler(CPUWatermarkSampler):
    """`CPUWatermarkSampler` treating unset `watermarking=None` as enabled."""

    @override
    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        super().add_request(req_idx, sampling_params)
        self.watermarking_np[req_idx] = (
            sampling_params.watermarking is not False
            and sampling_params.trace_decode_token_ids is None
        )

    def draw(self, processed: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        return self._sample_random(
            processed, ctx.expanded_idx, ctx.idx_np, ctx.pos, None, None, False, False
        )
