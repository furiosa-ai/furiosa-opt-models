"""One scheduled step on a decoder: its requests' tokens, and the calls it splits into.

- `update` applies the scheduler's step to the runner's request state and vLLM's batch.
- `Step` splits the scheduled rows into calls. A call's rows take their tokens from one operand on
  the device, except that a decoding run's last row may take the token an uncollected call selects
  there; a request's rows run with the adapter of its slot in the runner's list of adapters.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Final, TypeVar

import numpy as np
import torch
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu_input_batch import CachedRequestState

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.model import RELEASED

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    from furiosa_opt_vllm.decoder.runner import Runner

Identity = TypeVar("Identity")

# vLLM's draft at a scheduled position it has no draft for, which rejection refuses.
PLACEHOLDER: Final = -1


def upload(
    ids: Sequence[int], vocabulary: int, device: engine.Device
) -> engine.Tensor[engine.device.Dram]:
    """`ids` on `device` as a call's I32 input; refuses one outside `vocabulary`, since the engine
    embeds an ID unread."""
    if any(not 0 <= id < vocabulary for id in ids):
        raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")
    return engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)


@dataclass(frozen=True, slots=True)
class Token:
    """A selected token: row `row` of a call's output on the device."""

    output: engine.Tensor[engine.device.Dram]
    row: int

    def operand(self) -> engine.Tensor[engine.device.Dram]:
        return self.output[self.row : self.row + 1]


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
    _ = device.copy([(token.operand(), joined[row : row + 1]) for row, token in enumerate(tokens)])
    return joined


def read(
    tokens: Mapping[Identity, Sequence[Token]], device: engine.Device
) -> dict[Identity, list[int]]:
    """Each sequence's `tokens` on `device` read to the host, in order; each call output is copied
    once."""
    outputs = {id(token.output): token.output for rows in tokens.values() for token in rows}
    hosts = {key: output.to_host(device).numpy() for key, output in outputs.items()}
    return {
        sequence: [int(hosts[id(token.output)][token.row]) for token in rows]
        for sequence, rows in tokens.items()
    }


def update(runner: Runner, scheduler: SchedulerOutput) -> None:
    """Bring the runner's requests and vLLM's batch to the scheduler's step."""
    if scheduler.kv_cache_block_copies:
        raise RuntimeError("startup refuses every configuration that copies cache blocks")
    cached = scheduler.scheduled_cached_reqs
    # Requests vLLM sends in full; Model Runner V2's scheduler sends a resumed one as new.
    resent = {new.req_id for new in scheduler.scheduled_new_reqs} | cached.resumed_req_ids
    # A step in flight for a request vLLM resends carries tokens vLLM drops: read every issued step
    # now, so that they extend the request's earlier state and not the tokens vLLM sends.
    if any(req_id in step.tokens for step in runner.issued for req_id in resent):
        for step in list(runner.issued):
            _ = step.get_output()
    scheduled, batch = scheduler.num_scheduled_tokens, runner.input_batch

    def retire(req_id: str) -> None:
        runner.selection.retire(req_id)
        _ = runner.prompt_scores.pop(req_id, None)

    for req_id in scheduler.finished_req_ids:
        for state in (runner.draws, runner.requests, runner.selecting):
            _ = state.pop(req_id, None)
        _ = batch.remove_request(req_id)
        retire(req_id)
    for req_id in tuple(batch.req_id_to_index):
        if req_id not in scheduled or req_id in resent:
            _ = batch.remove_request(req_id)
    for new in scheduler.scheduled_new_reqs:
        if (earlier := runner.requests.get(new.req_id)) is not None:
            runner.acknowledge(earlier, len(generated(new)))
        retire(new.req_id)
        if new.mm_features:
            raise ValueError("media features require a multimodal model")
        request = admitted(new, runner.vllm_config.model_config, earlier)
        runner.requests[new.req_id] = request
        if (asked := TokenScores.ask(request)) is not None:
            runner.prompt_scores[new.req_id] = asked
    for index, req_id in enumerate(cached.req_ids):
        request = runner.requests[req_id]
        runner.acknowledge(request, cached.num_output_tokens[index])
        request.num_computed_tokens = cached.num_computed_tokens[index]
        del request.output_token_ids[cached.num_output_tokens[index] :]
        if (blocks := cached.new_block_ids[index]) is None:
            continue
        if req_id in cached.resumed_req_ids:
            request.block_ids = tuple(list(group) for group in blocks)
            retire(req_id)
        else:
            for existing, added in zip(request.block_ids, blocks, strict=True):
                existing.extend(added)
    for req_id in scheduled:
        if req_id not in batch.req_id_to_index:
            _ = batch.add_request(runner.requests[req_id])
    # Adding first fills removed indices; condensing an emptied batch keeps stale ones.
    batch.condense()
    # vLLM's batch rows, which the samplers and proposers read, hold the tokens `Runner.extend`
    # writes; a rolled back output only shortens its row, and each step brings its drafts.
    for req_id in scheduled:
        request, index = runner.requests[req_id], batch.req_id_to_index[req_id]
        batch.num_tokens_no_spec[index] = request.num_tokens
        batch.num_computed_tokens_cpu[index] = request.num_computed_tokens
        batch.update_req_spec_token_ids(request, scheduler.scheduled_spec_decode_tokens)
    batch.refresh_metadata()


def generated(new: NewRequestData) -> list[int]:
    """The tokens a resumed request generated, which only Model Runner V2's scheduler sends."""
    return (new.prefill_token_ids or [])[new.prompt_len :]


def admitted(
    new: NewRequestData, config: ModelConfig, earlier: CachedRequestState | None
) -> CachedRequestState:
    """Restore the scheduler's tokens and preserve a resumed request's random stream."""
    if new.prompt_embeds is not None:
        raise ValueError("a decoder requires token IDs, not embedding rows")
    params, outputs = new.sampling_params, generated(new)
    if earlier is not None:
        generator = earlier.generator
    elif params is not None and params.seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(params.seed)
    else:
        generator = None
    request = CachedRequestState(
        req_id=new.req_id,
        prompt_token_ids=(list(new.prompt_token_ids) if new.prompt_token_ids is not None else None),
        mm_features=[],
        sampling_params=params,
        pooling_params=new.pooling_params,
        generator=generator,
        block_ids=tuple(list(group) for group in new.block_ids),
        num_computed_tokens=new.num_computed_tokens,
        output_token_ids=outputs,
        lora_request=new.lora_request,
    )
    prompt = params.prompt_logprobs if params is not None else None
    # A resumed request reported its prompt logprobs with its first token.
    if new.prompt_token_ids is not None and prompt is not None and not outputs:
        count = config.get_vocab_size() if prompt == -1 else prompt
        request.in_progress_prompt_logprobs_cpu = LogprobsTensors.empty_cpu(
            request.num_prompt_tokens - 1, count + 1
        )
    return request


@dataclass(frozen=True, slots=True)
class TokenScores:
    """Requested token scores from prompt row `start` on, reported with the first output token."""

    token_ids: torch.Tensor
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
        ids = torch.tensor(params.prompt_logprob_token_ids, dtype=torch.long)
        rows = max(request.num_prompt_tokens - 1 - start, 0)
        return cls(ids, start, torch.empty((rows, len(ids)), dtype=torch.float32))

    def record(self, position: int, scores: torch.Tensor) -> None:
        if position >= self.start:
            _ = self.values[position - self.start].copy_(scores[self.token_ids])


def prompt_prefix(ids: Sequence[str], slots: int | None) -> int:
    """Length of the prefix whose multi-row runs fit the decoder's prompt slots."""
    if slots is None or len(ids) < 2 * (slots + 1):
        return len(ids)
    start = 0
    for _, run in groupby(ids):
        count = sum(1 for _ in run)
        if count > 1:
            if slots == 0:
                return start
            slots -= 1
        start += count
    return start


@dataclass(frozen=True, slots=True)
class Rows:
    """One call's rows in order: the request ID and the position of each. A request's rows are
    consecutive positions."""

    ids: Sequence[str]
    positions: Sequence[int]


class Step:
    """The scheduled rows of `scheduler`, run on the runner's decoder and caches."""

    def __init__(self, runner: Runner, scheduler: SchedulerOutput) -> None:
        self.runner = runner
        self.requests = {
            req_id: runner.requests[req_id] for req_id in scheduler.num_scheduled_tokens
        }
        self.scheduled = scheduler.num_scheduled_tokens
        adapters = runner.adapters
        self.slots = {} if adapters is None else adapters.activate(self.requests.values())
        # The step's draft tokens by request and position, which follow the request's known tokens.
        self.drafts = {
            (req_id, self.requests[req_id].num_tokens + offset): draft
            for req_id, proposed in scheduler.scheduled_spec_decode_tokens.items()
            for offset, draft in enumerate(proposed)
        }

    def calls(self) -> Iterator[Rows]:
        """The rows of each call in order, within the decoder's rows and prompt slots; the requests'
        computed tokens advance past a call's rows once the next one is asked for."""
        limits = self.runner.decoder.model.spec
        ids = [req_id for req_id, count in self.scheduled.items() for _ in range(count)]
        positions = [
            position
            for req_id, count in self.scheduled.items()
            for start in [self.requests[req_id].num_computed_tokens]
            for position in range(start, start + count)
        ]
        start = 0
        while start < len(ids):
            end = start + prompt_prefix(ids[start : start + limits.rows], limits.prompt_slots)
            yield Rows(ids[start:end], positions[start:end])
            for req_id in ids[start:end]:
                self.requests[req_id].num_computed_tokens += 1
            start = end

    def completes(self, rows: Rows) -> list[bool]:
        """Whether each of `rows` is past its request's known tokens but the last, so that it
        selects a token."""
        return [
            position + 1 >= self.requests[req_id].num_tokens
            for req_id, position in zip(rows.ids, rows.positions, strict=True)
        ]

    def run(self, rows: Rows, kept: Sequence[bool]) -> engine.Tensor[engine.device.Dram]:
        """The decoder's output of the `kept` ones of `rows`, which end each request's, appended to
        the runner's caches in one engine call."""
        runner, decoder = self.runner, self.runner.decoder
        if decoder.loaded is None:
            raise RuntimeError(RELEASED)
        if not runner.caches:
            raise RuntimeError("initialize_kv_cache must precede paged execution")
        adapters = runner.adapters.slots if runner.adapters is not None else ()
        sequences: list[engine.decoder.Sequence] = []
        for req_id, run in groupby(range(len(rows.ids)), key=rows.ids.__getitem__):
            indices = list(run)
            count, slot = len(indices), self.slots.get(req_id)
            blocks = self.requests[req_id].block_ids
            sequences.append(
                engine.decoder.Sequence(
                    count,
                    rows.positions[indices[0]],
                    [engine.decoder.cache.Table.Paged(table) for table in blocks],
                    keep=engine.decoder.Keep.Range(
                        count - sum(kept[index] for index in indices), count
                    ),
                    adapter=adapters[slot] if slot is not None else None,
                )
            )
        metadata = decoder.loaded.metadata(sequences, runner.caches).to_device(decoder.device)
        tokens = engine.decoder.Input.ids(self.operand(rows))
        return decoder.loaded.forward(decoder.device, tokens, metadata, runner.caches)

    def operand(self, rows: Rows) -> engine.Tensor[engine.device.Dram]:
        """The token IDs of `rows` on the decoder's device: those known or drafted, and past them
        the tokens uncollected calls select there. The host sends nothing when every row takes one
        of those."""
        decoder = self.runner.decoder
        held = [
            request.get_token_id(position)
            if position < request.num_tokens
            else self.drafts.get((req_id, position))
            for req_id, position in zip(rows.ids, rows.positions, strict=True)
            for request in [self.requests[req_id]]
        ]
        fed = {
            row: self.runner.selecting[rows.ids[row]] for row, id in enumerate(held) if id is None
        }
        if len(fed) == len(held):
            return gather(list(fed.values()), decoder.device)
        # No sampled token depends on a fed row's ID or a draft placeholder's, which rejection
        # refuses, so either embeds as token 0.
        ids = [0 if id is None or id == PLACEHOLDER else id for id in held]
        known = upload(ids, decoder.vocabulary, decoder.device)
        if fed:
            _ = decoder.device.copy(
                [(token.operand(), known[row : row + 1]) for row, token in fed.items()]
            )
        return known
