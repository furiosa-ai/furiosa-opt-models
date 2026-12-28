"""One scheduled step on a decoder: its weights, its requests' tokens, and the calls it splits into.

- `Decoder` holds an engine root in each memory its weights are in: `host.Storage` always, to reopen
  and to read limits from; `host.Dram` under sleep mode, from which level 1 wakes whatever later
  happens to the files; and `device.Dram` while awake.
- `update` applies the scheduler's step to the runner's request state and vLLM's batch.
- `Step` splits the scheduled rows into calls. A call's rows take their tokens from one operand on
  the device, except that a decoding run's last row may take the token an uncollected call selects
  there; a request's rows run with the adapter of its slot in the runner's list of adapters.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

import numpy as np
import torch
from vllm.platforms import current_platform
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu_input_batch import CachedRequestState

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder import admit

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    from furiosa_opt_vllm.checkpoint import Location
    from furiosa_opt_vllm.decoder.admit import Options, Root
    from furiosa_opt_vllm.decoder.runner import Runner

    # The output of the call that selects a token, and the token's row there.
    Token: TypeAlias = tuple[engine.Tensor[engine.device.Dram], int]

Identity = TypeVar("Identity")

RELEASED: Final = "no weights are on the device: wake them up, or reload them after a failed reload"

# vLLM's draft at a scheduled position it has no draft for, which rejection refuses.
PLACEHOLDER: Final = -1


@dataclass(frozen=True, slots=True)
class Decoder:
    """An engine root in each memory that holds its weights, the options and checkpoint it opens
    from, the device it runs on and the vocabulary its token IDs index."""

    model: Root[engine.host.Storage]
    # None while sleep mode, or a reload that failed, left the weights off the device.
    loaded: Root[engine.device.Dram] | None
    # Under sleep mode, the weights last loaded; None without it, and once level 2 drops them.
    staged: Root[engine.host.Dram] | None
    options: Options
    checkpoint: Location
    device: engine.Device
    vocabulary: int

    @classmethod
    def load(cls, config: VllmConfig) -> Decoder:
        """The checkpoint of `config` on the chips vLLM assigns its local ranks, every PE of each,
        with the options the platform checked at startup. Refuses a resolved `max_model_len` past
        the decoder's window."""
        settings = config.model_config
        options = admit.options(config)
        located = checkpoint.located(settings, config.load_config.download_dir)
        model = admit.root(located.mapped(), options)
        window = model.spec.window
        if settings.max_model_len > window:
            raise Refused("max_model_len", f"requires max_model_len at most {window}")
        ranks = range(config.parallel_config.tensor_parallel_size)
        chips = [current_platform.device_id_to_physical_device_id(rank) for rank in ranks]
        device = engine.Device(engine.Placement(chips, range(engine.Placement.PE_COUNT)))
        released = cls(model, None, None, options, located, device, settings.get_vocab_size())
        return released.placed(model, staged=settings.enable_sleep_mode)

    def reopened(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.mapped(), **self.options)

    def placed(self, source: Root[engine.host.Storage], *, staged: bool) -> Decoder:
        """This decoder awake with the weights of `source`, by way of host memory that keeps them
        if `staged`."""
        if not staged:
            return replace(self, loaded=source.to_device(self.device), staged=None)
        host = source.to_host()
        return replace(self, loaded=host.to_device(self.device), staged=host)

    def released(self, *, keep: bool) -> Decoder:
        """This decoder without weights on the device, and without its staged ones unless `keep`."""
        return replace(self, loaded=None, staged=self.staged if keep else None)

    def woken(self) -> Decoder:
        """This decoder awake with its staged weights, or its files' when it keeps none."""
        if self.staged is None:
            return self.placed(self.reopened(), staged=True)
        return replace(self, loaded=self.staged.to_device(self.device))


def upload(
    ids: Sequence[int], vocabulary: int, device: engine.Device
) -> engine.Tensor[engine.device.Dram]:
    """`ids` on `device` as a call's I32 input; refuses one outside `vocabulary`, since the engine
    embeds an ID unread."""
    if any(not 0 <= id < vocabulary for id in ids):
        raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")
    return engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)


def gather(tokens: Sequence[Token], device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    """The selected `tokens` in order as a call's I32 input, without a copy through the host;
    consecutive rows of one output are a view of it."""
    output, first = tokens[0]
    if all(other is output and row == first + offset for offset, (other, row) in enumerate(tokens)):
        return output[first : first + len(tokens)]
    joined = engine.Tensor.empty([len(tokens)], "int32", device=device)
    _ = device.copy(
        [
            (other[row : row + 1], joined[offset : offset + 1])
            for offset, (other, row) in enumerate(tokens)
        ]
    )
    return joined


def read(
    tokens: Mapping[Identity, Sequence[Token]], device: engine.Device
) -> dict[Identity, list[int]]:
    """Each sequence's `tokens` on `device` read to the host, in order; each call output is copied
    once."""
    outputs = {id(output): output for rows in tokens.values() for output, _ in rows}
    hosts = {key: output.to_host(device).numpy() for key, output in outputs.items()}
    return {
        sequence: [int(hosts[id(output)][row]) for output, row in rows]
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
        the runner's caches in one flat engine batch."""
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
                    [engine.decoder.cache.Table.paged(table) for table in blocks],
                    keep=range(count - sum(kept[index] for index in indices), count),
                    adapter=adapters[slot] if slot is not None else None,
                )
            )
        batch = engine.decoder.Batch(engine.decoder.Input.ids(self.operand(rows)), sequences)
        return decoder.loaded.forward(decoder.device, runner.caches, batch)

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
                [
                    (output[index : index + 1], known[row : row + 1])
                    for row, (output, index) in fed.items()
                ]
            )
        return known
