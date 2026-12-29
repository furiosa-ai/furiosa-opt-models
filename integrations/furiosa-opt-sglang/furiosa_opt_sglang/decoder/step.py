"""One scheduled step on a decoder: the scheduled tokens, and the calls it splits into.

- A call of `engine.CausalLM` returns each kept row's greedy token, one of `engine.Decoder` its
  hidden values and one of `engine.Classifier` its label scores.
- `forward` runs a step's rows and returns once its calls are submitted, without waiting for them. A
  greedy step (`Sampled`) leaves its tokens on the device: the plugin's hook reads them as SGLang
  processes the step, and each request's next decode row takes its token on the device, so the next
  step need not wait for this one.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby, islice
from operator import itemgetter
from typing import TYPE_CHECKING, TypeAlias, TypeVar, final

import numpy as np
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.admit import verify_ids
from furiosa_opt_sglang.decoder.cache import integers
from furiosa_opt_sglang.decoder.model import RELEASED

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    from furiosa_opt_sglang.decoder.runner import Runner

    # One engine call's output rows, with the (request, row) pair each holds.
    Output: TypeAlias = tuple[list[tuple[int, int]], engine.Tensor[engine.device.Dram]]

Identity = TypeVar("Identity")


def upload(
    ids: Sequence[int], vocabulary: int, device: engine.Device
) -> engine.Tensor[engine.device.Dram]:
    """The token operand of a call on `device`, after verifying its IDs."""
    verify_ids(ids, vocabulary)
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


@dataclass(frozen=True, slots=True)
class Inputs:
    """The tokens SGLang schedules, copied out of its mutable batch: each request's appended tokens
    and the positions it already caches."""

    tokens: tuple[tuple[int, ...], ...]
    cached: tuple[int, ...]

    @classmethod
    def parse(cls, tokens: Sequence[int], lengths: Sequence[int], totals: Sequence[int]) -> Inputs:
        """Split the flat `tokens` by each request's `lengths`, whose sequences then hold `totals`
        positions, refusing counts that do not partition them."""
        if (
            sum(lengths) != len(tokens)
            or len(lengths) != len(totals)
            or any(not 0 < length <= total for length, total in zip(lengths, totals, strict=True))
        ):
            raise ValueError(
                f"scheduled input lengths {tuple(lengths)} must be positive, within the sequence "
                f"lengths {tuple(totals)} and partition {len(tokens)} tokens"
            )
        remaining = iter(tokens)
        return cls(
            tuple(tuple(islice(remaining, length)) for length in lengths),
            tuple(total - length for length, total in zip(lengths, totals, strict=True)),
        )


@dataclass(frozen=True, slots=True)
class Schedule:
    """Copy scheduler framing and score selection before device execution."""

    inputs: Inputs
    extend: bool
    logprob: bool
    starts: tuple[int, ...]
    top: tuple[int, ...]
    ids: tuple[tuple[int, ...], ...]
    targets: tuple[tuple[int, ...], ...]

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(len(tokens) for tokens in self.inputs.tokens)

    @classmethod
    def parse(cls, batch: ScheduleBatch) -> Schedule:
        extend = batch.forward_mode.is_extend()
        if not (extend or batch.forward_mode.is_decode()):
            raise ValueError(f"unsupported forward mode {batch.forward_mode}")
        lengths = batch.extend_lens if extend else [1] * len(batch.reqs)
        inputs = Inputs.parse(integers(batch.input_ids), lengths, integers(batch.seq_lens))
        sources = batch.encoder_lens_cpu or [0] * len(lengths)
        return cls(
            inputs,
            extend,
            batch.return_logprob,
            tuple(batch.extend_logprob_start_lens) if extend else (),
            tuple(batch.top_logprobs_nums or [0] * len(lengths)),
            tuple(tuple(ids or ()) for ids in (batch.token_ids_logprobs or [()] * len(lengths))),
            tuple(
                tuple(
                    request.full_untruncated_fill_ids[position]
                    if position < len(request.full_untruncated_fill_ids)
                    else 0
                    for position in range(cached + source + 1, cached + source + length + 1)
                )
                for request, cached, source, length in zip(
                    batch.reqs, inputs.cached, sources, lengths, strict=True
                )
            ),
        )


@final
class Sampled(GenerationBatchResult):
    """A greedy step whose tokens stay on `device` until SGLang processes the step."""

    def __init__(self, calls: tuple[Output, ...], size: int, device: engine.Device) -> None:
        # SGLang copies and relays these zeros before it processes the step; the decode rows that
        # follow take the device's tokens instead.
        super().__init__(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.zeros(size, dtype=torch.int64),
            can_run_cuda_graph=False,
        )
        self.size = size
        self.calls = calls
        self.device = device

    def collect(self) -> None:
        """Replace the step's tokens in the result SGLang is about to process, once."""
        if not self.calls:
            return
        ids = torch.zeros(self.size, dtype=torch.int64)
        for kept, tokens in self.calls:
            rows = torch.tensor([i for i, _ in kept])
            host = tokens.to_host(self.device).numpy()
            ids[rows] = torch.tensor(host[: len(kept)], dtype=torch.int64)
        self.next_token_ids = ids
        self.calls = ()


def forward(
    runner: Runner,
    batch: ScheduleBatch,
    snapshot: Inputs,
    *,
    every: bool,
    feed: Mapping[int, Token],
) -> Iterator[Output]:
    """Each call's kept rows, every one or each request's last, with their request rows: hidden
    values, sequence scores or a causal decoder's greedy token. A request in `feed` takes its one
    row's token on the device."""
    decoder, pool = runner.model.decoder, runner.req_to_token_pool
    if pool is None or runner.model.pool is None:
        raise RuntimeError("cache initialization must precede scheduled generation")
    storage, loaded = runner.model.pool.storage, decoder.loaded
    if storage is None or loaded is None:
        raise RuntimeError(RELEASED)
    inputs, block, device = snapshot.tokens, decoder.cache.block_size, decoder.device
    queries = [(i, offset) for i, tokens in enumerate(inputs) for offset in range(len(tokens))]
    for start in range(0, len(queries), decoder.rows):
        rows = queries[start : start + decoder.rows]
        sequences: list[engine.decoder.Sequence] = []
        kept: list[tuple[int, int]] = []
        for i, run in groupby(rows, key=itemgetter(0)):
            offsets = [offset for _, offset in run]
            past = snapshot.cached[i] + offsets[0]
            end = past + len(offsets)
            blocks = pool.req_to_token[batch.reqs[i].kv.req_pool_idx, :end:block] // block
            if every:
                keep = engine.decoder.Keep.All()
                kept.extend((i, offset) for offset in offsets)
            elif offsets[-1] + 1 == len(inputs[i]):
                keep = engine.decoder.Keep.Last()
                kept.append((i, offsets[-1]))
            else:
                keep = engine.decoder.Keep.Nothing()
            table = engine.decoder.cache.Table.Paged(integers(blocks))
            sequences.append(engine.decoder.Sequence(len(offsets), past, [table], keep=keep))
        fed = [(row, feed[i]) for row, (i, _) in enumerate(rows) if i in feed]
        if len(fed) == len(rows):
            tokens = gather([token for _, token in fed], device)
        else:
            # Rows that take a selected token read none of the uploaded IDs.
            ids = [0 if i in feed else inputs[i][offset] for i, offset in rows]
            tokens = upload(ids, decoder.vocabulary, device)
            if fed:
                _ = device.copy([(token.operand(), tokens[row : row + 1]) for row, token in fed])
        metadata = loaded.metadata(sequences, [storage]).to_device(device)
        yield (
            kept,
            loaded.forward(device, engine.decoder.Input.ids(tokens), metadata, [storage]),
        )
