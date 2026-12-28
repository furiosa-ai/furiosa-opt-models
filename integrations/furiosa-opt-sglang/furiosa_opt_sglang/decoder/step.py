"""One scheduled step on a decoder: its weights, the scheduled tokens, and the calls it splits into.

- `Decoder` holds an engine root in each memory its weights are in: `host.Storage` always, to reopen
  and to read limits from; `host.Dram` with a backup, from which the weights come back as the server
  loaded them whatever happens to the files; and `device.Dram` until SGLang's memory saver releases
  it. A call of `engine.CausalLM` returns each kept row's greedy token, one of `engine.Decoder` its
  hidden values and one of `engine.Classifier` its label scores.
- A served decoder caches every layer in one paged group of full-history attention, which SGLang's
  token pool pages as one pool.
- `forward` runs a step's rows and returns once its calls are submitted, without waiting for them. A
  greedy step (`Sampled`) leaves its tokens on the device: the plugin's hook reads them as SGLang
  processes the step, and each request's next decode row takes its token on the device, so the next
  step need not wait for this one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby, islice
from operator import itemgetter
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar, cast, final

import numpy as np
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.admit import verify_ids

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    from furiosa_opt_sglang.checkpoint import Location
    from furiosa_opt_sglang.decoder.admit import Options
    from furiosa_opt_sglang.decoder.runner import Runner

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]
    # One engine call's output rows, with the (request, row) pair each holds.
    Output: TypeAlias = tuple[list[tuple[int, int]], engine.Tensor[engine.device.Dram]]

RELEASED: Final = "SGLang's memory saver released the device memory this call reads: resume it"

# PyTorch erases element types from tensor list conversion.
integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


@dataclass(frozen=True, slots=True)
class Decoder:
    """An engine root in each memory that holds its weights, the options and checkpoint it opens
    from, the device it runs on, the vocabulary its token IDs index, and the spec of its one paged
    cache."""

    model: Root[engine.host.Storage]
    # None while SGLang's memory saver released the weights.
    loaded: Root[engine.device.Dram] | None
    # The weights last loaded, with a backup; None without one.
    staged: Root[engine.host.Dram] | None
    options: Options
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    cache: engine.decoder.cache.Spec.Paged

    @classmethod
    def load(
        cls,
        model: Root[engine.host.Storage],
        checkpoint: Location,
        device: engine.Device,
        vocabulary: int,
        *,
        options: Options,
        backup: bool = False,
    ) -> Decoder:
        """`checkpoint` loaded for `model` onto `device`, whose token IDs lie below `vocabulary`;
        with `backup`, by way of host memory that keeps the weights. `options` are those `model` was
        opened with, which a resume and a reload open it again with. Refuses caches other than one
        paged full-history one."""
        match model.spec.cache:
            case [
                engine.decoder.cache.Spec.Paged(window=engine.decoder.cache.Window.Full()) as cache
            ]:
                pass
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention cache")
        released = cls(model, None, None, options, checkpoint, device, vocabulary, cache)
        return released.placed(model, backup=backup)

    def reopened(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.mapped(), **self.options)

    def placed(self, source: Root[engine.host.Storage], *, backup: bool) -> Decoder:
        """This decoder with the weights of `source` on the device, by way of host memory that keeps
        them with `backup`."""
        if not backup:
            return replace(self, loaded=source.to_device(self.device), staged=None)
        staged = source.to_host()
        return replace(self, loaded=staged.to_device(self.device), staged=staged)

    def resumed(self) -> Decoder:
        """This decoder with its staged weights on the device, or its files' when it keeps none."""
        source = self.reopened() if self.staged is None else self.staged
        return replace(self, loaded=source.to_device(self.device))

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.spec.rows

    @property
    def num_labels(self) -> int | None:
        """The labels a sequence classifier scores each kept row on, or None for another root."""
        return self.model.spec.num_labels if isinstance(self.model, engine.Classifier) else None

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        specs = [decoder.cache for decoder in (self, *others)]
        fits = memory // sum(spec.total_entry_bytes for spec in specs)
        return min(fits, *(spec.capacity for spec in specs))


def budget(device: engine.Device, utilization: float) -> int:
    """Bytes a chip of `device` has left for caches while the share of its memory past `utilization`
    stays free."""
    if not 0.0 <= utilization <= 1.0:
        raise ValueError(f"memory utilization must be in 0..1, not {utilization!r}")
    headroom = device.capacity - int(device.capacity * utilization)
    return max(0, device.available - headroom)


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
    """The token operand of a call whose rows are `tokens`, already on `device`; consecutive rows
    of one output are a view of it."""
    first = tokens[0]
    if all(
        token.output is first.output and token.row == first.row + offset
        for offset, token in enumerate(tokens)
    ):
        return first.output[first.row : first.row + len(tokens)]
    joined = engine.Tensor.empty([len(tokens)], "int32", device=device)
    _ = device.copy([(token.operand(), joined[row : row + 1]) for row, token in enumerate(tokens)])
    return joined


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
                keep = engine.decoder.Keep.ALL
                kept.extend((i, offset) for offset in offsets)
            elif offsets[-1] + 1 == len(inputs[i]):
                keep = engine.decoder.Keep.LAST
                kept.append((i, offsets[-1]))
            else:
                keep = engine.decoder.Keep.NONE
            table = engine.decoder.cache.Table.paged(integers(blocks))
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
        call = engine.decoder.Batch(engine.decoder.Input.ids(tokens), sequences)
        yield kept, loaded.forward(device, [storage], call)
