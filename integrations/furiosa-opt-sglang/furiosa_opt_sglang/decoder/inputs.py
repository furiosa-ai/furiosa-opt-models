"""One scheduled step on a decoder, run in one engine call.

- A call of `engine.CausalLM` returns each kept row's greedy token, one of `engine.Decoder` its
  hidden values and one of `engine.Classifier` its label scores.
- `Inputs.forward` runs a step's rows and returns once submitted, without waiting for useful
  outputs. A greedy step (`Sampled`) leaves its tokens on the device: the plugin's hook reads them
  as SGLang processes the step, and each request's next decode row takes its `Token` on the device,
  so the next step need not wait for this one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Self, final

import numpy as np
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.config.request import verify_ids

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    from furiosa_opt_sglang.decoder.runner import Runner


@dataclass(frozen=True, slots=True)
class Inputs:
    """The tokens SGLang schedules, copied out of its mutable batch: each request's appended tokens
    and the positions it already caches."""

    tokens: tuple[tuple[int, ...], ...]
    cached: tuple[int, ...]

    @classmethod
    def scheduled(cls, batch: ScheduleBatch) -> Self:
        """The prompt tokens `batch` appends, or each decoding request's one token."""
        lengths = batch.extend_lens if batch.forward_mode.is_extend() else [1] * len(batch.reqs)
        return cls.parse(batch.input_ids.tolist(), lengths, batch.seq_lens.tolist())

    @classmethod
    def parse(cls, tokens: Sequence[int], lengths: Sequence[int], totals: Sequence[int]) -> Self:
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

    def forward(
        self, runner: Runner, batch: ScheduleBatch, *, every: bool, feed: Mapping[int, Token]
    ) -> engine.Tensor[engine.device.Dram] | None:
        """The output rows of `batch`'s requests in order, every one or each request's last: hidden
        values, sequence scores or a causal decoder's greedy token; none of an empty batch. A
        request in `feed` takes its one row's token on the device."""
        if not self.tokens:
            return None
        decoder, caches = runner.model.decoder, runner.model.pool.held
        loaded, device, block = decoder.active, decoder.device, decoder.cache.block_size
        keep = engine.decoder.Keep.All() if every else engine.decoder.Keep.Last()
        sequences: list[engine.decoder.Sequence] = []
        for request, tokens, past in zip(batch.reqs, self.tokens, self.cached, strict=True):
            # A block's first slot names the block.
            row = request.kv.req_pool_idx
            slots = runner.req_to_token_pool.req_to_token[row, : past + len(tokens) : block]
            # A running request holds its row of the request table alone, which numbers its
            # recurrent entries too; it reads one once earlier tokens wrote it.
            state = int(row)
            read = state if past > 0 else None
            tables = [
                engine.decoder.cache.Table.Paged((slots // block).tolist()),
                *(
                    engine.decoder.cache.Table.Recurrent([state], read=read)
                    for _ in decoder.recurrent
                ),
            ]
            sequences.append(engine.decoder.Sequence(len(tokens), past, tables, keep=keep))
        ids: list[int] = []
        fed: dict[int, Token] = {}
        for i, tokens in enumerate(self.tokens):
            if (token := feed.get(i)) is None:
                ids += tokens
            else:
                # The uploaded ID of a row that takes a selected token is never read.
                fed[len(ids)] = token
                ids.append(0)
        if len(fed) == len(ids):
            operand = Token.gather(list(fed.values()), device)
        else:
            operand = Token.upload(ids, decoder.vocabulary, device)
            if fed:
                _ = device.copy(
                    [(token.operand(), operand[row : row + 1]) for row, token in fed.items()]
                )
        metadata = loaded.metadata(sequences, caches).to_device(device)
        return loaded.forward(device, engine.decoder.Input.ids(operand), metadata, caches)


@final
class Sampled(GenerationBatchResult):
    """A greedy step of `size` requests, whose `output` holds each one's token on `device` until
    SGLang processes the step."""

    next_token_ids: torch.Tensor

    def __init__(
        self, output: engine.Tensor[engine.device.Dram] | None, size: int, device: engine.Device
    ) -> None:
        # SGLang copies and relays these zeros before it processes the step; the decode rows that
        # follow take the device's tokens instead.
        super().__init__(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.zeros(size, dtype=torch.int64),
            can_run_cuda_graph=False,
        )
        self.output = output
        self.device = device

    def collect(self) -> None:
        """Replace the step's tokens in the result SGLang is about to process, once."""
        if self.output is None:
            return
        host = self.output.to_host(self.device).numpy()
        self.next_token_ids = torch.tensor(host, dtype=torch.int64)
        self.output = None


@dataclass(frozen=True, slots=True)
class Token:
    """A selected token: row `row` of a call's output on the device."""

    output: engine.Tensor[engine.device.Dram]
    row: int

    def operand(self) -> engine.Tensor[engine.device.Dram]:
        return self.output[self.row : self.row + 1]

    @staticmethod
    def upload(
        ids: Sequence[int], vocabulary: int, device: engine.Device
    ) -> engine.Tensor[engine.device.Dram]:
        """The token operand of a call on `device`, after verifying its IDs."""
        verify_ids(ids, vocabulary)
        return engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)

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
