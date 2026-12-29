"""One scheduled step on a decoder: its token operands on the device, and the calls it splits into.

A call's rows take their tokens from one operand on the device, except that a decoding run's last
row may take the token an uncollected call selects there.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Final, TypeVar

import numpy as np

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.model import RELEASED

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from vllm.v1.core.sched.output import SchedulerOutput

    from furiosa_opt_vllm.decoder.model import Decoder
    from furiosa_opt_vllm.decoder.state import State

Key = TypeVar("Key")

# vLLM's draft at a scheduled position it has no draft for, which rejection refuses.
PLACEHOLDER: Final = -1


@dataclass(frozen=True, slots=True)
class Token:
    """A selected token: row `row` of a call's output on the device."""

    output: engine.Tensor[engine.device.Dram]
    row: int

    def operand(self) -> engine.Tensor[engine.device.Dram]:
        return self.output[self.row : self.row + 1]


def upload(
    ids: Sequence[int], vocabulary: int, device: engine.Device
) -> engine.Tensor[engine.device.Dram]:
    """`ids` on `device` as a call's I32 input; refuses one outside `vocabulary`, since the engine
    embeds an ID unread."""
    if any(not 0 <= token < vocabulary for token in ids):
        raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")
    return engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)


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


def read(tokens: Mapping[Key, Sequence[Token]], device: engine.Device) -> dict[Key, list[int]]:
    """Each sequence's `tokens` on `device` read to the host, in order; each call output is copied
    once."""
    outputs = {id(token.output): token.output for rows in tokens.values() for token in rows}
    hosts = {key: output.to_host(device).numpy() for key, output in outputs.items()}
    return {
        key: [int(hosts[id(token.output)][token.row]) for token in rows]
        for key, rows in tokens.items()
    }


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


@dataclass(frozen=True, slots=True)
class Step:
    """The scheduled rows of `scheduler`, run on `decoder` and its `caches`."""

    decoder: Decoder
    caches: Sequence[engine.decoder.Cache]
    # The adapter of each request that names one.
    adapters: Mapping[str, engine.Adapter[engine.device.Dram]]
    state: State
    scheduler: SchedulerOutput

    def calls(self) -> Iterator[Rows]:
        """The rows of each call in order, within the decoder's rows and prompt slots; the requests'
        computed tokens advance past a call's rows once the next one is asked for."""
        limits, requests = self.decoder.model.spec, self.state.requests
        rows = [
            (req_id, requests[req_id].num_computed_tokens + offset)
            for req_id, count in self.scheduler.num_scheduled_tokens.items()
            for offset in range(count)
        ]
        start = 0
        while start < len(rows):
            ids = [req_id for req_id, _ in rows[start : start + limits.rows]]
            end = start + prompt_prefix(ids, limits.prompt_slots)
            yield Rows(ids[: end - start], [position for _, position in rows[start:end]])
            for req_id, _ in rows[start:end]:
                requests[req_id].num_computed_tokens += 1
            start = end

    def completes(self, rows: Rows) -> list[bool]:
        """Whether each of `rows` is past its request's known tokens but the last, so that it
        selects a token."""
        return [
            position + 1 >= self.state.requests[req_id].num_tokens
            for req_id, position in zip(rows.ids, rows.positions, strict=True)
        ]

    def run(self, rows: Rows, kept: Sequence[bool]) -> engine.Tensor[engine.device.Dram]:
        """The decoder's output of the `kept` ones of `rows`, which end each request's, appended to
        the caches in one engine call."""
        decoder = self.decoder
        if decoder.loaded is None:
            raise RuntimeError(RELEASED)
        if not self.caches:
            raise RuntimeError("initialize_kv_cache must precede paged execution")
        sequences: list[engine.decoder.Sequence] = []
        start = 0
        for req_id, run in groupby(rows.ids):
            count = sum(1 for _ in run)
            keep = engine.decoder.Keep.Range(count - sum(kept[start : start + count]), count)
            tables = map(engine.decoder.cache.Table.Paged, self.state.requests[req_id].block_ids)
            sequences.append(
                engine.decoder.Sequence(
                    count,
                    rows.positions[start],
                    list(tables),
                    keep=keep,
                    adapter=self.adapters.get(req_id),
                )
            )
            start += count
        metadata = decoder.loaded.metadata(sequences, self.caches).to_device(decoder.device)
        tokens = engine.decoder.Input.ids(self.operand(rows))
        return decoder.loaded.forward(decoder.device, tokens, metadata, self.caches)

    def operand(self, rows: Rows) -> engine.Tensor[engine.device.Dram]:
        """The token IDs of `rows` on the decoder's device: those known or drafted, and past them
        the tokens uncollected calls select there. The host sends nothing when every row takes one
        of those."""
        decoder, selecting = self.decoder, self.state.selecting
        held = [self._held(*row) for row in zip(rows.ids, rows.positions, strict=True)]
        fed = {row: selecting[rows.ids[row]] for row, token in enumerate(held) if token is None}
        if len(fed) == len(held):
            return gather(list(fed.values()), decoder.device)
        # No sampled token depends on a fed row's ID or a draft placeholder's, which rejection
        # refuses, so either embeds as token 0.
        ids = [0 if token is None or token == PLACEHOLDER else token for token in held]
        known = upload(ids, decoder.vocabulary, decoder.device)
        if fed:
            _ = decoder.device.copy(
                [(token.operand(), known[row : row + 1]) for row, token in fed.items()]
            )
        return known

    def _held(self, req_id: str, position: int) -> int | None:
        """The token the host holds at `position`: a known one, or a draft past those."""
        request = self.state.requests[req_id]
        if position < request.num_tokens:
            return request.get_token_id(position)
        drafts = self.scheduler.scheduled_spec_decode_tokens.get(req_id, ())
        offset = position - request.num_tokens
        return drafts[offset] if offset < len(drafts) else None
