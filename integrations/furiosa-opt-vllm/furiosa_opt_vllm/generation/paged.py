"""Submit a planned call to a paged decoder, whose cache vLLM's block tables address.

A call's rows take their tokens from one operand on the device, except that the last row of a
decoding run may take the token an uncollected call selects there, or the host draws, which the
call takes last, just before it launches; a run of that row alone sits the call out while its token
waits for its whole row's draw, if any other row runs. A sequence's rows run with the adapter of
its slot in the runner's list of adapters. A sequence in the feed's `sampling` has its kept row's
token drawn on the device under it, flagged for the host by no word where the feed is `decided`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeAlias, assert_never, final

import furiosa_opt_engine as engine
from furiosa_opt_vllm import paging
from furiosa_opt_vllm.batch import operand
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.generation import Drawing
from furiosa_opt_vllm.mirror import Mirrors

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from furiosa_opt_vllm.batch import Call
    from furiosa_opt_vllm.decoder import Decoder
    from furiosa_opt_vllm.runner import Runner

    # A decoder's call: its hidden rows, or a causal model's greedy tokens with their scores
    # beside for a scored model, each request running with the adapter of its slot in the list.
    # A row's token in an uncollected call's output at its row there, with the scores beside an
    # output the device drew, or of a step's host draw.
    Source: TypeAlias = (
        tuple[engine.HbmTensor, int] | tuple[engine.HbmTensor, int, engine.HbmTensor] | Drawing
    )
    Entry: TypeAlias = Callable[
        [
            engine.decoder.Call,
            engine.decoder.Cache,
            list[engine.decoder.Adapter | None] | None,
        ],
        engine.HbmTensor | tuple[engine.HbmTensor, engine.HbmTensor],
    ]


@dataclass(frozen=True, slots=True)
class Feed:
    """What a call's rows take: the device `operand` of the rows the host knows, and each other
    row's token, from its source; `every` keeps the rows before such a token. A sequence's rows
    run with the adapter of its slot in `slots`, or none, and the device draws the kept row of a
    sequence in `sampling` under its temperature, top-k, top-p, banned tokens and uniform."""

    operand: engine.HbmTensor | list[int] | None
    fed: Mapping[int, Source]
    every: bool
    slots: Mapping[str, int]
    sampling: Mapping[str, tuple[float, int, float, list[int], float]] = field(default_factory=dict)
    decided: bool = False


def prepares(decoder: Decoder) -> bool:
    """Whether the engine can stage this sampled decoder's inputs before resolving tokens."""
    model = decoder.model
    return model is not None and hasattr(model, "forward_sampled") and model.decides


def upload(
    decoder: Decoder, ids: list[int], fed: Mapping[int, Source]
) -> engine.HbmTensor | list[int] | None:
    """A call's token IDs on the decoder's device in one copy, none when every row takes a `fed`
    token instead; on the host for a decoder of vocabulary scores, which vLLM samples from on the
    host, so no row takes a token on the device."""
    if len(fed) >= len(ids):
        return None
    if decoder.model is not None and (
        decoder.model.output == engine.decoder.Output.SCORES or prepares(decoder)
    ):
        return ids
    return engine.HostTensor.from_dlpack(operand(ids, decoder.vocabulary)).to_hbm(decoder.device)


def submit(
    runner: Runner,
    entry: Entry,
    columns: Columns,
    operand_tokens: engine.HbmTensor | list[int] | None,
    drawn: dict[int, tuple[Drawing, str]],
    chunks: list[tuple[str, int]],
) -> engine.HbmTensor | tuple[engine.HbmTensor, engine.HbmTensor]:
    cache = runner.cache
    if cache is None:
        raise RuntimeError("initialize_kv_cache must precede paged execution")
    model = runner.model
    if (runner.mirrors is None or runner.mirrors.cache is not cache) and isinstance(model, Decoder):
        if model.model is None:
            raise RuntimeError("a paged call runs a loaded decoder")
        runner.mirrors = Mirrors.of(cache, model.model, model.device)
    mirrors, col_fed = runner.mirrors, columns.fed

    def resolve() -> list[int]:
        ids = []
        for drawing, sequence in drawn.values():
            ready = drawing.ready()
            [token] = ready[sequence] if sequence in ready else drawing.drawn()[sequence]
            ids.append(token)
        return ids

    tokens = operand_tokens if operand_tokens is not None else [0] * sum(columns.rows)
    adapters = runner.adapters.slots if runner.adapters is not None else None
    if (
        drawn
        and isinstance(model, Decoder)
        and model.model is not None
        and prepares(model)
        and not adapters
    ):
        output = model.model.forward_sampled(columns.call(tokens), cache, list(drawn), resolve)
    else:
        if drawn:
            col_fed.update(zip(drawn, resolve(), strict=True))
        output = entry(columns.call(tokens), cache, adapters)
    if col_fed and runner.issued:
        fed = {id(v[0]): v[0] for v in col_fed.values() if isinstance(v, tuple)}
        if fed:
            for issued in runner.issued:
                matched: set[int] = set()
                for selected in issued.tokens.values.values():
                    key = id(selected[0])
                    if key not in matched and fed.get(key) is selected[0]:
                        issued.tokens.fed.add(key)
                        matched.add(key)
                        if len(matched) == len(fed):
                            break
    if mirrors is not None:
        for sequence, end in chunks:
            mirrors.wrote(sequence, end)
    return output


def forward(
    runner: Runner, entry: Entry, call: Call[str], feed: Feed
) -> engine.HbmTensor | tuple[engine.HbmTensor, engine.HbmTensor]:
    """`entry`'s output of `call`'s rows, appended to the runner's cache as one engine call of
    columns: a request per run of a sequence's rows and one more for a run's device token, each
    naming its sequence's number and the block IDs it took since its last call."""
    cache = runner.cache
    if cache is None:
        raise RuntimeError("initialize_kv_cache must precede paged execution")
    # --8<-- [start:execute]
    kept = set(call.kept)
    model = runner.model
    if (runner.mirrors is None or runner.mirrors.cache is not cache) and isinstance(model, Decoder):
        if model.model is None:
            raise RuntimeError("a paged call runs a loaded decoder")
        runner.mirrors = Mirrors.of(cache, model.model, model.device)
    mirrors = runner.mirrors
    columns = Columns(decided=feed.decided)
    # Each request of a token the host draws, by its place among the call's: the draw and its
    # sequence, drawn last.
    drawn: dict[int, tuple[Drawing, str]] = {}
    # Each sequence whose rows run on every chip and the positions they write there.
    chunks: list[tuple[str, int]] = []
    every, last, none = engine.decoder.Keep.ALL, engine.decoder.Keep.LAST, engine.decoder.Keep.NONE
    # A cache of no state groups saves and restores no state.
    stated = runner.paging.snapshots is not None
    for request in call.requests:
        run = request.rows
        # The last row of a decoding request may take its token from the device.
        tail = feed.fed.get(run[-1])
        if isinstance(tail, Drawing) and len(run) == 1 and request.sequence in tail.postponed:
            continue
        number, blocks, starts = runner.sequences.name(runner, request.sequence)
        slot = feed.slots.get(request.sequence)
        # Kept rows end a run, so a run kept from its first row returns every row.
        keep = every if run[0] in kept else last if request.complete else none
        head = len(run) - 1 if tail is not None else len(run)
        # A request admitted after a cached prefix resumes, restoring its state at its first
        # call, and a run that ends a block of a cached prefix saves its state there.
        resumes = runner.restores.pop(request.sequence, None) == request.cached
        restore = (
            paging.snapshot(runner, request.sequence, request.cached) if stated and resumes else []
        )
        save = (
            paging.snapshot(runner, request.sequence, request.cached + len(run)) if stated else []
        )
        if head:
            # Rows on every chip read and write their history there, beside their owner's in
            # the mirrors the step leases them.
            leased = (
                paging.mirrors(runner, request.sequence)
                if mirrors is not None and head > mirrors.alone
                else []
            )
            if mirrors is not None and leased:
                mirrors.cover(
                    request.sequence, paging.rows(runner, request.sequence), leased, request.cached
                )
                chunks.append((request.sequence, request.cached + head))
            at = columns.add(
                (number, request.cached, head),
                keep if tail is None or feed.every else engine.decoder.Keep.NONE,
                (blocks, starts),
                slot,
                (restore, save if tail is None else []),
                leased,
            )
            if tail is None and request.sequence in feed.sampling:
                columns.sampling[at] = feed.sampling[request.sequence]
            blocks = None
        if tail is not None:
            at = columns.add(
                (number, request.cached + head, 1),
                keep,
                (blocks, starts),
                slot,
                (restore if not head else [], save),
                [],
            )
            if request.sequence in feed.sampling:
                columns.sampling[at] = feed.sampling[request.sequence]
            match tail:
                case Drawing() as drawing:
                    drawn[at] = (drawing, request.sequence)
                case (selector, index):
                    columns.fed[at] = (selector, index)
                case (selector, index, scores):
                    columns.fed[at] = (selector, index, scores)
                case _:
                    assert_never(tail)
    return submit(runner, entry, columns, feed.operand, drawn, chunks)
    # --8<-- [end:execute]


@final
@dataclass(slots=True)
class Columns:
    """The columns of an engine call, a request at a time."""

    sequences: list[int] = field(default_factory=list)
    cached: list[int] = field(default_factory=list)
    rows: list[int] = field(default_factory=list)
    keep: list[engine.decoder.Keep] = field(default_factory=list)
    fed: dict[
        int, tuple[engine.HbmTensor, int] | tuple[engine.HbmTensor, int, engine.HbmTensor] | int
    ] = field(default_factory=dict)
    started: dict[int, list[list[int]]] = field(default_factory=dict)
    appended: dict[int, list[list[int]]] = field(default_factory=dict)
    adapters: dict[int, int] = field(default_factory=dict)
    mirrors: dict[int, list[list[list[int]]]] = field(default_factory=dict)
    restore: dict[int, list[int]] = field(default_factory=dict)
    save: dict[int, list[int]] = field(default_factory=dict)
    sampling: dict[int, tuple[float, int, float, list[int], float]] = field(default_factory=dict)
    # Whether the device decides every row the call draws.
    decided: bool = False

    def add(
        self,
        appending: tuple[int, int, int],
        keep: engine.decoder.Keep,
        named: tuple[list[list[int]] | None, bool],
        slot: int | None,
        snapshots: tuple[list[int], list[int]],
        mirrors: list[list[list[int]]],
    ) -> int:
        """Adds the request appending `rows` rows to sequence `number` after `cached` positions,
        keeping `keep` of them, and naming the block IDs `named` holds, as it starts its sequence
        or continues it; its place among the call's requests."""
        at = len(self.sequences)
        (number, cached, rows), (blocks, starts), (restore, save) = appending, named, snapshots
        self.sequences.append(number)
        self.cached.append(cached)
        self.rows.append(rows)
        self.keep.append(keep)
        if blocks is not None:
            (self.started if starts else self.appended)[at] = blocks
        if slot is not None:
            self.adapters[at] = slot
        if mirrors:
            self.mirrors[at] = mirrors
        if restore:
            self.restore[at] = restore
        if save:
            self.save[at] = save
        return at

    def call(self, tokens: engine.HbmTensor | list[int]) -> engine.decoder.Call:
        """The call of the requests, its rows taking their token IDs from `tokens` in turn."""
        # An engine that draws no row takes no sampling.
        drawn: dict[str, object] = {"sampling": self.sampling} if self.sampling else {}
        if self.sampling and self.decided:
            drawn["decided"] = True
        return engine.decoder.Call(
            self.sequences,
            self.cached,
            self.rows,
            tokens,
            self.keep,
            **drawn,
            fed=self.fed,
            started=self.started,
            appended=self.appended,
            adapters=self.adapters,
            mirrors=self.mirrors,
            restore=self.restore,
            save=self.save,
        )
