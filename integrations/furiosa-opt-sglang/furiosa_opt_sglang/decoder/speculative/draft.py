"""Draft tokens with a causal language model whose caches the target's block tables address.

- `DraftSession` owns the draft caches, and the leading tokens of each request it holds there.
- Without a mask token the model drafts each position after the first from the draft before it. With
  one it reads the mask there instead, in the call that appends the known tokens, so that one step's
  drafts are the outputs of one forward of the known tokens and the masks.
- `place`, `mask_token` and `refuse_mismatch` refuse a draft model that cannot share the target's
  chips, token IDs or block tables.

Drafting schedules a framework's requests, so the engine does not own it, and the plugins ship as
independent wheels without a third package: each carries this module, which a repository test holds
to one text.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.inputs import Token

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray


@final
class DraftSession:
    """The draft caches, and the known-token prefix each request has written into them.

    A request retires before its tokens or blocks are replaced.
    """

    def __init__(
        self,
        specs: Sequence[engine.decoder.cache.Spec],
        device: engine.Device,
        blocks: int,
        vocabulary: int,
        mask: int | None = None,
    ) -> None:
        """A session of `blocks` blocks of a cache of each of `specs`, for draft models on `device`
        whose token IDs index `vocabulary`."""
        self._sizes = paged_blocks(specs, "draft")
        self._device = device
        self._vocabulary = vocabulary
        self._mask = mask
        self._caches = [engine.decoder.Cache(spec, device, blocks) for spec in specs]
        self._held: dict[str, int] = {}

    def propose(
        self, model: engine.CausalLM[engine.device.Dram], requests: Sequence[DraftRequest]
    ) -> list[list[int]]:
        """Each request's drafts by `model` in input order, bounded by its blocks and the model's
        window. `requests` name each sequence once."""
        counts = [self._count(request, model.spec.window) for request in requests]
        ids: list[int] = []
        sequences: list[engine.decoder.Sequence] = []
        # The request that each row of a call's output drafts for.
        rows: list[int] = []
        for index, (request, count) in enumerate(zip(requests, counts, strict=True)):
            if count == 0:
                continue
            # The last known row always runs again, because rejection may have replaced the draft it
            # held. A failed call may leave partial writes, so a retry rebuilds the prefix.
            start = min(self._held.pop(request.sequence, 0), len(request.tokens) - 1)
            masks = [] if self._mask is None else [self._mask] * (count - 1)
            appended = [*map(int, request.tokens[start:]), *masks]
            ids += appended
            # The last known row selects the first draft, and each mask row one more.
            sequences.append(request.rows(start, len(appended), 1 + len(masks)))
            rows += [index] * (1 + len(masks))
        if not rows:
            return [[] for _ in requests]
        tokens = Token.upload(ids, self._vocabulary, self._device)
        calls = [(rows, self._forward(model, tokens, sequences))]
        # Each further step appends the draft that the one before selected on the device.
        for step in range(1, max(counts) if self._mask is None else 1):
            rows, output = calls[-1]
            fed = {index: row for row, index in enumerate(rows) if counts[index] > step}
            tokens = Token.gather([Token(output, row) for row in fed.values()], self._device)
            sequences = [
                requests[index].rows(len(requests[index].tokens) + step - 1, 1, 1) for index in fed
            ]
            calls.append((list(fed), self._forward(model, tokens, sequences)))
        drafts: list[list[int]] = [[] for _ in requests]
        for rows, output in calls:
            for index, token in zip(rows, output.to_host(self._device).numpy(), strict=True):
                drafts[index].append(int(token))
        # Mask rows fill the drafted positions, so only the known tokens outlive their step.
        self._held |= {
            request.sequence: len(request.tokens) + (count - 1 if self._mask is None else 0)
            for request, count in zip(requests, counts, strict=True)
            if count
        }
        return drafts

    def retire(self, sequence: str) -> None:
        """Forget a prefix before its request ID, tokens or blocks are reused."""
        _ = self._held.pop(sequence, None)

    def reset(self) -> None:
        """Forget every prefix, whose cache contents no longer count."""
        self._held.clear()

    def _count(self, request: DraftRequest, window: int) -> int:
        """The drafts that `request`'s blocks and the model's `window` leave room for."""
        tables = zip(request.blocks, self._sizes, strict=True)
        capacity = min(window, *(len(table) * size for table, size in tables))
        # The last known row yields the first draft without another cache slot.
        return max(0, min(request.drafts, capacity - len(request.tokens) + 1))

    def _forward(
        self,
        model: engine.CausalLM[engine.device.Dram],
        tokens: engine.Tensor[engine.device.Dram],
        sequences: Sequence[engine.decoder.Sequence],
    ) -> engine.Tensor[engine.device.Dram]:
        """Submit one call that appends `tokens`, and return the token each kept row selects."""
        metadata = model.metadata(sequences, self._caches).to_device(self._device)
        return model.forward(self._device, engine.decoder.Input.ids(tokens), metadata, self._caches)


@dataclass(frozen=True, slots=True)
class DraftRequest:
    """A request's known tokens, its block table of each cache, and how many drafts it asks for."""

    sequence: str
    # At least one token: a view of the framework's, which stay as they are during one proposal.
    tokens: Sequence[int] | NDArray[np.int32]
    blocks: tuple[tuple[int, ...], ...]
    drafts: int

    def rows(self, start: int, count: int, kept: int) -> engine.decoder.Sequence:
        """The `count` positions from `start` on, in a call that returns the last `kept` of them."""
        tables = [engine.decoder.cache.Table.Paged(table) for table in self.blocks]
        keep = engine.decoder.Keep.Range(count - kept, count)
        return engine.decoder.Sequence(count, start, tables, keep=keep)


def place(
    target: engine.Placement, requested: engine.Placement | None, parallelism: int
) -> engine.Placement:
    """Where a draft model on `parallelism` chips runs: on the target's chips, by default or for
    its own placement, or on disjoint ones; partial overlap is refused."""
    if requested is None or requested == target:
        return target
    if len(requested.chips) != parallelism:
        raise ValueError(
            f"draft placement must provide {parallelism} chips; got {len(requested.chips)}"
        )
    if set(requested.chips) & set(target.chips):
        raise ValueError(f"draft placement {requested!r} overlaps target placement {target!r}")
    return requested


def refuse_mismatch(target: engine.decoder.Spec, draft: engine.decoder.Spec, context: int) -> None:
    """Refuse a draft model whose caches the target's block tables cannot address, block for block,
    or whose window is shorter than `context` positions."""
    wanted = paged_blocks(target.cache, "target")
    blocks = paged_blocks(draft.cache, "draft")
    if blocks != wanted:
        raise ValueError(
            f"target and draft cache block sizes differ (target {wanted}, draft {blocks})"
        )
    if draft.window < context:
        raise ValueError(
            f"draft context window {draft.window} is shorter than required context {context}"
        )


def mask_token(config: Mapping[str, object], vocabulary: int) -> int | None:
    """The mask token a parallel draft model's config names: `dflash_config.mask_token_id` if
    present, a set `mask_token_id`, else the first present of `dspark_noise_token_id`, `pard_token`
    and `ptd_token_id`; none if that names none, and refused unless in `vocabulary`."""
    dflash = config.get("dflash_config")
    if isinstance(dflash, Mapping) and "mask_token_id" in dflash:
        token = dflash["mask_token_id"]
    elif config.get("mask_token_id") is not None:
        token = config["mask_token_id"]
    else:
        names = ("dspark_noise_token_id", "pard_token", "ptd_token_id")
        token = next((config[name] for name in names if name in config), None)
    # A JSON boolean is an `int` too, and names no token.
    if token is None or (type(token) is int and 0 <= token < vocabulary):
        return token
    raise ValueError(f"mask token ID {token!r} must lie in the vocabulary of {vocabulary} tokens")


def paged_blocks(specs: Sequence[engine.decoder.cache.Spec], role: str) -> list[int]:
    """The block size of each paged cache, refusing any other kind of cache."""
    sizes = [spec.block_size for spec in specs if isinstance(spec, engine.decoder.cache.Spec.Paged)]
    if not sizes or len(sizes) != len(specs):
        raise ValueError(f"{role} decoder requires paged attention caches")
    return sizes
