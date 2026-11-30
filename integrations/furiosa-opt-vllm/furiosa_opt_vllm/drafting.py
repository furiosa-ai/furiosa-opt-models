"""Draft each request's next tokens with a causal language model loaded beside the target.

- `Drafter.load` loads the draft model once the target is loaded, sharing its device for a matching
  placement and opening another for disjoint chips; it refuses partial overlap and a cache that
  cannot follow the target's token IDs, block size or context window.
- `Drafting` is a drafter with its cache, which the target's block tables address, and the
  leading positions of each request that cache holds.
- A draft model drafts each position after the first from the draft before it; under parallel
  drafting it reads its mask token there instead, in the calls that append the known tokens, so
  that one step's drafts are the outputs of one forward of the known tokens and the masks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast, final

import numpy as np
from vllm import envs

import furiosa_opt_engine as engine
from furiosa_opt_engine.placement import draft_device
from furiosa_opt_engine.speculative import (
    DraftRequest,
    DraftSession,
    cache_blocks_for_memory,
    cache_memory_budget,
    draft_blocks_for_shared_budget,
    validate_draft_decoder,
    validate_draft_vocabulary,
)
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.admission import Refused
from furiosa_opt_vllm.decoder import Decoder

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray
    from vllm.config import ModelConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    from furiosa_opt_vllm.admission import Draft


class _VocabularyTokenizer(Protocol):
    """A vLLM tokenizer exposing the mapping used by the engine's integer token IDs."""

    def get_vocab(self) -> Mapping[str, int]: ...


def _tokenizer_vocabulary(config: ModelConfig) -> Mapping[str, int]:
    """The token-to-ID mapping of vLLM's resolved tokenizer settings."""
    from vllm import tokenizers

    factory = cast("Callable[..., _VocabularyTokenizer]", tokenizers.get_tokenizer)
    tokenizer = factory(
        config.tokenizer,
        revision=config.tokenizer_revision,
        tokenizer_mode=config.tokenizer_mode,
        trust_remote_code=config.trust_remote_code,
    )
    return tokenizer.get_vocab()


@dataclass(slots=True)
class Drafter:
    """A draft model and the checkpoint state needed to release and restore its weights."""

    decoder: Decoder
    target_device: engine.Device
    draft: Draft

    @classmethod
    def load(
        cls,
        draft: Draft,
        target: Decoder | None,
        target_config: ModelConfig | None,
    ) -> Drafter:
        """Load `draft` beside token-input `target` after matching tokenizer IDs and cache shape."""
        if target is None or target.model is None:
            raise Refused(
                "speculative_config.model",
                "speculative_config.model requires a target whose attention cache takes token IDs",
            )
        if target_config is None:
            raise Refused("speculative_config.model", "requires the target tokenizer configuration")
        # The vocabulary decides before the draft model loads, so a refusal reads no weight.
        draft_vocabulary = draft.model.get_vocab_size()
        try:
            validate_draft_vocabulary(target.vocabulary, draft_vocabulary)
        except ValueError as error:
            raise Refused("speculative_config.model", str(error)) from None
        if _tokenizer_vocabulary(target_config) != _tokenizer_vocabulary(draft.model):
            raise Refused(
                "speculative_config.model",
                "speculative_config.model requires matching target and draft token-to-ID mappings",
            )
        try:
            device = draft_device(
                target.device,
                None if draft.placement is None else draft.placement.engine(),
                draft.parallel.tensor_parallel_size,
            )
        except ValueError as error:
            raise Refused("additional_config.furiosa.draft_placement", str(error)) from None
        options = engine.LoadOptions().chips(draft.parallel.tensor_parallel_size)
        if draft.cache_dtype is not None:
            options = options.kv_cache(draft.cache_dtype)
        if envs.VLLM_BATCH_INVARIANT:
            options = options.batch_invariant()
        location = checkpoint.located(draft.model, draft.download_dir)
        mapped = location.mapped()
        copy = mapped.read() if target_config.enable_sleep_mode else None
        released = Decoder(None, copy, location, options, device, draft_vocabulary)
        drafter = cls(released, target.device, draft)
        drafter.loaded(target, mapped if copy is None else copy)
        return drafter

    def loaded(self, target: Decoder, source: engine.Checkpoint) -> None:
        """Load the draft weights from `source` beside the awake `target`, refusing a draft model
        whose cache cannot follow the target's."""
        if target.model is None:
            raise RuntimeError("target weights must be awake before draft weights")
        try:
            decoder = self.decoder.loaded(source)
            assert decoder.model is not None
            validate_draft_decoder(target.model, decoder.model, self.draft.max_model_len)
        except (NotImplementedError, ValueError) as error:
            raise Refused("speculative_config.model", str(error)) from None
        self.decoder = decoder

    def capacity(self, blocks: int, target_bytes_per_block: int) -> int:
        """Target blocks that fit beside draft KV under each placement's cache budget.

        `blocks` is target capacity at `target_bytes_per_block`. Colocation splits that resolved
        budget; disjoint placement applies the framework's utilization headroom to the draft cache.
        """
        model = self.decoder.model
        if model is None:
            raise RuntimeError("draft weights must be awake before cache sizing")
        cache = model.cache
        device = self.decoder.device
        if device.placement == self.target_device.placement:
            return draft_blocks_for_shared_budget(blocks, target_bytes_per_block, cache)
        available = cache_memory_budget(
            device.available,
            device.capacity,
            self.draft.memory_utilization,
        )
        return min(blocks, cache_blocks_for_memory(available, cache))


@dataclass(frozen=True, slots=True)
class _TokenRow:
    """A lazy row of vLLM's CPU token matrix, limited to its known-token prefix."""

    tokens: NDArray[np.int32]
    row: int
    end: int

    def __len__(self) -> int:
        return self.end

    def __getitem__(self, position: int, /) -> int:
        return int(cast(np.int32, self.tokens[self.row, position]))


@final
class Drafting:
    """A drafter with a cache of `blocks` blocks, addressed by the block tables of the runner's
    `requests`. The mapping must remain live so each proposal reads current block tables. Block
    tables only grow under an ID; request lifecycle updates retire before replacing them and
    invalidate token snapshots before rewriting tokens while keeping the same blocks."""

    def __init__(
        self, drafter: Drafter, blocks: int, requests: Mapping[str, CachedRequestState]
    ) -> None:
        model = drafter.decoder.model
        if model is None:
            raise RuntimeError("draft weights must be awake before allocating their cache")
        self.drafter = drafter
        self._requests = requests
        self._spec = model.cache
        self._blocks = blocks
        # None while sleep mode released the cache.
        self.session: DraftSession[str] | None = None
        self.restore_cache()

    @property
    def disjoint(self) -> bool:
        """Whether target and draft placement can execute device calls concurrently."""
        return self.drafter.decoder.device.placement != self.drafter.target_device.placement

    def synchronize(self) -> None:
        """Wait for submitted draft forwards before the runner releases draft memory."""
        if self.session is not None:
            self.session.synchronize()

    def release_cache(self) -> None:
        """Release draft KV storage and forget prefixes whose cache contents were dropped."""
        if self.session is not None:
            self.session.close()
        self.session = None

    def restore_cache(self) -> None:
        """Allocate empty draft KV storage after vLLM restores its target cache."""
        self.session = DraftSession(
            self._spec,
            self.drafter.decoder.device,
            self._blocks,
            self.drafter.decoder.vocabulary,
            self.drafter.draft.mask,
        )

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> list[list[int]]:
        """Up to `count` greedy drafts after each request's known tokens in `batch`, in batch order;
        none for a request that sampled no token this step."""
        requests, indices = self._request_specs(batch, sampled, count)
        model, session = self._ready()
        drafted = session.propose(model, requests)
        result: list[list[int]] = [[] for _ in sampled]
        for index, proposals in zip(indices, drafted, strict=True):
            result[index] = list(proposals)
        return result

    def _request_specs(
        self, batch: InputBatch, sampled: list[list[int]], count: int
    ) -> tuple[list[DraftRequest[str]], list[int]]:
        requests: list[DraftRequest[str]] = []
        indices: list[int] = []
        for index, tokens in enumerate(sampled):
            if not tokens or not count:
                continue
            req_id = batch.req_ids[index]
            end = int(cast(np.int32, batch.num_tokens_no_spec[index]))
            requests.append(
                DraftRequest(
                    req_id,
                    _TokenRow(batch.token_ids_cpu, index, end),
                    end - 1,
                    self._requests[req_id].block_ids,
                    count,
                )
            )
            indices.append(index)
        return requests, indices

    def _ready(self) -> tuple[engine.Decoder, DraftSession[str]]:
        model, session = self.drafter.decoder.model, self.session
        if model is None or session is None:
            raise RuntimeError("draft weights and KV cache must be awake before drafting")
        return model, session

    def prefetch(
        self,
        batch: InputBatch,
        accepted: Mapping[str, Sequence[int]],
        count: int,
    ) -> None:
        """Submit requests completed by one target call as a single draft batch."""
        if not count or not accepted:
            return
        requests: list[DraftRequest[str]] = []
        for req_id, accepted_tokens in accepted.items():
            index = batch.req_id_to_index[req_id]
            end = int(cast(np.int32, batch.num_tokens_no_spec[index]))
            request = DraftRequest(
                req_id,
                _TokenRow(batch.token_ids_cpu, index, end),
                end - 1,
                self._requests[req_id].block_ids,
                count,
            )
            requests.append(request.with_accepted(accepted_tokens))
        model, session = self._ready()
        _ = session.propose_async(model, requests)

    def retire(self, req_id: str) -> None:
        """Forget what the cache holds of `req_id`, whose blocks vLLM freed or replaced."""
        if self.session is not None:
            self.session.retire(req_id)

    def invalidate_tokens(self, req_id: str) -> None:
        """Drop a rewritten token snapshot while retaining the target-reusable draft prefix."""
        if self.session is not None:
            self.session.invalidate_tokens(req_id)
