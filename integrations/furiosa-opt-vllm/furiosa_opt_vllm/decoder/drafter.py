"""Load a draft model beside the target, and draft the requests of vLLM's batch with it.

`Drafter.load` shares the target's device for a matching placement and opens another for disjoint
chips; it refuses partial overlap and a cache that cannot follow the target's token IDs, block size
or context window."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never, cast

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder.cache import block_bytes, budget, fit
from furiosa_opt_vllm.decoder.draft import (
    DraftRequest,
    DraftSession,
    draft_device,
    validate_draft_decoder,
    validate_draft_vocabulary,
)
from furiosa_opt_vllm.decoder.model import RELEASED, Decoder

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from numpy.typing import NDArray
    from vllm.config import ModelConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    from furiosa_opt_vllm.decoder.options import Root
    from furiosa_opt_vllm.decoder.runner import Tag
    from furiosa_opt_vllm.decoder.speculative import Draft


def tokenizer_vocabulary(config: ModelConfig) -> Mapping[str, int]:
    """The token-to-ID mapping of vLLM's resolved tokenizer settings."""
    from vllm import tokenizers

    return tokenizers.get_tokenizer(
        config.tokenizer,
        revision=config.tokenizer_revision,
        tokenizer_mode=config.tokenizer_mode,
        trust_remote_code=config.trust_remote_code,
    ).get_vocab()


@dataclass(slots=True)
class Drafter:
    """A draft model, and once `allocate` sizes it, the session of its cache."""

    decoder: Decoder
    target_device: engine.Device
    draft: Draft
    # None before the target's cache is sized, and while sleep mode released the draft's.
    session: DraftSession | None = None
    # The runner's live requests, so that each proposal reads current block tables.
    requests: Mapping[str, CachedRequestState] = field(default_factory=dict)

    @classmethod
    def load(
        cls, draft: Draft, target: Decoder | None, target_config: ModelConfig | None
    ) -> Drafter:
        """Load `draft` beside token-input `target` after matching tokenizer IDs and cache shape."""

        def refused(reason: object) -> Refused:
            return Refused("speculative_config.model", str(reason))

        if target is None or target.loaded is None:
            raise refused(
                "speculative_config.model requires a target whose attention cache takes token IDs"
            )
        if target_config is None:
            raise refused("requires the target tokenizer configuration")
        # The vocabulary decides before the draft model loads, so a refusal reads no weight.
        vocabulary = draft.model.get_vocab_size()
        try:
            validate_draft_vocabulary(target.vocabulary, vocabulary)
        except ValueError as error:
            raise refused(error) from None
        if tokenizer_vocabulary(target_config) != tokenizer_vocabulary(draft.model):
            raise refused(
                "speculative_config.model requires matching target and draft token-to-ID mappings"
            )
        location = checkpoint.located(draft.model, draft.download_dir)
        mapped, options = location.mapped(), draft.options
        # The config alone selects the stored model, so a draft model whose cache cannot follow the
        # target's is refused before a device opens or a weight is read.
        try:
            model = engine.CausalLM(mapped, **options)
            validate_draft_decoder(target.model.spec, model.spec, draft.max_model_len)
        except (NotImplementedError, ValueError) as error:
            raise refused(error) from None
        try:
            requested = None if draft.placement is None else draft.placement.engine()
            device = draft_device(target.device, requested, options["chips"])
        except ValueError as error:
            raise Refused("additional_config.furiosa.draft_placement", str(error)) from None
        released = Decoder(model, None, None, options, location, device, vocabulary)
        decoder = released.placed(model, staged=target_config.enable_sleep_mode)
        return cls(decoder, target.device, draft)

    def capacity(self, blocks: int, target_bytes_per_block: int) -> int:
        """Target blocks that fit beside draft KV under each placement's cache budget.

        `blocks` is target capacity at `target_bytes_per_block`. Colocation splits that resolved
        budget; disjoint placement applies the framework's utilization headroom to the draft cache.
        """
        caches = self.decoder.model.spec.cache
        device = self.decoder.device
        if device.placement == self.target_device.placement:
            shared = blocks * target_bytes_per_block
            blocks = shared // (target_bytes_per_block + block_bytes(caches))
            return min(blocks, *(cache.capacity for cache in caches))
        memory = budget(device, self.draft.memory_utilization)
        return min(blocks, fit(caches, memory))

    def allocate(self, blocks: int, requests: Mapping[str, CachedRequestState]) -> None:
        """Give the draft model an empty cache of `blocks` blocks, which the block tables of
        `requests` address."""
        self.requests, decoder = requests, self.decoder
        self.session = DraftSession(
            decoder.model.spec.cache, decoder.device, blocks, decoder.vocabulary, self.draft.mask
        )

    def release(self, tag: Tag, *, keep: bool) -> None:
        """Drop the device memory `tag` names; `keep` leaves the weights staged in host memory."""
        match tag:
            case "weights":
                self.decoder = self.decoder.released(keep=keep)
            case "kv_cache":
                self.session = None
            case _:
                assert_never(tag)

    def wake(self) -> None:
        """Put the released weights back on the device; `allocate` gives them a cache again."""
        self.decoder = self.decoder.woken()

    def reload(self, source: Root[engine.host.Storage], *, staged: bool) -> None:
        """Replace the served weights by those of `source`, and forget the prefixes they cached. A
        failed load leaves none on the device, and the ones staged before in host memory."""
        self.decoder = self.decoder.released(keep=True)
        if self.session is not None:
            self.session.reset()
        self.decoder = self.decoder.placed(source, staged=staged)

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> list[list[int]]:
        """Up to `count` greedy drafts after each request's known tokens in `batch`, in batch order;
        none for a request that sampled no token this step."""
        # vLLM's batch keeps its counts in an untyped array.
        known = cast("NDArray[np.int32]", batch.num_tokens_no_spec)
        requests = {
            index: DraftRequest(
                req_id,
                batch.token_ids_cpu[index, : int(known[index])],
                tuple(map(tuple, self.requests[req_id].block_ids)),
                count,
            )
            for index, (req_id, tokens) in enumerate(zip(batch.req_ids, sampled, strict=True))
            if tokens and count
        }
        if self.decoder.loaded is None:
            raise RuntimeError(RELEASED)
        if self.session is None:
            raise RuntimeError("the draft cache must be allocated and awake before drafting")
        # `load` opens no other root.
        assert isinstance(self.decoder.loaded, engine.CausalLM)
        proposals = self.session.propose(self.decoder.loaded, list(requests.values()))
        drafted = dict(zip(requests, proposals, strict=True))
        return [drafted.get(index, []) for index in range(len(sampled))]

    def retire(self, req_id: str) -> None:
        """Forget what the cache holds of `req_id`, whose blocks vLLM freed or replaced."""
        if self.session is not None:
            self.session.retire(req_id)
