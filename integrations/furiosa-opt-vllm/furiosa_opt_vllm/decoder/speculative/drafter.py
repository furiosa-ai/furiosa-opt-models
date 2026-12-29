"""Load a draft model beside the target, and draft the requests of vLLM's batch with it."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, assert_never

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder.cache import block_bytes, budget, fit
from furiosa_opt_vllm.decoder.inputs import RELEASED
from furiosa_opt_vllm.decoder.speculative.draft import DraftRequest, DraftSession, paged_blocks

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.config import ModelConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    from furiosa_opt_vllm.decoder.config import Root
    from furiosa_opt_vllm.decoder.runner import Decoder, Tag
    from furiosa_opt_vllm.decoder.speculative import Draft


def draft_placement(
    target: engine.Placement, requested: engine.Placement | None, chips: int
) -> engine.Placement:
    """Where a draft model on `chips` chips loads: the target's placement by default, or the
    `requested` one if it is the target's or shares no chip with it."""
    if requested is None:
        return target
    if len(requested.chips) != chips:
        raise ValueError(f"draft placement must provide {chips} chips; got {len(requested.chips)}")
    if requested != target and set(requested.chips) & set(target.chips):
        raise ValueError(f"draft placement {requested!r} overlaps target placement {target!r}")
    return requested


def validate_draft_decoder(
    target: engine.decoder.Spec, draft: engine.decoder.Spec, context: int
) -> None:
    """Require paged caches of the same block sizes, whose block tables both can read, and a draft
    window of `context` positions."""
    wanted, blocks = paged_blocks(target.cache, "target"), paged_blocks(draft.cache, "draft")
    if blocks != wanted:
        raise ValueError(
            f"target and draft cache block sizes differ (target {wanted}, draft {blocks})"
        )
    if draft.window < context:
        raise ValueError(
            f"draft context window {draft.window} is shorter than required context {context}"
        )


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
        if target.vocabulary != vocabulary:
            raise refused(
                f"draft vocabulary size {vocabulary} does not match target vocabulary size "
                + f"{target.vocabulary}"
            )
        if tokenizer_vocabulary(target_config) != tokenizer_vocabulary(draft.model):
            raise refused(
                "speculative_config.model requires matching target and draft token-to-ID mappings"
            )
        location = checkpoint.locate(draft.model, draft.download_dir)
        options = draft.options
        # The config alone selects the stored model, so a draft model whose cache cannot follow the
        # target's is refused before a device opens or a weight is read.
        try:
            model = engine.CausalLM(location.open(), **options)
            validate_draft_decoder(target.model.spec, model.spec, draft.max_model_len)
        except (NotImplementedError, ValueError) as error:
            raise refused(error) from None
        requested = None if draft.placement is None else draft.placement.engine()
        device = target.device
        try:
            placement = draft_placement(device.placement, requested, options["chips"])
            if placement != device.placement:
                device = engine.Device(placement)
        except ValueError as error:
            raise Refused("additional_config.furiosa.draft_placement", str(error)) from None
        # The draft model shares the target's vocabulary, checked above.
        decoder = replace(
            target,
            model=model,
            loaded=None,
            staged=None,
            options=options,
            checkpoint=location,
            device=device,
        )
        loaded = decoder.load_weights(model, staged=target_config.enable_sleep_mode)
        return cls(loaded, target.device, draft)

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
                self.decoder = self.decoder.release(keep=keep)
            case "kv_cache":
                self.session = None
            case _:
                assert_never(tag)

    def wake(self) -> None:
        """Put the released weights back on the device; `allocate` gives them a cache again."""
        self.decoder = self.decoder.wake()

    def reload(self, source: Root[engine.host.Storage], *, staged: bool) -> None:
        """Replace the served weights by those of `source`, and forget the prefixes they cached. A
        failed load leaves none on the device, and the ones staged before in host memory."""
        self.decoder = self.decoder.release(keep=True)
        if self.session is not None:
            self.session.reset()
        self.decoder = self.decoder.load_weights(source, staged=staged)

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> list[list[int]]:
        """Up to `count` greedy drafts after each request's known tokens in `batch`, in batch order;
        none for a request that sampled no token this step."""
        requests = {
            index: DraftRequest(
                req_id,
                batch.token_ids_cpu[index, : int(batch.num_tokens_no_spec[index])],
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
