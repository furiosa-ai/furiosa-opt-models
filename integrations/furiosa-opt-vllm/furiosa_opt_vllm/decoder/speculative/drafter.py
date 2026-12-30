"""The proposers of drafts for the requests of vLLM's batch: an ngram match in a request's own
tokens, a suffix tree of every request's, and a draft model loaded beside the target."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, assert_never, cast

import numpy as np

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, refusing
from furiosa_opt_vllm.decoder.cache import budget, fit
from furiosa_opt_vllm.decoder.speculative.draft import (
    DraftRequest,
    DraftSession,
    place,
    refuse_mismatch,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from arctic_inference.suffix_decoding import SuffixDecodingCache  # type: ignore[import-untyped]
    from numpy.typing import NDArray
    from vllm.config import ModelConfig, VllmConfig

    from furiosa_opt_vllm.decoder.config import Root
    from furiosa_opt_vllm.decoder.inputs import CachedRequestState, InputBatch
    from furiosa_opt_vllm.decoder.model import Decoder
    from furiosa_opt_vllm.decoder.runner import Tag
    from furiosa_opt_vllm.decoder.speculative import Draft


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

        def refused(reason: str) -> Refused:
            return Refused("speculative_config.model", reason)

        if target is None:
            raise refused(
                "speculative_config.model requires a target whose attention cache takes token IDs"
            )
        if target_config is None:
            raise refused("requires the target tokenizer configuration")
        # The configs decide whether the draft model can follow the target, so a refused one opens
        # no device and downloads no weight.
        if (vocabulary := draft.model.get_vocab_size()) != target.vocabulary:
            raise refused(
                f"draft vocabulary size {vocabulary} does not match target vocabulary size "
                + str(target.vocabulary)
            )
        if tokenizer_vocabulary(target_config) != tokenizer_vocabulary(draft.model):
            raise refused(
                "speculative_config.model requires matching target and draft token-to-ID mappings"
            )
        source, options = draft.source, draft.options
        with refusing("speculative_config.model"):
            spec = engine.CausalLM(source.config(), **options).spec
            refuse_mismatch(target.model.spec, spec, draft.max_model_len)
        requested = None if draft.placement is None else draft.placement.engine()
        device = target.device
        with refusing("additional_config.furiosa.draft_placement"):
            placement = place(device.placement, requested, options["chips"])
            if placement != device.placement:
                device = engine.Device(placement)
        model = engine.CausalLM(source.open(), **options)
        # The draft model sleeps as the target does and takes its token IDs.
        decoder = replace(
            target, model=model, options=options, source=source, device=device
        ).reload(model)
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
            size = sum(cache.total_entry_bytes for cache in caches)
            blocks = shared // (target_bytes_per_block + size)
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
                self.decoder = self.decoder.sleep(keep=keep)
            case "kv_cache":
                self.session = None
            case _:
                assert_never(tag)

    def wake(self) -> None:
        """Put the released weights back on the device; `allocate` gives them a cache again."""
        self.decoder = self.decoder.wake()

    def reload(self, source: Root[engine.host.Storage]) -> None:
        """Replace the served weights by those of `source`, and forget the prefixes they cached. A
        failed load leaves none on the device, and the ones staged before in host memory."""
        self.decoder = self.decoder.sleep(keep=True)
        if self.session is not None:
            self.session.reset()
        self.decoder = self.decoder.reload(source)

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> list[list[int]]:
        """Up to `count` greedy drafts after each request's known tokens in `batch`, in batch order;
        none for a request that sampled no token this step."""
        requests = {
            index: DraftRequest(
                req_id,
                batch.token_ids_cpu[slot, : int(batch.num_tokens_no_spec[slot])],
                tuple(map(tuple, self.requests[req_id].block_ids)),
                count,
            )
            for index, (req_id, tokens) in enumerate(zip(batch.req_ids, sampled, strict=True))
            if tokens and count
            for slot in (batch.req_id_to_index[req_id],)
        }
        model = self.decoder.active
        if self.session is None:
            raise RuntimeError("the draft cache must be allocated and awake before drafting")
        # `load` opens no other root.
        assert isinstance(model, engine.CausalLM)
        proposals = self.session.propose(model, list(requests.values()))
        drafted = dict(zip(requests, proposals, strict=True))
        return [drafted.get(index, []) for index in range(len(sampled))]

    def retire(self, req_id: str) -> None:
        """Forget what the cache holds of `req_id`, whose blocks vLLM freed or replaced."""
        if self.session is not None:
            self.session.retire(req_id)


class NgramProposer:
    """Host n-gram match proposer over each request's token history."""

    def __init__(self, config: VllmConfig) -> None:
        spec = config.speculative_config
        assert spec is not None
        self.min_n: int = spec.prompt_lookup_min or 1
        self.max_n: int = spec.prompt_lookup_max or 3

    def propose(self, count: int, batch: InputBatch, sampled: list[list[int]]) -> list[list[int]]:
        if count <= 0:
            return [[] for _ in sampled]
        drafts: list[list[int]] = []
        for req_id, tokens in zip(batch.req_ids, sampled, strict=True):
            if not tokens:
                drafts.append([])
                continue
            slot = batch.req_id_to_index[req_id]
            seq = batch.token_ids_cpu[slot, : int(batch.num_tokens_no_spec[slot])]
            drafts.append(self._match(seq, count))
        return drafts

    def _match(self, seq: NDArray[np.int32], count: int) -> list[int]:
        total = len(seq)
        for n in range(min(self.max_n, total - 1), self.min_n - 1, -1):
            matched = seq[: total - n] == seq[total - n]
            for offset in range(1, n):
                matched &= seq[offset : total - n + offset] == seq[total - n + offset]
            starts = np.flatnonzero(matched)
            if starts.size:
                # The latest match that `count` tokens follow, or the one the most tokens follow.
                full = starts[starts + n + count <= total]
                start = int(full[-1] if full.size else starts[0]) + n
                return cast("list[int]", seq[start : start + count].tolist())
        return []


class SuffixDecodingProposer:
    """Suffix-tree draft proposer backed by Arctic Inference's `SuffixDecodingCache`."""

    def __init__(self, config: VllmConfig) -> None:
        try:
            from arctic_inference.suffix_decoding import SuffixDecodingCache
        except ImportError as error:
            raise ImportError(
                "suffix decoding requires arctic-inference (install furiosa-opt-vllm[suffix])"
            ) from error
        spec = config.speculative_config
        assert spec is not None
        self.max_depth: int = spec.suffix_decoding_max_tree_depth
        self.max_spec_factor: float = spec.suffix_decoding_max_spec_factor
        self.min_token_prob: float = spec.suffix_decoding_min_token_prob
        self.cache: SuffixDecodingCache = SuffixDecodingCache(
            max_tree_depth=self.max_depth,
            max_cached_requests=spec.suffix_decoding_max_cached_requests,
        )

    def retire(self, req_id: str) -> None:
        if req_id in self.cache.active_requests:
            self.cache.stop_request(req_id)

    def propose(self, count: int, batch: InputBatch, sampled: list[list[int]]) -> list[list[int]]:
        drafts: list[list[int]] = []
        for req_id, tokens in zip(batch.req_ids, sampled, strict=True):
            slot = batch.req_id_to_index[req_id]
            total = int(batch.num_tokens_no_spec[slot])
            prompt_len = int(batch.num_prompt_tokens[slot])
            if req_id not in self.cache.active_requests:
                self.cache.start_request(req_id, batch.token_ids_cpu[slot, :prompt_len])
                if total > prompt_len:
                    self.cache.add_active_response(
                        req_id, batch.token_ids_cpu[slot, prompt_len:total]
                    )
            elif tokens:
                self.cache.add_active_response(req_id, tokens)
            if count <= 0 or not tokens:
                drafts.append([])
                continue
            start = max(0, total - self.max_depth)
            result = self.cache.speculate(
                req_id,
                batch.token_ids_cpu[slot, start:total],
                max_spec_tokens=count,
                max_spec_factor=self.max_spec_factor,
                min_token_prob=self.min_token_prob,
            )
            drafts.append(result.token_ids[:count])
        return drafts


def tokenizer_vocabulary(config: ModelConfig) -> Mapping[str, int]:
    """The token-to-ID mapping of vLLM's resolved tokenizer settings."""
    from vllm import tokenizers

    return tokenizers.get_tokenizer(
        config.tokenizer,
        revision=config.tokenizer_revision,
        tokenizer_mode=config.tokenizer_mode,
        trust_remote_code=config.trust_remote_code,
    ).get_vocab()
