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

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol, cast, final

from vllm import envs

import furiosa_opt_models as engine
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.admission import Refused
from furiosa_opt_vllm.cache import block_bytes, budget, fit
from furiosa_opt_vllm.decoder import RELEASED, Decoder
from furiosa_opt_vllm.draft_session import DraftRequest, DraftSession, validate_draft_decoder

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy as np
    from vllm.config import ModelConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    from furiosa_opt_vllm.admission import DecoderOptions, Draft
    from furiosa_opt_vllm.decoder import Root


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


def draft_device(
    target: engine.Device, requested: engine.Placement | None, parallelism: int
) -> engine.Device:
    """The device of a draft model on `parallelism` chips: the target's, by default or for its own
    placement, or one opened on disjoint chips; partial overlap is refused."""
    if requested is None:
        return target
    if len(requested.chips) != parallelism:
        raise ValueError(
            f"draft placement must provide {parallelism} chips; got {len(requested.chips)}"
        )
    if requested == target.placement:
        return target
    if set(requested.chips) & set(target.placement.chips):
        raise ValueError(
            f"draft placement {requested!r} overlaps target placement {target.placement!r}"
        )
    return engine.Device(requested)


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
        if target is None or target.loaded is None:
            raise Refused(
                "speculative_config.model",
                "speculative_config.model requires a target whose attention cache takes token IDs",
            )
        if target_config is None:
            raise Refused("speculative_config.model", "requires the target tokenizer configuration")
        # The vocabulary decides before the draft model loads, so a refusal reads no weight.
        draft_vocabulary = draft.model.get_vocab_size()
        if draft_vocabulary != target.vocabulary:
            raise Refused(
                "speculative_config.model",
                f"draft vocabulary size {draft_vocabulary} does not match target vocabulary size "
                f"{target.vocabulary}",
            )
        if _tokenizer_vocabulary(target_config) != _tokenizer_vocabulary(draft.model):
            raise Refused(
                "speculative_config.model",
                "speculative_config.model requires matching target and draft token-to-ID mappings",
            )
        loads: DecoderOptions = {"chips": draft.parallel.tensor_parallel_size}
        if draft.cache_dtype is not None:
            loads["kv_cache"] = draft.cache_dtype
        if envs.VLLM_BATCH_INVARIANT:
            loads["batch_invariant"] = True
        location = checkpoint.located(draft.model, draft.download_dir)
        mapped = location.mapped()
        # The config alone selects the `host.Storage` model, so a draft model whose cache cannot
        # follow the target's is refused before a device opens or a weight is read.
        try:
            model = engine.CausalLM(mapped, **loads)
            validate_draft_decoder(target.model, model, draft.max_model_len)
        except (NotImplementedError, ValueError) as error:
            raise Refused("speculative_config.model", str(error)) from None
        try:
            device = draft_device(
                target.device,
                None if draft.placement is None else draft.placement.engine(),
                draft.parallel.tensor_parallel_size,
            )
        except ValueError as error:
            raise Refused("additional_config.furiosa.draft_placement", str(error)) from None
        copy = mapped.read() if target_config.enable_sleep_mode else None
        released = Decoder(model, None, loads, copy, location, device, draft_vocabulary)
        source = model if copy is None else released.source(copy)
        drafter = cls(released, target.device, draft)
        drafter.loaded(target, source)
        return drafter

    def loaded(self, target: Decoder, source: Root[engine.host.Storage]) -> None:
        """Load the draft weights from `source` beside the awake `target`."""
        if target.loaded is None:
            raise RuntimeError("target weights must be awake before draft weights")
        loaded = source.to_device(self.decoder.device)
        self.decoder = replace(self.decoder, loaded=loaded)

    def capacity(self, blocks: int, target_bytes_per_block: int) -> int:
        """Target blocks that fit beside draft KV under each placement's cache budget.

        `blocks` is target capacity at `target_bytes_per_block`. Colocation splits that resolved
        budget; disjoint placement applies the framework's utilization headroom to the draft cache.
        """
        caches = self.decoder.model.spec.limits.cache
        device = self.decoder.device
        if device.placement == self.target_device.placement:
            shared = blocks * target_bytes_per_block
            blocks = shared // (target_bytes_per_block + block_bytes(caches))
            return min(blocks, *(cache.capacity for cache in caches))
        memory = budget(device.available, device.capacity, self.draft.memory_utilization)
        return min(blocks, fit(caches, memory))


@final
class Drafting:
    """A drafter with a cache of `blocks` blocks, addressed by the block tables of the runner's
    `requests`. The mapping must remain live so each proposal reads current block tables."""

    def __init__(
        self, drafter: Drafter, blocks: int, requests: Mapping[str, CachedRequestState]
    ) -> None:
        self.drafter = drafter
        self._requests = requests
        self._specs = drafter.decoder.model.spec.limits.cache
        self._blocks = blocks
        # None while sleep mode released the cache.
        self.session: DraftSession | None = None
        self.restore_cache()

    def release_cache(self) -> None:
        """Release draft KV storage and forget prefixes whose cache contents were dropped."""
        self.session = None

    def restore_cache(self) -> None:
        """Allocate empty draft KV storage after vLLM restores its target cache."""
        self.session = DraftSession(
            self._specs,
            self.drafter.decoder.device,
            self._blocks,
            self.drafter.decoder.vocabulary,
            self.drafter.draft.mask,
        )

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> list[list[int]]:
        """Up to `count` greedy drafts after each request's known tokens in `batch`, in batch order;
        none for a request that sampled no token this step."""
        requests: list[DraftRequest] = []
        indices: list[int] = []
        for index, tokens in enumerate(sampled):
            if not tokens or not count:
                continue
            req_id = batch.req_ids[index]
            end = int(cast("np.int32", batch.num_tokens_no_spec[index]))
            requests.append(
                DraftRequest(
                    req_id,
                    batch.token_ids_cpu[index, :end],
                    tuple(map(tuple, self._requests[req_id].block_ids)),
                    count,
                )
            )
            indices.append(index)
        decoder, session = self.drafter.decoder, self.session
        if decoder.loaded is None:
            raise RuntimeError(RELEASED)
        # `Drafter.load` opens no other root.
        assert isinstance(decoder.loaded, engine.CausalLM)
        if session is None:
            raise RuntimeError("draft KV cache must be awake before drafting")
        proposals = session.propose(decoder.loaded, requests)
        result: list[list[int]] = [[] for _ in sampled]
        for index, proposal in zip(indices, proposals, strict=True):
            result[index] = proposal
        return result

    def retire(self, req_id: str) -> None:
        """Forget what the cache holds of `req_id`, whose blocks vLLM freed or replaced."""
        if self.session is not None:
            self.session.retire(req_id)
