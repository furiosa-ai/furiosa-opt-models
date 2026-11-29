"""Draft each request on a draft model, whose cache follows the target's block tables.

A draft config with a mask token drafts the later positions in parallel; other checkpoints draft
each position from the previous draft.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast, final

from pydantic import BaseModel
from sglang.srt.runtime_context import get_exec, get_model, get_serving
from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

import furiosa_opt_engine as engine
from furiosa_opt_engine.placement import draft_device
from furiosa_opt_engine.speculative import (
    DraftRequest,
    DraftSession,
    cache_memory_budget,
    resolve_mask_token,
    validate_draft_decoder,
    validate_draft_vocabulary,
)
from furiosa_opt_sglang.checkpoint import checkout
from furiosa_opt_sglang.decoder import RELEASED, Decoder, Location
from furiosa_opt_sglang.platform import (
    CACHE_DTYPES,
    DRAFT_PLACEMENT_ENV,
    CacheDtype,
    Refused,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Set

    from sglang.srt.server_args import ServerArgs

    from furiosa_opt_sglang.platform import Standalone
    from furiosa_opt_sglang.speculative import Decoding


class Config(BaseModel):
    """The config fields read from a draft checkpoint."""

    vocab_size: int


def pinned(handle: Callable[[ServerArgs], None], arguments: ServerArgs) -> None:
    """SGLang's handling of the speculative options, reading the draft's config at the draft's
    revision where it resolves the algorithm's alias."""
    from sglang.srt.arg_groups import speculative_hook

    # SGLang resolves the alias by a private function that drops the revision.
    name = "_resolve_speculative_algorithm_alias"
    resolve = cast("Callable[..., str | None]", getattr(speculative_hook, name))
    revision = cast("str | None", getattr(arguments, "speculative_draft_model_revision", None))

    def revised(
        algorithm: str | None,
        path: str | None,
        trust_remote_code: bool = False,
        kwargs: dict[str, object] | None = None,
    ) -> str | None:
        return resolve(algorithm, path, trust_remote_code, {**(kwargs or {}), "revision": revision})

    setattr(speculative_hook, name, revised)
    try:
        handle(arguments)
    finally:
        setattr(speculative_hook, name, resolve)


@final
class Draft:
    """A draft model cached beside the target's token pool.

    Token histories and block-table prefixes only grow under a request ID; the worker forgets a
    request before EXTEND restarts either prefix, allowing session matching and snapshots to stay
    incremental.
    """

    def __init__(self, options: Standalone, target: Decoder, context: int) -> None:
        serving, model = get_serving(), get_model()
        path, revision = (
            options.speculative_draft_model_path,
            options.speculative_draft_model_revision,
        )
        draft_vocabulary = get_tokenizer(
            path,
            tokenizer_mode=serving.tokenizer_mode,
            trust_remote_code=model.trust_remote_code,
            tokenizer_revision=revision,
            revision=revision,
            tokenizer_backend=serving.tokenizer_backend,
        ).get_vocab()
        target_vocabulary = get_tokenizer(
            serving.tokenizer_path,
            tokenizer_mode=serving.tokenizer_mode,
            trust_remote_code=model.trust_remote_code,
            tokenizer_revision=model.revision,
            tokenizer_backend=serving.tokenizer_backend,
        ).get_vocab()
        if target_vocabulary != draft_vocabulary:
            raise Refused(
                "speculative_draft_model_path",
                "speculative_draft_model_path requires the target's token-to-id mapping",
            )
        directory = checkout(path, revision)
        raw = (Path(directory) / "config.json").read_bytes()
        config = Config.model_validate_json(raw)
        try:
            validate_draft_vocabulary(target.vocabulary, config.vocab_size)
            mask = resolve_mask_token(json.loads(raw), config.vocab_size)
        except ValueError as error:
            raise Refused("speculative_draft_model_path", str(error)) from None
        checkpoint = Location(directory, None)
        if target.model is None:
            raise RuntimeError(RELEASED)
        try:
            mapped = checkpoint.mapped()
        except (NotImplementedError, ValueError) as error:
            raise Refused(
                "speculative_draft_model_path", f"could not map the draft checkpoint: {error}"
            ) from error
        cache_dtype: CacheDtype = (
            options.speculative_draft_kv_cache_dtype
            if options.speculative_draft_kv_cache_dtype is not None
            else cast(CacheDtype, model.kv_cache_dtype)
        )
        loads = engine.LoadOptions().chips(target.model.chips)
        if (engine_cache_dtype := CACHE_DTYPES[cache_dtype]) is not None:
            loads = loads.kv_cache(engine_cache_dtype)
        # As the target's load is under deterministic inference.
        if cast("bool", get_exec().deterministic.enable_deterministic_inference):
            loads = loads.batch_invariant()
        try:
            loads.parse(mapped)
        except (NotImplementedError, ValueError) as error:
            raise Refused("speculative_draft_model_path", str(error)) from error
        requested = options.draft_placement
        placement = None if requested is None else requested.engine()
        try:
            device = draft_device(
                target.device,
                placement,
                target.model.chips,
            )
        except ValueError as error:
            raise Refused(DRAFT_PLACEMENT_ENV, str(error)) from None
        try:
            draft = Decoder.load(
                checkpoint,
                loads,
                device,
                config.vocab_size,
            )
        except NotImplementedError as error:
            raise Refused("speculative_draft_model_path", str(error)) from None
        draft_model = draft.model
        if draft_model is None:
            raise Refused(
                "speculative_draft_model_path",
                "speculative_draft_model_path requires a causal draft model",
            )
        try:
            validate_draft_decoder(target.model, draft_model, context)
        except ValueError as error:
            raise Refused("speculative_draft_model_path", str(error)) from None
        self._decoder: Decoder = draft
        self._target_device: engine.Device = target.device
        self._mask: int | None = mask
        self._session: DraftSession[str] | None = None

    def capacity(self, target: Decoder, target_memory: int, utilization: float) -> int:
        """Target blocks that fit this draft cache under colocated or disjoint placement."""
        draft = self._decoder
        if draft.device.placement == target.device.placement:
            return target.blocks(target_memory, draft)
        device = draft.device
        draft_memory = cache_memory_budget(device.available, device.capacity, utilization)
        return min(target.blocks(target_memory), draft.blocks(draft_memory))

    @property
    def disjoint(self) -> bool:
        """Whether target and draft calls can run on separate physical placements."""
        return self._decoder.device.placement != self._target_device.placement

    def allocate(self, blocks: int) -> None:
        """Allocate a shared draft session with the target token pool's block capacity."""
        if self._session is not None:
            self._session.close()
            self._session = None
        self._session = DraftSession(
            self._decoder.cache_spec,
            self._decoder.device,
            blocks,
            self._decoder.vocabulary,
            self._mask,
        )

    def propose(self, requests: tuple[Decoding, ...]) -> tuple[tuple[int, ...], ...]:
        """Draft each request from its known tokens, reusing the common draft-cache prefix."""
        model, session = self._decoder.model, self._session
        if model is None:
            raise RuntimeError(RELEASED)
        if session is None:
            raise RuntimeError("the target's token pool must be sized before drafting")
        session.retain({request.rid for request in requests})
        return session.propose(model, self._requests(requests))

    def prefetch(self, requests: Sequence[DraftRequest[str]]) -> None:
        """Submit requests completed by one target call as a single draft batch."""
        model, session = self._decoder.model, self._session
        if model is None:
            raise RuntimeError(RELEASED)
        if session is None:
            raise RuntimeError("the target's token pool must be sized before drafting")
        requests = tuple(request for request in requests if request.drafts)
        if not requests:
            return
        _ = session.propose_async(model, requests)

    def synchronize(self) -> None:
        """Drain draft writes before SGLang can release or reuse request blocks."""
        if self._session is not None:
            self._session.synchronize()

    @staticmethod
    def _requests(requests: Sequence[Decoding]) -> tuple[DraftRequest[str], ...]:
        return tuple(
            DraftRequest(
                request.rid,
                request.tokens,
                request.cached,
                (request.blocks,),
                request.drafts,
            )
            for request in requests
        )

    def forget(self, rids: Set[str]) -> None:
        """Drop the cached tokens of `rids`."""
        session = self._session
        if session is not None:
            failures: list[BaseException] = []
            for rid in rids:
                try:
                    session.retire(rid)
                except BaseException as error:
                    failures.append(error)
            if len(failures) == 1:
                raise failures[0]
            if failures:
                raise BaseExceptionGroup("multiple draft requests failed to retire", failures)

    def reset(self) -> None:
        """Forget every cached request prefix."""
        session = self._session
        if session is not None:
            session.reset()
