"""Load a draft model beside the target, and draft SGLang's decoding requests with it.

`Drafter.load` shares the target's device for a matching placement and opens another for disjoint
chips; it refuses partial overlap and a cache that cannot follow the target's token IDs, block size
or context window. A draft config with a mask token drafts the later positions in parallel."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sglang.srt.runtime_context import get_exec, get_model, get_serving
from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused, refusing
from furiosa_opt_sglang.checkpoint import Source
from furiosa_opt_sglang.config import CACHE_DTYPES
from furiosa_opt_sglang.decoder.cache import budget
from furiosa_opt_sglang.decoder.config.drafting import DRAFT_PLACEMENT_ENV, DraftPlacement
from furiosa_opt_sglang.decoder.model import Decoder
from furiosa_opt_sglang.decoder.speculative.draft import (
    DraftRequest,
    DraftSession,
    mask_token,
    place,
    refuse_mismatch,
)

if TYPE_CHECKING:
    from collections.abc import Sequence, Set

    from sglang.srt.server_args import ServerArgs

    from furiosa_opt_sglang.decoder.config import Options
    from furiosa_opt_sglang.decoder.model import Root
    from furiosa_opt_sglang.decoder.speculative import Decoding


@dataclass(slots=True)
class Drafter:
    """A draft model and the session of its cache, which `allocate` sizes with the target's."""

    decoder: Decoder
    mask: int | None
    session: DraftSession = field(init=False)
    # The requests the session may hold a prefix of; SGLang names no request that finished.
    held: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, options: ServerArgs, target: Decoder, context: int) -> Drafter:
        """Load the draft `options` name beside `target`, whose requests grow to `context` tokens.
        Its tokenizer and config decide first, so a refused draft opens no device and downloads no
        weight."""
        serving, model = get_serving(), get_model()
        path = options.speculative_draft_model_path
        revision = options.speculative_draft_model_revision

        def tokens(name: str, **revisions: str | None) -> Mapping[str, int]:
            return get_tokenizer(
                name,
                tokenizer_mode=serving.tokenizer_mode,
                trust_remote_code=model.trust_remote_code,
                tokenizer_backend=serving.tokenizer_backend,
                **revisions,
            ).get_vocab()

        drafted = tokens(path, tokenizer_revision=revision, revision=revision)
        if tokens(serving.tokenizer_path, tokenizer_revision=model.revision) != drafted:
            raise Refused(
                "speculative_draft_model_path",
                "speculative_draft_model_path requires the target's token-to-id mapping",
            )
        source = Source(path, revision, {}, model.download_dir)
        config = source.config().configs["config.json"]
        vocabulary = config.get("vocab_size")
        chips = target.model.spec.chips
        loads: Options = {
            "chips": chips,
            "kv_cache": CACHE_DTYPES[
                options.speculative_draft_kv_cache_dtype or model.kv_cache_dtype
            ],
            # As the target's load is under deterministic inference.
            "batch_invariant": get_exec().deterministic.enable_deterministic_inference,
        }
        with refusing("speculative_draft_model_path"):
            # A JSON boolean is an `int` too, and names no size.
            if type(vocabulary) is not int:
                raise ValueError("requires a draft config that names its vocab_size")
            if vocabulary != target.vocabulary:
                raise ValueError(
                    f"draft vocabulary size {vocabulary} does not match target vocabulary size "
                    + f"{target.vocabulary}"
                )
            mask = mask_token(config, vocabulary)
            described = engine.CausalLM(source.config(), **loads)
            refuse_mismatch(target.model.spec, described.spec, context)
        requested = DraftPlacement.requested()
        with refusing(DRAFT_PLACEMENT_ENV):
            placement = place(
                target.device.placement, None if requested is None else requested.engine(), chips
            )
        colocated = placement == target.device.placement
        device = target.device if colocated else engine.Device(placement)
        with refusing("speculative_draft_model_path"):
            stored = engine.CausalLM(source.open(), **loads)
            return cls(Decoder.load(stored, source, device, vocabulary, options=loads), mask)

    def capacity(self, target: Decoder, target_memory: int, utilization: float) -> int:
        """Target blocks that fit this draft cache under colocated or disjoint placement."""
        draft = self.decoder
        if draft.device.placement == target.device.placement:
            return target.blocks(target_memory, draft)
        return min(target.blocks(target_memory), draft.blocks(budget(draft.device, utilization)))

    def allocate(self, blocks: int) -> None:
        """Give the draft model an empty cache of `blocks` blocks, which the target's block tables
        address."""
        self.session = DraftSession(
            self.decoder.model.spec.cache,
            self.decoder.device,
            blocks,
            self.decoder.vocabulary,
            self.mask,
        )

    def propose(self, requests: Sequence[Decoding]) -> list[list[int]]:
        """Draft each request from its known tokens, reusing the common draft-cache prefix."""
        model = self.decoder.active
        assert isinstance(model, engine.CausalLM), "a draft loads as a causal language model"
        rids = {request.rid for request in requests}
        self.forget(self.held - rids)
        self.held |= rids
        return self.session.propose(
            model,
            [
                DraftRequest(request.rid, request.tokens, (request.blocks,), request.drafts)
                for request in requests
            ],
        )

    def forget(self, rids: Set[str]) -> None:
        """Drop the cached tokens of `rids`."""
        for rid in rids:
            self.session.retire(rid)
        self.held -= rids

    def reset(self) -> None:
        """Forget every cached request prefix."""
        self.session.reset()
        self.held.clear()

    def reload(self, source: Root[engine.host.Storage]) -> None:
        """Replace the served weights by those of `source`, and forget the prefixes they cached. A
        failed load leaves none on the device, and the ones staged before in host memory."""
        self.decoder = self.decoder.sleep()
        self.reset()
        self.decoder = self.decoder.reload(source)
