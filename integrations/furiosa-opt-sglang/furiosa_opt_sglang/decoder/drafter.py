"""Load a draft model beside the target, and draft SGLang's decoding requests with it.

`Drafter.load` shares the target's device for a matching placement and opens another for disjoint
chips; it refuses partial overlap and a cache that cannot follow the target's token IDs, block size
or context window. A draft config with a mask token drafts the later positions in parallel."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sglang.srt.runtime_context import get_exec, get_model, get_serving
from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused, checkpoint, refusing
from furiosa_opt_sglang.decoder.cache import budget
from furiosa_opt_sglang.decoder.contracts import DRAFT_PLACEMENT_ENV
from furiosa_opt_sglang.decoder.draft import (
    DraftRequest,
    DraftSession,
    draft_placement,
    validate_draft_decoder,
    validate_draft_vocabulary,
)
from furiosa_opt_sglang.decoder.model import RELEASED, Decoder
from furiosa_opt_sglang.decoder.options import CACHE_DTYPES

if TYPE_CHECKING:
    from collections.abc import Sequence, Set

    from furiosa_opt_sglang.decoder.contracts import Standalone
    from furiosa_opt_sglang.decoder.model import Root
    from furiosa_opt_sglang.decoder.options import Options
    from furiosa_opt_sglang.decoder.speculative import Decoding


def resolve_mask_token(config: Mapping[str, object], vocabulary: int) -> int | None:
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


@dataclass(slots=True)
class Drafter:
    """A draft model, and once `allocate` sizes it, the session of its cache."""

    decoder: Decoder
    mask: int | None
    session: DraftSession | None = None

    @classmethod
    def load(cls, options: Standalone, target: Decoder, context: int) -> Drafter:
        """Load the draft `options` name beside `target`, whose requests grow to `context` tokens,
        after matching tokenizer IDs and cache shape."""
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
        location = checkpoint.Location(checkpoint.checkout(path, revision), None)
        config: dict[str, object] = json.loads(
            (Path(location.directory) / "config.json").read_bytes()
        )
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
        # The stored root is selected from the config alone, so a draft model whose cache cannot
        # follow the target's is refused before a device opens or a weight is read.
        with refusing("speculative_draft_model_path"):
            if not isinstance(vocabulary, int):
                raise ValueError("requires a draft config that names its vocab_size")
            validate_draft_vocabulary(target.vocabulary, vocabulary)
            mask = resolve_mask_token(config, vocabulary)
            stored = engine.CausalLM(location.mapped(), **loads)
            validate_draft_decoder(target.model.spec, stored.spec, context)
        requested = options.draft_placement
        with refusing(DRAFT_PLACEMENT_ENV):
            placement = draft_placement(
                target.device.placement, None if requested is None else requested.engine(), chips
            )
        colocated = placement == target.device.placement
        device = target.device if colocated else engine.Device(placement)
        with refusing("speculative_draft_model_path"):
            return cls(Decoder.load(stored, location, device, vocabulary, options=loads), mask)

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

    def reload(self, source: Root[engine.host.Storage], *, staged: bool) -> None:
        """Replace the served weights by those of `source`, and forget the prefixes they cached. A
        failed load leaves none on the device, and the ones staged before in host memory."""
        self.decoder = self.decoder.release()
        self.reset()
        self.decoder = self.decoder.place(source, staged=staged)

    def propose(self, requests: Sequence[Decoding]) -> list[list[int]]:
        """Draft each request from its known tokens, reusing the common draft-cache prefix."""
        model, session = self.decoder.loaded, self.session
        # A draft loads as a causal language model only, so any other root is a released one.
        if not isinstance(model, engine.CausalLM):
            raise RuntimeError(RELEASED)
        assert session is not None, "the runner sizes the token pools before it drafts"
        session.retain([request.rid for request in requests])
        return session.propose(
            model,
            [
                DraftRequest(request.rid, request.tokens, (request.blocks,), request.drafts)
                for request in requests
            ],
        )

    def forget(self, rids: Set[str]) -> None:
        """Drop the cached tokens of `rids`."""
        if self.session is not None:
            for rid in rids:
                self.session.retire(rid)

    def reset(self) -> None:
        """Forget every cached request prefix."""
        if self.session is not None:
            self.session.reset()
