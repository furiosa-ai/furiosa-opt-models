"""What a decoder serves of SGLang's speculative options.

`speculation` names the algorithm they select; the platform and the runner, which run in different
processes, both ask it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, ClassVar, Final, Literal, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from furiosa_opt_sglang import Refused
from furiosa_opt_sglang.config import Contract, refuse

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

    import furiosa_opt_models as engine


# One chain of drafts a request, which the target verifies within the step that proposed it.
SPECULATION: Final = (
    Contract("dp_size", Contract.one_of(1), "requires dp_size=1 with speculative decoding"),
    # The speculative worker and a draft model hold device memory the memory saver does not release.
    Contract.off(
        "enable_memory_saver",
        "releases no memory under speculative decoding yet; omit --enable-memory-saver",
    ),
    Contract.off("speculative_adaptive"),
    Contract.off("speculative_ngram_external_corpus_path"),
    Contract.off("speculative_ngram_external_sam_budget"),
    Contract.off("speculative_adaptive_config", "does not use an adaptive speculative config"),
    Contract.equal("speculative_accept_threshold_single", 1.0),
    Contract.equal("speculative_accept_threshold_acc", 1.0),
    *(
        Contract(option, Contract.one_of(False), f"requires {option}=false")
        for option in ("speculative_use_rejection_sampling", "speculative_use_block_verification")
    ),
    Contract.absent(
        "speculative_token_map", "uses identical target and draft token IDs without a token map"
    ),
)

# The algorithms the plugin drafts with, one candidate a position: a corpus of the requests' own
# n-grams, and a draft model.
Algorithm: TypeAlias = Literal["NGRAM", "STANDALONE"]

ALGORITHMS: Final[Mapping[Algorithm, tuple[Contract, ...]]] = {
    "NGRAM": (
        Contract.equal("speculative_ngram_min_bfs_breadth", 1),
        Contract.equal("speculative_ngram_max_bfs_breadth", 1),
    ),
    # `verify_draft` refuses a quantization other than the draft checkpoint's own.
    "STANDALONE": (
        Contract(
            "speculative_eagle_topk", Contract.one_of(None, 1), "requires speculative_eagle_topk=1"
        ),
        Contract(
            "speculative_draft_kv_cache_dtype",
            Contract.one_of(None, "auto", "bf16", "bfloat16", "fp8_e4m3"),
            "uses the target KV-cache dtype when unset; supports auto, bf16, bfloat16 or fp8_e4m3 "
            + "for the draft",
        ),
        Contract(
            "speculative_draft_load_format",
            Contract.one_of(None, "auto", "safetensors"),
            "loads auto or safetensors draft checkpoints",
        ),
        Contract.absent(
            "speculative_draft_window_size", "uses the draft model's full attention window"
        ),
        Contract.absent("speculative_draft_sink_size", "does not add draft attention sink tokens"),
    ),
}

# The operator's choice of SGLang's own attention or draft path under speculative decoding, which
# the engine replaces. SGLang snapshots its defaults as raw input, so those count as unset.
ATTENTION: Final = (
    Contract(
        "speculative_attention_mode",
        Contract.one_of(None, "prefill"),
        "uses the engine's draft and verification attention path",
    ),
    Contract.absent(
        "speculative_draft_attention_backend", "uses the engine's draft attention implementation"
    ),
)

DRAFT: Final = tuple(
    Contract(option, Contract.one_of(*served), "uses the engine's draft model implementation")
    for option, *served in (
        ("speculative_moe_runner_backend", None),
        ("speculative_moe_a2a_backend", None),
        ("speculative_dsa_topk_backend", None, "sgl-kernel"),
        ("speculative_enable_w4a4_mxfp4_megamoe", None),
    )
)


def refuse_unserved(server_args: ServerArgs) -> None:
    """Refuse SGLang's own attention and draft paths where the operator asks for one under
    speculative decoding."""
    algorithm = server_args.speculative_algorithm
    if algorithm is None:
        return
    given = SimpleNamespace(**server_args._raw_input)
    refuse(ATTENTION, given)
    if algorithm == "STANDALONE":
        refuse(DRAFT, given)


# A chip or PE index, which no bool or float stands for.
Index = Annotated[int, Field(strict=True, ge=0)]
DRAFT_PLACEMENT_ENV: Final = "FURIOSA_DRAFT_PLACEMENT"


class DraftPlacement(BaseModel):
    """Physical chips and the half-open PE range for a draft decoder."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chips: tuple[Index, ...]
    pes: tuple[Index, Index]

    @classmethod
    def requested(cls) -> Self | None:
        """The placement the environment names, or none."""
        if (value := os.environ.get(DRAFT_PLACEMENT_ENV)) is None:
            return None
        try:
            return cls.model_validate_json(value)
        except ValidationError as error:
            raise Refused(
                DRAFT_PLACEMENT_ENV, f"invalid placement: {error.errors()[0]['msg']}"
            ) from None

    @model_validator(mode="after")
    def check(self) -> Self:
        """The engine's placement decides which chips and PEs place a model."""
        try:
            _ = self.engine()
        except (ValueError, OverflowError) as error:
            raise PydanticCustomError("placement", str(error)) from None
        return self

    def engine(self) -> engine.Placement:
        """These chips and PEs as the engine's placement."""
        import furiosa_opt_models as engine

        return engine.Placement(list(self.chips), range(*self.pes))


def speculation(server_args: ServerArgs) -> Algorithm | None:
    """The algorithm that drafts for `server_args`, or none, refusing options of it the plugin does
    not serve and a draft placement without a draft model."""
    placement = DraftPlacement.requested()
    match server_args.speculative_algorithm:
        case None:
            algorithm = None
        case "NGRAM" | "STANDALONE" as algorithm:
            refuse(SPECULATION, server_args)
            refuse(ALGORITHMS[algorithm], server_args)
        case _:
            supported = ", ".join(map(repr, ALGORITHMS))
            raise Refused("speculative_algorithm", f"speculative_algorithm supports {supported}")
    if placement is not None and algorithm != "STANDALONE":
        raise Refused(DRAFT_PLACEMENT_ENV, "requires speculative_algorithm=STANDALONE")
    return algorithm
