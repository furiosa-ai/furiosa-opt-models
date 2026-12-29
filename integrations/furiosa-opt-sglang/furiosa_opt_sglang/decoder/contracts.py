"""The SGLang options the plugin serves, each with the requirement the platform's refusal names.

- A `Served` record holds the values the plugin serves of the fields it reads; parsing it refuses
  any other value under its field's name.
- `Speculations` parses SGLang's speculative options into those of the algorithm the plugin drafts
  with; the platform and the runner, which run in different processes, both parse them.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, ClassVar, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

from furiosa_opt_sglang import Refused

if TYPE_CHECKING:
    import furiosa_opt_models as engine

CacheDtype = Literal["auto", "bf16", "bfloat16", "fp8", "fp8_e4m3"]
DraftCacheDtype = Literal["auto", "bf16", "bfloat16", "fp8_e4m3"]
# A chip or PE index, which no bool or float stands for.
Index = Annotated[int, Field(strict=True, ge=0)]
DRAFT_PLACEMENT_ENV = "FURIOSA_DRAFT_PLACEMENT"


def unset(value: object) -> object:
    """`value` when it leaves its feature off: false, empty or none."""
    if value:
        raise ValueError("set")
    return value


# A feature the plugin does not serve: any false, empty or missing value leaves it off.
Unset = Annotated[object, AfterValidator(unset)]


class Served(BaseModel):
    """Values the plugin serves of the fields it reads; parsing a record refuses any other value,
    naming the field and, when it has one, its description as the requirement."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, from_attributes=True)

    @classmethod
    def parse(cls, source: object) -> Self:
        try:
            return cls.model_validate(source)
        except ValidationError as error:
            raise cls.refused(str(error.errors()[0]["loc"][0])) from None

    @classmethod
    def refused(cls, field: str) -> Refused:
        """The refusal of `field`'s value, naming its description as the requirement."""
        requirement = cls.model_fields[field].description
        return Refused(field, requirement or f"does not support {field}")


class Hierarchical(Served):
    """The hierarchical cache's options: a host tier of the engine cache's pages, which the engine
    moves. The platform parses them to refuse, and the host-pool strategy to build the tier."""

    # The host tier holds `hicache_size` GB when set, else `hicache_ratio` times the device pool.
    hicache_ratio: float
    hicache_size: int
    hicache_write_policy: str
    hicache_storage_backend: Unset = Field(
        description="keeps the hierarchical cache in host memory; omit --hicache-storage-backend"
    )
    hicache_host_memory_mode: Literal["cache"] = Field(
        description="keeps host pages as a cache tier; omit --hicache-host-memory-mode"
    )
    hicache_io_backend: Literal["kernel"] = Field(
        description="moves host pages through the engine; omit --hicache-io-backend"
    )
    hicache_mem_layout: Literal["page_first"] = Field(
        description="keeps host pages in the engine's layout; omit --hicache-mem-layout"
    )
    # SGLang resolves the fraction to none for an explicit size; its auto-sizing reads only the
    # device pools it builds itself.
    hicache_host_memory_fraction: None = Field(
        description="sizes the hierarchical cache by --hicache-ratio or --hicache-size"
    )
    # The memory saver frees the cache storage and resumes into new storage, while the host tier
    # keeps copying the storage it was built over; SGLang's memory options, which the strategy
    # parses, leave it out.
    enable_memory_saver: Unset = Field(
        default=False,
        description="releases no memory under a hierarchical cache yet; omit --enable-memory-saver",
    )


class Speculation(Served):
    """The speculative decoding options the plugin serves: one chain of drafts a request, which the
    target verifies within the step that proposed it."""

    dp_size: Literal[1] = Field(description="requires dp_size=1 with speculative decoding")
    # The speculative worker and a draft model hold device memory the memory saver does not release.
    enable_memory_saver: Unset = Field(
        description="releases no memory under speculative decoding yet; omit --enable-memory-saver"
    )
    speculative_adaptive: Unset
    speculative_ngram_external_corpus_path: Unset
    speculative_ngram_external_sam_budget: Unset
    speculative_adaptive_config: Unset = Field(
        default=None, description="does not use an adaptive speculative config"
    )
    speculative_accept_threshold_single: Literal[1.0] = Field(
        default=1.0,
        description="requires speculative_accept_threshold_single=1.0",
    )
    speculative_accept_threshold_acc: Literal[1.0] = Field(
        default=1.0,
        description="requires speculative_accept_threshold_acc=1.0",
    )
    speculative_use_rejection_sampling: Literal[False] = Field(
        default=False, description="requires speculative_use_rejection_sampling=false"
    )
    speculative_use_block_verification: Literal[False] = Field(
        default=False, description="requires speculative_use_block_verification=false"
    )
    speculative_token_map: None = Field(
        default=None, description="uses identical target and draft token IDs without a token map"
    )


class DraftPlacement(BaseModel):
    """Physical chips and the half-open PE range for a draft decoder."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chips: tuple[Index, ...]
    pes: tuple[Index, Index]

    @model_validator(mode="after")
    def placed(self) -> DraftPlacement:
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


class Ngram(Speculation):
    """NGRAM speculation's options: a corpus of the requests' own n-grams, searched one candidate a
    position."""

    speculative_algorithm: Literal["NGRAM"]
    speculative_ngram_min_bfs_breadth: Literal[1] = Field(
        description="requires speculative_ngram_min_bfs_breadth=1"
    )
    speculative_ngram_max_bfs_breadth: Literal[1] = Field(
        description="requires speculative_ngram_max_bfs_breadth=1"
    )
    speculative_ngram_match_type: str
    speculative_ngram_capacity: int
    speculative_ngram_max_trie_depth: int
    speculative_ngram_external_corpus_max_tokens: int


class Standalone(Speculation):
    """STANDALONE speculation's options: a draft model, which drafts one candidate a position."""

    speculative_algorithm: Literal["STANDALONE"]
    speculative_eagle_topk: Literal[1] | None = Field(
        description="requires speculative_eagle_topk=1"
    )
    speculative_draft_model_path: str
    speculative_draft_model_revision: str | None
    speculative_draft_kv_cache_dtype: DraftCacheDtype | None = Field(
        default=None,
        description=(
            "uses the target KV-cache dtype when unset; supports auto, bf16, bfloat16 "
            "or fp8_e4m3 for the draft"
        ),
    )
    speculative_draft_load_format: Literal["auto", "safetensors"] | None = Field(
        default=None, description="loads auto or safetensors draft checkpoints"
    )
    # Startup refuses a method other than the draft checkpoint's own (`verify_draft`).
    speculative_draft_model_quantization: str | None = None
    speculative_draft_window_size: None = Field(
        default=None, description="uses the draft model's full attention window"
    )
    speculative_draft_sink_size: None = Field(
        default=None, description="does not add draft attention sink tokens"
    )
    draft_placement: DraftPlacement | None = None


# Options whose raw values the engine's own attention and draft model replace, by those that keep
# it.
REPLACED: Final[tuple[tuple[str, tuple[str | None, ...], str], ...]] = (
    (
        "speculative_attention_mode",
        (None, "prefill"),
        "uses the engine's draft and verification attention path",
    ),
    (
        "speculative_draft_attention_backend",
        (None,),
        "uses the engine's draft attention implementation",
    ),
)
# SGLang 0.5.22 snapshots defaults in raw input, so its default backend stands for an unset one.
REPLACED_DRAFT: Final[Mapping[str, tuple[str | None, ...]]] = MappingProxyType(
    {
        "speculative_moe_runner_backend": (None,),
        "speculative_moe_a2a_backend": (None,),
        "speculative_dsa_topk_backend": (None, "sgl-kernel"),
        "speculative_enable_w4a4_mxfp4_megamoe": (None,),
    }
)


class Speculations(
    RootModel[Annotated[Ngram | Standalone, Field(discriminator="speculative_algorithm")]]
):
    """The options of each speculative algorithm the plugin serves."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, from_attributes=True)

    @classmethod
    def parse(cls, source: object) -> Ngram | Standalone | None:
        """`source`'s speculative decoding, as its algorithm's options, or none."""
        algorithm = getattr(source, "speculative_algorithm", None)
        raw = getattr(source, "_raw_input", None)
        if algorithm is not None and isinstance(raw, dict):
            controls = REPLACED
            if algorithm == "STANDALONE":
                controls += tuple(
                    (option, accepted, "uses the engine's draft model implementation")
                    for option, accepted in REPLACED_DRAFT.items()
                )
            for option, accepted, requirement in controls:
                if raw.get(option) not in accepted:
                    raise Refused(option, requirement)
        placement = None
        if (requested := os.environ.get(DRAFT_PLACEMENT_ENV)) is not None:
            try:
                placement = DraftPlacement.model_validate_json(requested)
            except ValidationError as error:
                raise Refused(
                    DRAFT_PLACEMENT_ENV, f"invalid placement: {error.errors()[0]['msg']}"
                ) from None
        options = None
        if algorithm is not None:
            try:
                options = cls.model_validate(source).root
            except ValidationError as error:
                raise cls.refusal(error) from None
        if placement is None:
            return options
        if isinstance(options, Standalone):
            return options.model_copy(update={"draft_placement": placement})
        raise Refused(DRAFT_PLACEMENT_ENV, "requires speculative_algorithm=STANDALONE")

    @staticmethod
    def refusal(error: ValidationError) -> Refused:
        """The refusal of the first option `error` names."""
        match error.errors()[0]:
            case {"type": "union_tag_invalid", "ctx": {"expected_tags": str() as tags}}:
                return Refused("speculative_algorithm", f"speculative_algorithm supports {tags}")
            case {"loc": (_, str() as field, *_)}:
                return next(
                    options.refused(field)
                    for options in Speculation.__subclasses__()
                    if field in options.model_fields
                )
            case _:
                raise error


class Recurrent(Served):
    """The recurrent-state options of a model that keeps recurrent state."""

    enable_hierarchical_cache: Unset = Field(
        description="keeps attention pages in host memory, not recurrent state"
    )
    enable_int8_mamba_checkpoint: Unset
    enable_linear_replayssm: Unset
    enable_linear_replayssm_spec: Unset
    mamba_radix_cache_strategy: Literal["auto", "no_buffer"] = Field(
        description="requires mamba_radix_cache_strategy in ('auto', 'no_buffer')"
    )
    mamba_ssm_dtype: Literal["float32"] | None = Field(
        description="requires mamba_ssm_dtype in (None, 'float32')"
    )
