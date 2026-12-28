"""The SGLang options and requests the plugin serves, and the engine options a decoder loads with.

- A `Served` record holds the values the plugin serves of the fields it reads; parsing it refuses
  any other value under its field's name.
- `root` picks the engine root whose calls return what SGLang reads, and `options` builds its
  keyword options from SGLang's checkpoint, which the platform checks at startup and the scheduler
  loads with, so the engine alone decides which chips, cache dtypes and models load.
- `verify_checkpoint` refuses at startup, from its config alone, a target or draft checkpoint the
  engine does not load as SGLang reads it; `verify_draft` also the operator's quantization of a
  draft.
- `validate_request` refuses a request before tokenization, and `render` writes a rerank request in
  the checkpoint's input contract.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Final,
    Literal,
    Self,
    TypedDict,
    assert_never,
    cast,
)

from jinja2.sandbox import ImmutableSandboxedEnvironment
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
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.entrypoints.openai.protocol import RerankContent
    from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.sampling.sampling_params import SamplingParams
    from transformers import PretrainedConfig

    import furiosa_opt_models as engine

CacheDtype = Literal["auto", "bf16", "bfloat16", "fp8", "fp8_e4m3"]
DraftCacheDtype = Literal["auto", "bf16", "bfloat16", "fp8_e4m3"]
# A chip or PE index, which no bool or float stands for.
Index = Annotated[int, Field(strict=True, ge=0)]
DRAFT_PLACEMENT_ENV = "FURIOSA_DRAFT_PLACEMENT"
# SGLang's spellings of a `--kv-cache-dtype` of one element type, under the engine's dtype name;
# `auto` keeps the engine's. Whether a model caches in that dtype is the engine's to decide.
CACHE_DTYPES: Final[Mapping[CacheDtype, str | None]] = MappingProxyType(
    {
        "auto": None,
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp8": "float8_e4m3fn",
        "fp8_e4m3": "float8_e4m3fn",
    }
)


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


class Options(TypedDict, total=False):
    """Keyword options of a decoder root."""

    chips: int
    kv_cache: str | None
    architecture: str
    batch_invariant: bool


def sequence_classifier(model_config: ModelConfig) -> bool:
    """Whether the checkpoint declares a sequence-classification architecture."""
    architectures = cast("PretrainedConfig", model_config.hf_config).architectures or []
    return any(name.endswith("ForSequenceClassification") for name in architectures)


def root(
    model_config: ModelConfig,
) -> type[engine.CausalLM] | type[engine.Decoder] | type[engine.Classifier]:
    """The engine root of `model_config`'s checkpoint: scores for a sequence classifier, greedy
    tokens to generate with, or the hidden rows SGLang pools."""
    import furiosa_opt_models as engine

    if sequence_classifier(model_config):
        return engine.Classifier
    return engine.CausalLM if model_config.is_generation else engine.Decoder


def options(
    model_config: ModelConfig,
    tensor: int,
    dtype: CacheDtype,
    *,
    deterministic: bool,
    quantization: str | None,
) -> Options:
    """The engine keyword options for `model_config`'s checkpoint: on `tensor` chips, with the
    cache dtype SGLang spells `dtype`, batch invariant under deterministic inference or speculative
    decoding, as its base model when SGLang pools a causal checkpoint or as its score head for
    sequence classification."""
    from sglang.srt.configs.model_config import is_generation_model
    from sglang.srt.layers.modelopt_utils import canonicalize_modelopt_quant_algo
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

    hf_config = cast("PretrainedConfig", model_config.hf_config)
    if quantization is not None:
        # The engine reads config.json's declaration alone, which SGLang names by its method, or
        # a ModelOpt one by its algorithm or `modelopt`.
        declared = cast("dict[str, object]", getattr(hf_config, "quantization_config", None) or {})
        method = declared.get("quant_method")
        modelopt = canonicalize_modelopt_quant_algo(declared.get("quant_algo"))
        if quantization not in {method, *((modelopt, "modelopt") if modelopt else ())}:
            raise Refused(
                "quantization",
                f"names the checkpoint's own method in config.json, which declares {method!r}",
            )
    loads: Options = {
        "chips": tensor,
        "kv_cache": CACHE_DTYPES[dtype],
        "batch_invariant": deterministic,
    }
    if hf_config.to_dict().get("classifier_from_token"):
        # SGLang has no vocabulary-classifier contract, so any checkpoint would ignore the tokens.
        # The options are built outside the platform's model_path refusal, so refuse here.
        raise Refused(
            "model_path", "the Furiosa SGLang adapter does not expose classifier_from_token scores"
        )
    # The engine loads a sequence classifier's own architecture, which has a score head or is
    # refused; SGLang counts only some of them out of generation.
    if (
        not model_config.is_generation
        and is_generation_model(hf_config.architectures or [])
        and not sequence_classifier(model_config)
    ):
        # SGLang pools the hidden rows of a causal checkpoint's base model.
        base = MODEL_MAPPING_NAMES.get(hf_config.model_type)
        if base is None:
            raise Refused(
                "model_path", f"{hf_config.architectures} has no base model to embed with"
            )
        # The engine validates the architecture when it constructs the decoder.
        loads["architecture"] = base
    return loads


def verify_checkpoint(model_config: ModelConfig, loads: Options, option: str) -> None:
    """Refuse under `option` the checkpoint of `model_config` if the engine cannot construct its
    decoder with `loads`, or would load as BF16 what SGLang found quantized. The config alone
    decides, so a refused checkpoint downloads no weight."""
    from furiosa_opt_sglang.checkpoint import configured

    try:
        _ = root(model_config)(configured(model_config), **loads)
    except (NotImplementedError, ValueError) as error:
        raise Refused(option, str(error)) from None
    # SGLang's model config leaves the method it resolves for the checkpoint untyped.
    method = cast("str | None", model_config.quantization)
    if method is not None and getattr(model_config.hf_config, "quantization_config", None) is None:
        raise Refused(
            option, f"reads a quantization only from config.json, which declares no {method}"
        )


def verify_draft(options: Standalone, tensor: int, *, trust_remote_code: bool) -> None:
    """Refuse a draft the engine does not load on `tensor` chips, or a quantization of it other than
    its checkpoint's own."""
    from sglang.srt.configs.model_config import ModelConfig

    # Without the operator's method, which SGLang would keep over the checkpoint's own.
    draft = ModelConfig(
        options.speculative_draft_model_path,
        trust_remote_code=trust_remote_code,
        revision=options.speculative_draft_model_revision,
        is_draft_model=True,
    )
    stored = cast("str | None", draft.quantization) or "BF16"
    # SGLang resolves `unquant` to none, and `modelopt` to a method of that family.
    method = options.speculative_draft_model_quantization
    if method not in (None, stored, stored.partition("_")[0]):
        raise Refused(
            "speculative_draft_model_quantization",
            f"{method} is not the draft checkpoint's own quantization, {stored}; "
            "the engine quantizes no draft at load, so omit it or pass unquant",
        )
    verify_checkpoint(draft, {"chips": tensor}, "speculative_draft_model_path")


# Every generation request reads its tokens from a decoder call, which returns no scores.
GREEDY: Final = "serves only greedy decoding, without logprobs or logit changes"
EMBEDS: Final = "takes token IDs, not input embeddings"
OVERRIDES: Final = "takes token IDs, without embedding overrides"


class Generation(Served):
    """The fields of a generation request the plugin serves."""

    sampling_params: dict[str, object] = Field(
        description="requires per-request sampling parameters"
    )
    return_hidden_states: Unset
    session_params: Unset
    # SGLang dispatches on these fields' presence, so even an empty value counts.
    token_indices_to_pool: None
    input_embeds: None = Field(description=EMBEDS)
    positional_embed_overrides: None = Field(description=OVERRIDES)
    image_data: Unset
    video_data: Unset
    return_logprob: Unset = Field(description=GREEDY)
    return_sampling_mask: Unset = Field(description=GREEDY)
    custom_logit_processor: Unset = Field(description=GREEDY)


class Greedy(Served):
    """The sampling parameters the plugin serves: plain greedy decoding, the token a decoder call
    selects on the device."""

    # SGLang turns a zero temperature into top_k 1.
    top_k: Literal[1] = Field(description=f"requires temperature 0 or top_k 1: {GREEDY}")
    repetition_penalty: Literal[1] = Field(description=GREEDY)
    frequency_penalty: Unset = Field(description=GREEDY)
    presence_penalty: Unset = Field(description=GREEDY)
    min_new_tokens: Unset = Field(description=GREEDY)
    # SGLang biases the scores of a request given any logit bias, even an empty one.
    logit_bias: None = Field(description=GREEDY)
    regex: Unset = Field(description=GREEDY)
    json_schema: Unset = Field(description=GREEDY)
    ebnf: Unset = Field(description=GREEDY)
    structural_tag: Unset = Field(description=GREEDY)
    beam_width: Unset = Field(description=GREEDY)
    watermark: Unset = Field(description=GREEDY)


class Embedding(Served):
    """The fields of an embedding request the plugin serves."""

    # SGLang dispatches on these fields' presence, so even an empty value counts.
    token_indices_to_pool: None
    decision_layout: None
    input_embeds: None = Field(description=EMBEDS)
    positional_embed_overrides: None = Field(description=OVERRIDES)
    embed_overrides: None = Field(description=OVERRIDES)
    image_data: Unset
    video_data: Unset
    audio_data: Unset


def verify_ids(ids: Sequence[int], vocabulary: int) -> None:
    """Refuse token IDs outside `vocabulary`: the engine never reads an ID, and one past its table
    reads other device memory."""
    if any(not 0 <= id < vocabulary for id in ids):
        raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")


def validate_request(
    manager: TokenizerManager,
    obj: GenerateReqInput | EmbeddingReqInput,
    input_ids: list[int] | None,
) -> None:
    """Refuse a request before tokenization when it carries inputs the plugin does not serve."""
    from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    config, audio = manager.model_config, None
    match obj:
        case GenerateReqInput():
            audio = obj.audio_data
            generation = Generation.parse(obj)
            # SGLang's sampling parameters parse the request's untyped values over the server's
            # preferred ones, which it declares a string and parses from JSON, as tokenization does.
            sampling = cast("Callable[..., SamplingParams]", SamplingParams)
            preferred = cast("dict[str, object] | None", manager.preferred_sampling_params) or {}
            _ = Greedy.parse(sampling(**(preferred | generation.sampling_params)))
        case EmbeddingReqInput():
            _ = Embedding.parse(obj)
            if sequence_classifier(config):
                if obj.dimensions is not None:
                    raise ValueError("a score head does not support embedding dimensions")
                if obj.return_pooled_hidden_states:
                    raise ValueError("a score head does not return pooled hidden states")
        case _:
            assert_never(obj)
    acoustic = config.is_encoder_decoder and hasattr(config.hf_config, "num_mel_bins")
    if audio and not acoustic:
        raise ValueError("audio inputs require an acoustic encoder-decoder model")
    if not input_ids and not audio:
        raise ValueError("furiosa-opt-sglang requires token IDs or audio")
    # SGLang admits any token ID, and the engine's own refusal would stop the scheduler while it
    # runs a step; audio requests carry SGLang's placeholder IDs instead.
    if input_ids and not audio:
        verify_ids(input_ids, config.vocab_size)


def render(
    chat_template: str,
    *,
    query: RerankContent,
    document: RerankContent,
    instruct: str | None,
) -> str:
    """Render a rerank query and document through the checkpoint's chat template.

    The checkpoint templates read `query` and `document` roles and an optional system instruction,
    unlike SGLang's generic renderer, so the plugin replaces it."""

    def text(content: RerankContent) -> str:
        match content:
            case str():
                return content
            case list():
                return "".join(part.text for part in content if part.type == "text")
            case _:
                assert_never(content)

    messages = [
        {"role": role, "content": text(content)}
        for role, content in [("query", query), ("document", document)]
    ]
    if instruct:
        messages.insert(0, {"role": "system", "content": instruct})
    return (
        ImmutableSandboxedEnvironment()
        .from_string(chat_template)
        .render(messages=messages, **({"instruct": instruct} if instruct else {}))
    )
