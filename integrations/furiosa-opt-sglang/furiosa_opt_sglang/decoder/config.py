"""The SGLang options and requests the plugin serves, and how a decoder loads with them.

- A `Contract` table states which values of an option the plugin serves, and the requirement its
  refusal names; `refuse` applies one to any object that holds the options.
- `speculation` names the algorithm SGLang's speculative options select; the platform and the
  runner, which run in different processes, both ask it.
- `validate_request` serves token IDs or audio, decoded greedily or embedded on the device.
- `root` picks the engine root whose calls return what SGLang reads, and `options` builds its
  keyword options from SGLang's checkpoint, which the platform checks at startup and the scheduler
  loads with, so the engine alone decides which chips, cache dtypes and models load.
- `verify_checkpoint` refuses at startup, from its config alone, a target or draft checkpoint the
  engine does not load as SGLang reads it; `verify_draft` also the operator's quantization of a
  draft.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import not_
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Final,
    Literal,
    Self,
    TypeAlias,
    TypedDict,
    assert_never,
)

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from furiosa_opt_sglang import Refused, refusing

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.server_args import ServerArgs
    from transformers import PretrainedConfig

    import furiosa_opt_models as engine


@dataclass(frozen=True, slots=True)
class Contract:
    """An option the plugin serves only at the values `accepts` holds for, and what a refusal says
    of it."""

    option: str
    accepts: Callable[[object], bool]
    requirement: str

    @classmethod
    def equal(cls, option: str, value: object) -> Self:
        """`option` served only at `value`."""
        return cls(option, one_of(value), f"requires {option}={value}")

    @classmethod
    def off(cls, option: str, requirement: str | None = None) -> Self:
        """A feature the plugin does not serve: any false, empty or missing value leaves it off."""
        return cls(option, not_, requirement or f"does not support {option}")

    @classmethod
    def absent(cls, option: str, requirement: str | None = None) -> Self:
        """An option refused whenever it is given, even empty."""
        return cls(option, one_of(None), requirement or f"does not support {option}")


def one_of(*served: object) -> Callable[[object], bool]:
    """Whether a value is one of `served`."""
    return lambda value: value in served


def refuse(contracts: Iterable[Contract], source: object) -> None:
    """Refuse the first option of `source` that breaks its contract."""
    for contract in contracts:
        if not contract.accepts(getattr(source, contract.option)):
            raise Refused(contract.option, contract.requirement)


# SGLang's spellings of a `--kv-cache-dtype` of one element type, under the engine's dtype name;
# `auto` keeps the engine's. Whether a model caches in that dtype is the engine's to decide.
CACHE_DTYPES: Final[Mapping[str, str | None]] = {
    "auto": None,
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp8": "float8_e4m3fn",
    "fp8_e4m3": "float8_e4m3fn",
}

# The operator's choice of the options the platform pins or the engine replaces; SGLang's own
# defaults for them stand.
REQUESTED: Final = (
    Contract("dtype", one_of("auto", "bfloat16"), "requires bfloat16 weights"),
    Contract("load_format", one_of("auto", "safetensors"), "loads safetensors checkpoints"),
    Contract("device", one_of(None, "cpu"), "keeps framework tensors on the host; omit --device"),
    *(
        Contract(
            option,
            one_of(None, "torch_native"),
            f"runs attention in the engine; omit --{option.replace('_', '-')}",
        )
        for option in (
            "attention_backend",
            "prefill_attention_backend",
            "decode_attention_backend",
        )
    ),
)

LORA: Final = "serves no LoRA adapter; omit --enable-lora and --lora-paths"

# The options SGLang derived from the operator's flags.
SERVED: Final = (
    # The platform spaces data-parallel replicas a tensor degree of chips apart.
    *(
        Contract.equal(option, 1)
        for option in (
            "ep_size",
            "pp_size",
            "nnodes",
            "gpu_id_step",
            "dcp_size",
            "attn_cp_size",
            "attn_dp_size",
        )
    ),
    Contract.off("enable_lora", LORA),
    Contract.off("lora_paths", LORA),
    Contract.off(
        "quantization_param_path",
        "loads no external quantization parameter file; omit --quantization-param-path",
    ),
    Contract.off("enable_hisparse"),
    Contract.off("enable_return_hidden_states"),
    Contract.off("enable_return_routed_experts"),
    Contract.off("enable_return_indexer_topk"),
    Contract.off(
        "enable_watermark",
        "serves no watermarking, which samples from scores the engine does not return",
    ),
    Contract.off(
        "enable_strict_thinking",
        "serves no strict thinking, which masks scores the engine does not return",
    ),
    Contract.off("dllm_algorithm"),
    Contract.off("enable_unified_memory"),
    Contract.off("enable_lmcache"),
    Contract.off("enable_flexkv"),
    Contract.off("enable_unified_cache_external_linker"),
    Contract.off("prefill_only_disable_kv_cache"),
    # Of SGLang's EPD roles the engine runs only registered encoder-only media producers.
    Contract.off("language_only"),
    # The engine places every weight it loads; SGLang's per-layer embedding offload moves tables of
    # its own model, and its backend and directory options take effect only with it.
    Contract.off("ple_offload_embedding"),
    Contract(
        "disaggregation_mode",
        one_of("null", "prefill", "decode"),
        "serves SGLang prefill/decode disaggregation only through bounded NIXL or Mooncake staging",
    ),
    Contract.equal("startup_weight_load_mode", "serial"),
    Contract(
        "kv_cache_dtype",
        one_of(*CACHE_DTYPES),
        "names the engine a cache dtype only for --kv-cache-dtype auto, bf16, bfloat16, fp8 or "
        + "fp8_e4m3",
    ),
)

DISAGGREGATION: Final = (
    Contract(
        "disaggregation_transfer_backend",
        one_of("nixl", "mooncake"),
        "uses NIXL or Mooncake TCP for bounded engine-cache staging",
    ),
    Contract(
        "disaggregation_decode_host_receive_threshold",
        lambda value: isinstance(value, (int, float)) and value >= 1,
        "receives cache pages into bounded host staging",
    ),
    Contract(
        "disaggregation_decode_retraction_backup",
        one_of(None, "cpu_tensor", "none"),
        "backs retracted requests up through SGLang's CPU tensor staging path",
    ),
    Contract.off(
        "disaggregation_decode_enable_offload_kvcache",
        "does not separately offload the decode cache",
    ),
    Contract.off(
        "disaggregation_enable_kv_checksum",
        "does not run SGLang's CUDA KV checksum kernel over host staging",
    ),
    Contract(
        "speculative_algorithm",
        one_of(None, "STANDALONE"),
        "refuses NGRAM disaggregation because SGLang's decode-side token relay is not an NGRAM "
        + "draft",
    ),
    Contract(
        "tp_size",
        one_of(1),
        "requires tp_size=1 for disaggregation so both servers share page layout",
    ),
)

# The hierarchical cache's options: a host tier of the engine cache's pages, which the engine
# moves. SGLang resolves the memory fraction to none for an explicit size; its auto-sizing reads
# only the device pools it builds itself.
HOST_TIER: Final = (
    Contract(
        "hicache_host_memory_mode",
        one_of("cache"),
        "keeps host pages as a cache tier; omit --hicache-host-memory-mode",
    ),
    Contract(
        "hicache_io_backend",
        one_of("kernel"),
        "moves host pages through the engine; omit --hicache-io-backend",
    ),
    Contract(
        "hicache_mem_layout",
        one_of("page_first"),
        "keeps host pages in the engine's layout; omit --hicache-mem-layout",
    ),
    Contract.absent(
        "hicache_host_memory_fraction",
        "sizes the hierarchical cache by --hicache-ratio or --hicache-size",
    ),
)


def storage_backend_adapter(storage_backend: str | None) -> tuple[str, str] | None:
    """Validate the backend and return its adapter without needing allocated page geometry."""
    if storage_backend in (None, "sim", "dynamic"):
        return None
    if storage_backend == "shm":
        raise ValueError(
            "SGLang storage backend 'shm' requires a shared-memory HostKVCache; the"
            " engine host tensor pages are process-local and cannot satisfy that"
            " contract"
        )
    adapters = {
        "file": ("furiosa_opt_sglang.decoder.cache.offload.storage", "FuriosaHiCacheFile"),
        "mooncake": ("furiosa_opt_sglang.decoder.cache.offload.mooncake", "FuriosaHiCacheMooncake"),
        "mori": ("furiosa_opt_sglang.decoder.cache.offload.umbp", "FuriosaHiCacheUMBPStore"),
        "seaweedfs": (
            "furiosa_opt_sglang.decoder.cache.offload.seaweedfs",
            "FuriosaHiCacheSeaweedFSStore",
        ),
        "hf3fs": ("furiosa_opt_sglang.decoder.cache.offload.hf3fs", "FuriosaHiCacheHF3FS"),
        "nixl": ("furiosa_opt_sglang.decoder.cache.offload.nixl", "FuriosaHiCacheNixl"),
    }
    adapter = adapters.get(storage_backend)
    if adapter is None:
        reasons = {
            "aibrix": (
                "AIBrix stores NCLD tensors; the engine exposes opaque pages with "
                "interleaved K/V rows and has no tested strided NCLD page bridge"
            ),
            "eic": (
                "EIC's native MHA path stores separate contiguous _k/_v values, while "
                "engine pages expose one interleaved K/V region"
            ),
            "npu_memcache": (
                "NPU MemCache's native MHA path registers tensor roots and maps "
                "separate _k/_v pointers; engine pages are independent interleaved "
                "regions"
            ),
            "simm": (
                "SiMM's native MHA path registers one kv_buffer memory region and "
                "builds contiguous per-component BlockViews; engine pages are separate "
                "interleaved regions"
            ),
            "tensorcast": (
                "TensorCast's native MHA path requires separate contiguous K/V spans "
                "and its allocator mode requires TensorcastHostTensorAllocator; scratch"
                " mode needs a separate configured capacity and staging adapter"
            ),
        }
        reason = reasons.get(storage_backend)
        if reason is not None:
            raise ValueError(f"SGLang storage backend {storage_backend!r} is unsupported: {reason}")
        raise ValueError(
            f"SGLang storage backend {storage_backend!r} has no engine-page adapter; "
            "Furiosa page adapters support 'file', 'hf3fs', 'mooncake', 'mori', 'nixl', and "
            "'seaweedfs'; 'sim' is a keys-only benchmark simulator"
        )
    return adapter


def storage_backend(value: str | None) -> bool:
    try:
        storage_backend_adapter(value)
    except ValueError:
        return False
    return True


HIERARCHICAL: Final = (
    *HOST_TIER,
    Contract(
        "hicache_storage_backend",
        storage_backend,
        (
            "uses file, hf3fs, mooncake, mori, nixl, seaweedfs, sim or a compatible"
            " dynamic page backend"
        ),
    ),
    # The memory saver resumes into new storage, while the host tier copies the storage it was
    # built over.
    Contract.off(
        "enable_memory_saver",
        "releases no memory under a hierarchical cache yet; omit --enable-memory-saver",
    ),
)

# A model that keeps recurrent state.
RECURRENT: Final = (
    Contract.off(
        "enable_hierarchical_cache", "keeps attention pages in host memory, not recurrent state"
    ),
    Contract.off("enable_int8_mamba_checkpoint"),
    Contract.off("enable_linear_replayssm"),
    Contract.off("enable_linear_replayssm_spec"),
    Contract(
        "mamba_radix_cache_strategy",
        one_of("auto", "no_buffer"),
        "requires mamba_radix_cache_strategy in ('auto', 'no_buffer')",
    ),
    Contract(
        "mamba_ssm_dtype",
        one_of(None, "float32"),
        "requires mamba_ssm_dtype in (None, 'float32')",
    ),
)

# One chain of drafts a request, which the target verifies within the step that proposed it.
SPECULATION: Final = (
    Contract("dp_size", one_of(1), "requires dp_size=1 with speculative decoding"),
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
        Contract(option, one_of(False), f"requires {option}=false")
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
        Contract("speculative_eagle_topk", one_of(None, 1), "requires speculative_eagle_topk=1"),
        Contract(
            "speculative_draft_kv_cache_dtype",
            one_of(None, "auto", "bf16", "bfloat16", "fp8_e4m3"),
            "uses the target KV-cache dtype when unset; supports auto, bf16, bfloat16 or fp8_e4m3 "
            + "for the draft",
        ),
        Contract(
            "speculative_draft_load_format",
            one_of(None, "auto", "safetensors"),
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
        one_of(None, "prefill"),
        "uses the engine's draft and verification attention path",
    ),
    Contract.absent(
        "speculative_draft_attention_backend", "uses the engine's draft attention implementation"
    ),
)
DRAFT: Final = tuple(
    Contract(option, one_of(*served), "uses the engine's draft model implementation")
    for option, *served in (
        ("speculative_moe_runner_backend", None),
        ("speculative_moe_a2a_backend", None),
        ("speculative_dsa_topk_backend", None, "sgl-kernel"),
        ("speculative_enable_w4a4_mxfp4_megamoe", None),
    )
)

# Every generation request reads its tokens from a decoder call, which returns no scores.
GREEDY: Final = "serves only greedy decoding, without logprobs or logit changes"
EMBEDS: Final = "takes token IDs, not input embeddings"
OVERRIDES: Final = "takes token IDs, without embedding overrides"

GENERATION: Final = (
    Contract(
        "sampling_params",
        lambda value: isinstance(value, dict),
        "requires per-request sampling parameters",
    ),
    Contract.off("return_hidden_states"),
    Contract.off("session_params"),
    # SGLang dispatches on these fields' presence, so even an empty value counts.
    Contract.absent("token_indices_to_pool"),
    Contract.absent("input_embeds", EMBEDS),
    Contract.absent("positional_embed_overrides", OVERRIDES),
    Contract.off("image_data"),
    Contract.off("video_data"),
    Contract.off("return_logprob", GREEDY),
    Contract.off("return_sampling_mask", GREEDY),
    Contract.off("custom_logit_processor", GREEDY),
)

# Plain greedy decoding, the token a decoder call selects on the device.
SAMPLING: Final = (
    # SGLang turns a zero temperature into top_k 1.
    Contract("top_k", one_of(1), f"requires temperature 0 or top_k 1: {GREEDY}"),
    Contract("repetition_penalty", one_of(1), GREEDY),
    Contract.off("frequency_penalty", GREEDY),
    Contract.off("presence_penalty", GREEDY),
    Contract.off("min_new_tokens", GREEDY),
    # SGLang biases the scores of a request given any logit bias, even an empty one.
    Contract.absent("logit_bias", GREEDY),
    Contract.off("regex", GREEDY),
    Contract.off("json_schema", GREEDY),
    Contract.off("ebnf", GREEDY),
    Contract.off("structural_tag", GREEDY),
    Contract.off("beam_width", GREEDY),
    Contract.off("watermark", GREEDY),
)

EMBEDDING: Final = (
    # SGLang dispatches on these fields' presence, so even an empty value counts.
    Contract.absent("token_indices_to_pool"),
    Contract.absent("decision_layout"),
    Contract.absent("input_embeds", EMBEDS),
    Contract.absent("positional_embed_overrides", OVERRIDES),
    Contract.absent("embed_overrides", OVERRIDES),
    Contract.off("image_data"),
    Contract.off("video_data"),
    Contract.off("audio_data"),
)


def refuse_unserved(server_args: ServerArgs) -> None:
    """Refuse the first server option the plugin serves for no model."""
    # Resolution snapshots every option the operator passed before its first rule runs.
    requested = SimpleNamespace(**server_args._raw_input)
    refuse(REQUESTED, requested)
    refuse(SERVED, server_args)
    algorithm = server_args.speculative_algorithm
    if algorithm is not None:
        refuse(ATTENTION, requested)
    if algorithm == "STANDALONE":
        refuse(DRAFT, requested)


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


def sequence_classifier(model_config: ModelConfig) -> bool:
    """Whether the checkpoint declares a sequence-classification architecture."""
    architectures: list[str] = model_config.hf_config.architectures or []
    return any(name.endswith("ForSequenceClassification") for name in architectures)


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
            refuse(GENERATION, obj)
            # SGLang's sampling parameters parse the request's untyped values over the server's
            # preferred ones, which it declares a string and parses from JSON, as tokenization does.
            preferred: dict[str, Any] = manager.preferred_sampling_params or {}
            refuse(SAMPLING, SamplingParams(**(preferred | obj.sampling_params)))
        case EmbeddingReqInput():
            refuse(EMBEDDING, obj)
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


class Options(TypedDict, total=False):
    """Keyword options of a decoder root."""

    chips: int
    kv_cache: str | None
    architecture: str
    batch_invariant: bool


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
    dtype: str,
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

    hf_config: PretrainedConfig = model_config.hf_config
    if quantization is not None:
        # The engine reads config.json's declaration alone, which SGLang names by its method, or
        # a ModelOpt one by its algorithm or `modelopt`.
        declared: dict[str, str] = getattr(hf_config, "quantization_config", None) or {}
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
    from furiosa_opt_sglang.checkpoint import read_config

    with refusing(option):
        _ = root(model_config)(read_config(model_config), **loads)
    method = model_config.quantization
    if method is not None and getattr(model_config.hf_config, "quantization_config", None) is None:
        raise Refused(
            option, f"reads a quantization only from config.json, which declares no {method}"
        )


def verify_draft(server_args: ServerArgs, tensor: int) -> None:
    """Refuse a draft the engine does not load on `tensor` chips, or a quantization of it other than
    its checkpoint's own."""
    from sglang.srt.configs.model_config import ModelConfig

    # Without the operator's method, which SGLang would keep over the checkpoint's own.
    draft = ModelConfig(
        server_args.speculative_draft_model_path,
        trust_remote_code=server_args.trust_remote_code,
        revision=server_args.speculative_draft_model_revision,
        is_draft_model=True,
    )
    stored: str = draft.quantization or "BF16"
    # SGLang resolves `unquant` to none, and `modelopt` to a method of that family.
    method = server_args.speculative_draft_model_quantization
    if method not in (None, stored, stored.partition("_")[0]):
        raise Refused(
            "speculative_draft_model_quantization",
            f"{method} is not the draft checkpoint's own quantization, {stored}; "
            "the engine quantizes no draft at load, so omit it or pass unquant",
        )
    verify_checkpoint(draft, {"chips": tensor}, "speculative_draft_model_path")
