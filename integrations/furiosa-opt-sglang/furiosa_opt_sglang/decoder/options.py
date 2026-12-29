"""How a decoder loads: the engine root that serves a checkpoint and its keyword options.

- `root` picks the engine root whose calls return what SGLang reads, and `options` builds its
  keyword options from SGLang's checkpoint, which the platform checks at startup and the scheduler
  loads with, so the engine alone decides which chips, cache dtypes and models load.
- `load` loads the target in the scheduler's process, from SGLang's runtime settings.
- `verify_checkpoint` refuses at startup, from its config alone, a target or draft checkpoint the
  engine does not load as SGLang reads it; `verify_draft` also the operator's quantization of a
  draft.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, TypedDict

from furiosa_opt_sglang import Refused, refusing
from furiosa_opt_sglang.decoder.contracts import CacheDtype

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from transformers import PretrainedConfig

    import furiosa_opt_models as engine
    from furiosa_opt_sglang.decoder.contracts import Standalone
    from furiosa_opt_sglang.decoder.model import Decoder

# SGLang's spellings of a `--kv-cache-dtype` of one element type, under the engine's dtype name;
# `auto` keeps the engine's. Whether a model caches in that dtype is the engine's to decide.
CACHE_DTYPES: Final[Mapping[CacheDtype, str | None]] = {
    "auto": None,
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp8": "float8_e4m3fn",
    "fp8_e4m3": "float8_e4m3fn",
}


class Options(TypedDict, total=False):
    """Keyword options of a decoder root."""

    chips: int
    kv_cache: str | None
    architecture: str
    batch_invariant: bool


def sequence_classifier(model_config: ModelConfig) -> bool:
    """Whether the checkpoint declares a sequence-classification architecture."""
    architectures: list[str] = model_config.hf_config.architectures or []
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


def load(model_config: ModelConfig, first: int) -> Decoder:
    """The checkpoint of `model_config` on the chips from SGLang's device index `first`, with the
    options the platform checked at startup."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec, get_model, get_parallel, get_spec

    import furiosa_opt_models as engine
    from furiosa_opt_sglang import checkpoint
    from furiosa_opt_sglang.decoder.model import Decoder

    settings, execution = get_model(), get_exec()
    if envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.get() is not None:
        raise Refused("SGLANG_EMBEDDINGS_SPARSE_HEAD", "serves no sparse embedding head")
    # The operator's options keep the tensor degree the platform resolved to one scheduler.
    tensor = get_parallel().tp_size
    location = checkpoint.located(model_config)
    loads = options(
        model_config,
        tensor,
        settings.kv_cache_dtype,
        # Verifying drafts takes an ordinary step's tiling only from a batch-invariant load.
        deterministic=execution.deterministic.enable_deterministic_inference
        or get_spec().speculative_algorithm is not None,
        quantization=settings.quantization,
    )
    with refusing("model_path"):
        model = root(model_config)(location.mapped(), **loads)
    window = model.spec.window
    if model_config.context_len > window:
        raise Refused("context_length", f"requires context_length at most {window}")
    if model.spec.num_labels is not None and model_config.is_generation:
        raise NotImplementedError("a sequence score head requires SGLang's embedding runner")
    device = engine.Device(
        engine.Placement.visible(range(first, first + tensor), range(engine.Placement.PE_COUNT))
    )
    # Only the memory saver releases the weights, so only it keeps the copy they wake from.
    features = execution.features
    staged = features.enable_memory_saver and features.enable_weights_cpu_backup
    with refusing("model_path"):
        return Decoder.load(
            model, location, device, model_config.vocab_size, options=loads, staged=staged
        )


def verify_checkpoint(model_config: ModelConfig, loads: Options, option: str) -> None:
    """Refuse under `option` the checkpoint of `model_config` if the engine cannot construct its
    decoder with `loads`, or would load as BF16 what SGLang found quantized. The config alone
    decides, so a refused checkpoint downloads no weight."""
    from furiosa_opt_sglang.checkpoint import configured

    with refusing(option):
        _ = root(model_config)(configured(model_config), **loads)
    method = model_config.quantization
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
    stored: str = draft.quantization or "BF16"
    # SGLang resolves `unquant` to none, and `modelopt` to a method of that family.
    method = options.speculative_draft_model_quantization
    if method not in (None, stored, stored.partition("_")[0]):
        raise Refused(
            "speculative_draft_model_quantization",
            f"{method} is not the draft checkpoint's own quantization, {stored}; "
            "the engine quantizes no draft at load, so omit it or pass unquant",
        )
    verify_checkpoint(draft, {"chips": tensor}, "speculative_draft_model_path")
