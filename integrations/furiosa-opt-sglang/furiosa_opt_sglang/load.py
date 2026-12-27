"""Translate framework load options into engine decoder options.

- `options` builds the keyword options for constructing a stateless `engine.Decoder` from SGLang's
  checkpoint, which the platform checks at startup and the scheduler loads with, so the engine
  alone decides which chips, cache dtypes and models load.
- `verify_checkpoint` refuses at startup, from its config alone, a target or draft checkpoint the
  engine does not load as SGLang reads it; `verify_draft` also the operator's quantization of a
  draft.
- `bind` loads the checkpoint onto a scheduler's chips.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

from pydantic import JsonValue, TypeAdapter

from furiosa_opt_sglang.platform import CACHE_DTYPES, CacheDtype, Refused


def is_sequence_classifier(architectures: list[str]) -> bool:
    """Whether the checkpoint declares a sequence-classification architecture."""
    return any(name.endswith("ForSequenceClassification") for name in architectures)


if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from transformers import PretrainedConfig

    from furiosa_opt_sglang.generation.model import Model
    from furiosa_opt_sglang.platform import Standalone


class Options(TypedDict, total=False):
    """Keyword options for constructing a stateless `engine.Decoder`."""

    chips: int
    kv_cache: str
    architecture: str
    batch_invariant: bool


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
    loads: Options = {"chips": tensor}
    if "Qwen3TTSForConditionalGeneration" in (hf_config.architectures or []):
        loads["architecture"] = "Qwen3TTSTalkerForConditionalGeneration"
    if (cache_dtype := CACHE_DTYPES[dtype]) is not None:
        loads["kv_cache"] = cache_dtype
    if deterministic:
        loads["batch_invariant"] = True
    if hf_config.to_dict().get("classifier_from_token"):
        # SGLang has no vocabulary-classifier contract, so any checkpoint would ignore the tokens.
        # The options are built outside the platform's model_path refusal, so refuse here.
        raise Refused(
            "model_path", "the Furiosa SGLang adapter does not expose classifier_from_token scores"
        )
    architectures = hf_config.architectures or []
    # The engine loads a sequence classifier's own architecture, which has a score head or is
    # refused; SGLang counts only some of them out of generation, and the base model of the others
    # would return hidden rows.
    score_head = is_sequence_classifier(architectures)
    if not model_config.is_generation and is_generation_model(architectures) and not score_head:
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
    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.checkpoint import configured

    overrides = cast("dict[str, JsonValue]", model_config.model_override_args)
    try:
        _ = engine.Decoder(
            configured(model_config.model_path, model_config.revision, overrides), **loads
        )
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


def bind(model_config: ModelConfig, first: int) -> Model:
    """The checkpoint of `model_config` on the chips from SGLang's device index `first`, with the
    options the platform checked at startup: its causal model to generate with, its base model for
    embeddings, or a sequence score head for classification."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec, get_model, get_parallel, get_spec

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.checkpoint import checkout, text
    from furiosa_opt_sglang.decoder import PES, Decoder, Location

    settings, features = get_model(), get_exec().features
    # SGLang's namespace bags and model overrides do not preserve their field types.
    revision = cast("str | None", settings.revision)
    hf_config = cast("PretrainedConfig", model_config.hf_config)
    # The platform admitted only cache dtypes it spells for the engine.
    dtype = cast("CacheDtype", settings.kv_cache_dtype)
    # Verifying drafts takes an ordinary step's tiling only from a batch-invariant load.
    deterministic = cast("bool", get_exec().deterministic.enable_deterministic_inference) or (
        get_spec().speculative_algorithm is not None
    )
    overrides = cast("dict[str, JsonValue]", model_config.model_override_args)
    # SGLang's environment accessor returns Any even for string options.
    if cast("str | None", envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.get()) is not None:
        raise Refused("SGLANG_EMBEDDINGS_SPARSE_HEAD", "serves no sparse embedding head")
    directory = checkout(cast("str", settings.model_path), revision)
    # The checkpoint config retains head geometry that SGLang rewrites for its own kernels.
    config = TypeAdapter(dict[str, JsonValue]).validate_json(
        (Path(directory) / "config.json").read_bytes()
    )
    config.update(overrides)
    checkpoint = Location(str(Path(directory).resolve()), config)
    # The operator's options keep the tensor degree the platform resolved to one scheduler.
    tensor = cast("int", get_parallel().tp_size)
    loads = options(
        model_config,
        tensor,
        dtype,
        deterministic=deterministic,
        quantization=cast("str | None", settings.quantization),
    )
    try:
        model = engine.Decoder(checkpoint.mapped(), **loads)
    except (NotImplementedError, ValueError) as error:
        raise Refused("model_path", str(error)) from None
    match model:
        case engine.Decoder(window=window) if model_config.context_len > window:
            raise Refused("context_length", f"requires context_length at most {window}")
        case engine.Decoder(output=engine.decoder.Output.HIDDEN) if model_config.is_generation:
            raise ValueError("the checkpoint has no output head")
        case engine.Decoder(output=engine.decoder.Output.TOKENS) if not model_config.is_generation:
            raise NotImplementedError(
                "SGLang pools hidden rows, which the calls of a causal model do not return"
            )
        case engine.Decoder(output=engine.decoder.Output.SCORES) if (
            model_config.is_generation
            and model.architecture != "Qwen3TTSTalkerForConditionalGeneration"
        ):
            raise NotImplementedError("a sequence score head requires SGLang's embedding runner")
        case _:
            pass
    device = engine.Device(engine.Placement.visible(range(first, first + tensor), PES))
    # Only the memory saver releases the weights, so only it keeps the backup they resume from.
    backup = cast("bool", features.enable_memory_saver and features.enable_weights_cpu_backup)
    try:
        architectures = cast("list[str]", hf_config.architectures or [])
        decoder = Decoder.load(
            model,
            checkpoint,
            device,
            model_config.vocab_size,
            backup=backup,
            media="Qwen3ASRForConditionalGeneration" in architectures,
        )
    except NotImplementedError as error:
        raise Refused("model_path", str(error)) from None
    return text(decoder)
