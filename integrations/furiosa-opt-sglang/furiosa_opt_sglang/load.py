"""Translate framework load options into engine load options.

- `options` is the engine's options of the load of SGLang's checkpoint, which the platform checks
  at startup and the scheduler loads with, so the engine alone decides which chips, cache dtypes
  and models load.
- `declared` refuses a quantization SGLang reads from where the engine does not.
- `draft` refuses at startup, from its config alone, a STANDALONE draft the engine does not load
  as SGLang asks.
- `bind` loads the checkpoint onto a scheduler's chips.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pydantic import JsonValue, TypeAdapter

from furiosa_opt_sglang.platform import CACHE_DTYPES, CacheDtype, Refused

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from transformers import PretrainedConfig

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.generation.model import Model
    from furiosa_opt_sglang.platform import Standalone


def options(
    model_config: ModelConfig, tensor: int, dtype: CacheDtype, *, deterministic: bool
) -> engine.LoadOptions:
    """The engine's options of the load of `model_config`'s checkpoint: on `tensor` chips, with the
    cache dtype SGLang spells `dtype`, batch invariant under deterministic inference, as its base
    model when SGLang pools the hidden rows of a causal checkpoint."""
    from sglang.srt.configs.model_config import is_generation_model
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

    import furiosa_opt_engine as engine

    hf_config = cast("PretrainedConfig", model_config.hf_config)
    loads = engine.LoadOptions().chips(tensor)
    if (cache_dtype := CACHE_DTYPES[dtype]) is not None:
        loads = loads.kv_cache(cache_dtype)
    if deterministic:
        loads = loads.batch_invariant()
    if not model_config.is_generation and is_generation_model(hf_config.architectures or []):
        # SGLang pools the hidden rows of a causal checkpoint's base model.
        base = MODEL_MAPPING_NAMES.get(hf_config.model_type)
        if base is None:
            raise ValueError(f"{hf_config.architectures} has no base model to embed with")
        loads = loads.architecture(base)
    return loads


def declared(config: Mapping[str, JsonValue], method: str | None) -> None:
    """Refuse a checkpoint SGLang loads with `method`, the quantization it resolved, from a
    declaration the engine does not read in `config`, the config the engine loads with: the engine
    reads only its top-level `quantization_config` and would load the checkpoint as BF16."""
    from sglang.srt.model_loader.checkpoint_quantization import resolve_checkpoint_quant_spec

    match resolve_checkpoint_quant_spec(config):
        case None if method is not None:
            raise NotImplementedError(
                f"SGLang loads it with {method} quantization, which its config.json does not "
                "declare for the engine to read"
            )
        case spec if spec is not None and spec.source != "quantization_config":
            raise NotImplementedError(
                f"declares {spec.declared_method} quantization in {spec.source}, "
                "which the engine does not read"
            )
        case _:
            pass


def draft(options: Standalone, tensor: int) -> None:
    """Refuse a STANDALONE draft from its config alone, before a weight downloads: a quantization
    the operator names that is not the draft checkpoint's own, which SGLang would apply at load,
    and a draft the engine does not load on `tensor` chips.

    Raises:
        Refused: The draft's quantization or the draft itself is refused.
    """
    from sglang.srt.model_loader.checkpoint_quantization import resolve_checkpoint_quant_spec

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.checkpoint import config_json, configured, quantization_file

    path, revision = options.speculative_draft_model_path, options.speculative_draft_model_revision
    config = config_json(path, revision)
    # `unquant` asks for the stored weights; unset inherits the target's --quantization, which
    # the platform leaves unset.
    if (method := options.speculative_draft_model_quantization) not in (None, "unquant"):
        spec = resolve_checkpoint_quant_spec(config)
        stored = "BF16" if spec is None else spec.declared_method
        if stored != method:
            raise Refused(
                "speculative_draft_model_quantization",
                f"{method} is not the draft checkpoint's own quantization, {stored}; "
                "the engine quantizes no draft at load, so omit it or pass unquant",
            )
    try:
        # SGLang reads a draft's hf_quant_config.json as ModelOpt's.
        declared(config, "modelopt" if quantization_file(path, revision) else None)
        engine.LoadOptions().chips(tensor).parse(configured(config))
    except (NotImplementedError, ValueError) as error:
        raise Refused("speculative_draft_model_path", str(error)) from None


def bind(model_config: ModelConfig, first: int) -> Model:
    """The checkpoint of `model_config` on the chips from SGLang's device index `first`, with the
    options the platform checked at startup: its causal model to generate with, or its base model
    when SGLang pools hidden rows."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec, get_model, get_parallel

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.checkpoint import checkout, text
    from furiosa_opt_sglang.decoder import PES, Decoder, Location

    settings, features = get_model(), get_exec().features
    # SGLang's namespace bags and model overrides do not preserve their field types.
    revision = cast("str | None", settings.revision)
    # The platform admitted only cache dtypes it spells for the engine.
    dtype = cast("CacheDtype", settings.kv_cache_dtype)
    deterministic = cast("bool", get_exec().deterministic.enable_deterministic_inference)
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
    try:
        # SGLang's model config leaves the method it resolves for the checkpoint untyped.
        declared(config, cast("str | None", model_config.quantization))
        loads = options(model_config, tensor, dtype, deterministic=deterministic)
        loads.parse(checkpoint.mapped())
    except (NotImplementedError, ValueError) as error:
        raise Refused("model_path", str(error)) from None
    device = engine.Device(engine.Placement.visible(range(first, first + tensor), PES))
    # Only the memory saver releases the weights, so only it keeps the backup they resume from.
    backup = cast("bool", features.enable_memory_saver and features.enable_weights_cpu_backup)
    try:
        decoder = Decoder.load(checkpoint, loads, device, model_config.vocab_size, backup=backup)
    except NotImplementedError as error:
        raise Refused("model_path", str(error)) from None
    match decoder.model:
        case engine.Decoder(window=window) if model_config.context_len > window:
            raise Refused("context_length", f"requires context_length at most {window}")
        case engine.Decoder(output=engine.decoder.Output.HIDDEN) if model_config.is_generation:
            raise ValueError("the checkpoint has no output head")
        case engine.Decoder(output=engine.decoder.Output.TOKENS) if not model_config.is_generation:
            raise NotImplementedError(
                "SGLang pools hidden rows, which the calls of a causal model do not return"
            )
        case _:
            return text(decoder)
