"""The options a decoder serves and loads with.

- `refuse_unserved` applies the contracts of adapters, speculative decoding and cache offloading.
- `verify` selects the engine root of the checkpoint from its config alone, so that a refusal
  reaches the user before the engine core starts or a weight is downloaded.
- `options` builds the keyword options that `root` opens the checkpoint with.
- `fill` sets the options a server's command line leaves at vLLM's defaults: its limits, the
  plugin's scheduling options for its side of a prefill/decode split, and the host and disk tiers
  its cache offloads to.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Required, TypeAlias, TypedDict, TypeVar

from vllm import envs

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, refusing
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.config import CACHE_DTYPES, refuse
from furiosa_opt_vllm.decoder.config.drafting import DRAFT_MODEL, SPECULATION
from furiosa_opt_vllm.decoder.config.lora import LORA
from furiosa_opt_vllm.decoder.config.offloading import (
    CONNECTOR,
    CONNECTOR_MODULE,
    CONNECTORS,
    OFFLOADING,
    TRANSFER,
    Preset,
    offloadable,
    preset,
    tier,
)
from furiosa_opt_vllm.decoder.config.online import quantization

if TYPE_CHECKING:
    from vllm.config import ParallelConfig, VllmConfig

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]

# The rows a prefill server asks of a decoder's calls, where the engine lists one that holds them.
PREFILL_ROWS: Final = 16384
# The positions between prefix checkpoints a server keeps, where vLLM's default keeps none.
RETENTION: Final = 1024
# The plugin options a server takes where its `additional_config["furiosa"]` sets none.
SECTION: Final[Mapping[str, object]] = {"eviction": "resume", "collect": "young"}
# The scheduling options each side of a prefill/decode split takes beside them.
ROLES: Final[Mapping[Preset | None, Mapping[str, object]]] = {
    Preset.PREFILL: {"cap": "always"},
    Preset.DECODE: {
        "floor": 0,
        "holder": 2,
        "replace": 2,
        "tails": True,
        "burst": {"active": 2, "period": 9, "waiting": 48},
    },
    None: {},
}
# The step inputs, requests and device memory share a server takes in place of vLLM's defaults.
BATCHED: Final = 4096
SEQUENCES: Final = 2000
UTILIZATION: Final = 0.955


def refuse_unserved(config: VllmConfig) -> None:
    """Refuse the first option of a decoder, its adapters, drafts or cache the plugin does not
    serve."""
    if config.lora_config is not None:
        refuse(LORA, config.lora_config)
    if (speculation := config.speculative_config) is not None:
        refuse(SPECULATION, speculation)
        if speculation.method == "draft_model":
            refuse(DRAFT_MODEL, speculation)
    refuse(CONNECTORS, config)
    if (transfer := config.kv_transfer_config) is not None:
        refuse(TRANSFER, transfer)
        refuse(OFFLOADING, config)


def verify(config: VllmConfig) -> Root[engine.host.Storage]:
    """The root that serves the checkpoint of `config`, refused unless the engine loads it, and with
    LoRA settings past its limits: a rank above theirs, or more adapters in a batch than a call
    runs."""
    loads = options(config)
    source = Source.of(config.model_config, config.load_config.download_dir)
    with refusing("model"):
        model = root(source.config(), loads)
    lora, limits = config.lora_config, model.spec.adapters
    if lora is None:
        return model
    assert limits is not None, "options for LoRA select a model that runs adapters"
    if lora.max_lora_rank > limits.rank:
        raise Refused("max_lora_rank", f"supports max_lora_rank up to {limits.rank}")
    if lora.max_loras > limits.slots:
        raise Refused("max_loras", f"supports max_loras up to {limits.slots}")
    return model


def options(config: VllmConfig) -> Options:
    """Keyword options of the engine's decoder roots from `config`: chips, cache dtype, batch
    invariance, the base architecture when vLLM pools the hidden rows of a causal model, LoRA
    adapters, and the quantization vLLM asks of a BF16 checkpoint."""
    from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES
    from vllm.model_executor.models import ModelRegistry

    model = config.model_config
    loads = shared(config.parallel_config, CACHE_DTYPES[config.cache_config.cache_dtype])
    if model.convert_type == "embed" and not ModelRegistry.is_pooling_model(
        model.architectures, model
    ):
        base = MODEL_MAPPING_NAMES.get(model.hf_text_config.model_type)
        if base is None:
            raise Refused(
                "convert", f"finds no base model of {model.hf_text_config.model_type} to embed"
            )
        loads["architecture"] = base
    loads["adapters"] = config.lora_config is not None
    loads["quantization"] = quantization(model)
    if preset(config) is Preset.PREFILL:
        loads["rows"] = PREFILL_ROWS
    return loads


def root(stored: engine.Checkpoint, options: Options) -> Root[engine.host.Storage]:
    """The engine root that serves `stored` under `options`, reading no weight: its causal model,
    whose calls return greedy tokens, its base model, which returns hidden rows, or its sequence
    classifier; when no root holds `options["rows"]`, the widest one below it is picked, and a
    checkpoint none serves is refused with the first root's reason."""

    def open_with(loads: Options) -> Root[engine.host.Storage]:
        refusals: list[NotImplementedError] = []
        for candidate in (engine.CausalLM, engine.Decoder, engine.Classifier):
            try:
                return candidate(stored, **loads)
            except NotImplementedError as error:
                refusals.append(error)
        raise refusals[0]

    try:
        return open_with(options)
    except NotImplementedError:
        if "rows" not in options:
            raise
    asked = options["rows"]
    any_rows = options.copy()
    del any_rows["rows"]
    best = open_with(any_rows)
    while best.spec.rows < asked:
        try:
            wider = open_with({**any_rows, "rows": best.spec.rows + 1})
        except NotImplementedError:
            break
        if wider.spec.rows <= best.spec.rows:
            break
        best = wider
    return best


def fill(config: VllmConfig) -> None:
    """Fill the options a server of a paged cache leaves unset, for its side of a prefill/decode
    split or, without one, for a hybrid cache: vLLM's batch and memory defaults, prefix retention,
    the plugin's options, and the host and shared disk tiers its cache offloads to."""
    from vllm.config import KVTransferConfig

    cache, model = config.cache_config, config.model_config
    role = preset(config)
    if not model or not offloadable(model) or (role is None and not model.is_hybrid):
        return
    fill_limits(config)
    if (
        cache.enable_prefix_caching
        and cache.prefix_cache_retention_interval == 0
        and role is not Preset.DECODE
    ):
        cache.prefix_cache_retention_interval = RETENTION
    additional = config.additional_config
    if isinstance(additional, dict):
        section = additional.setdefault("furiosa", {})
        if isinstance(section, dict):
            for key, value in {**SECTION, **ROLES[role]}.items():
                section.setdefault(key, value)
    parallel, transfer = config.parallel_config, config.kv_transfer_config
    if transfer is None:
        # A tier no option asked for stays off where the platform would refuse it.
        if (
            not cache.enable_prefix_caching
            or config.is_mm_encoder_only
            or model.enable_sleep_mode
            or parallel.data_parallel_size > 1
        ):
            return
        transfer = KVTransferConfig(
            kv_connector=CONNECTOR,
            kv_connector_module_path=CONNECTOR_MODULE,
            kv_role="kv_both",
        )
    if transfer.kv_connector != CONNECTOR:
        return
    extra = transfer.kv_connector_extra_config
    if role is not None and "secondary_tiers" not in extra:
        # The prefill and decode servers of one model, host and user meet in vLLM's cache directory.
        name = hashlib.sha256(f"{model.model}@{model.revision}".encode()).hexdigest()[:16]
        root = Path(envs.VLLM_CACHE_ROOT) / "furiosa" / "kv" / name
        root.mkdir(parents=True, exist_ok=True)
        extra["secondary_tiers"] = [{"type": "fs", "root_dir": str(root), "shared": True}]
    if "cpu_bytes_to_use" not in extra and (size := tier(parallel.tensor_parallel_size)) > 0:
        extra["cpu_bytes_to_use"] = size
        config.kv_transfer_config = transfer


def fill_limits(config: VllmConfig) -> None:
    """Replace each limit that still holds vLLM's own default by the plugin's. A count of step
    inputs vLLM derives from the command line's other settings (chunked prefill off, or few
    sequences of a short context) is kept."""
    from vllm.config import SchedulerConfig
    from vllm.engine.arg_utils import EngineArgs

    scheduler, cache = config.scheduler_config, config.cache_config
    batched, sequences = EngineArgs.get_batch_defaults(config.parallel_config.world_size)
    scale = 2 if config.performance_mode == "throughput" else 1
    target = PREFILL_ROWS if preset(config) is Preset.PREFILL else BATCHED
    changes: dict[str, int] = {}
    if scheduler.max_num_batched_tokens < target and scheduler.max_num_batched_tokens in {
        scale * count
        for count in (*batched.values(), SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS)
    }:
        changes["max_num_batched_tokens"] = target
    if scheduler.max_num_seqs in {
        scale * count for count in (*sequences.values(), SchedulerConfig.DEFAULT_MAX_NUM_SEQS)
    }:
        # A decoding request takes one row, so a wider step holds a request for each of its rows.
        changes["max_num_seqs"] = max(SEQUENCES, scheduler.max_num_scheduled_tokens or 0)
    if config.kv_transfer_config is not None:
        chips = config.parallel_config.world_size
        role = preset(config)
        step_tokens = (
            changes.get("max_num_batched_tokens")
            or scheduler.max_num_scheduled_tokens
            or scheduler.max_num_batched_tokens
        )
        wide_prefill = role is Preset.PREFILL and step_tokens >= 4096 * chips
        if scheduler.max_num_inflight_kv_loads is None:
            changes["max_num_inflight_kv_loads"] = (32 if wide_prefill else 16) * chips
        if scheduler.max_async_kv_loads_per_step is None:
            changes["max_async_kv_loads_per_step"] = (
                16 if wide_prefill else 8 if role is Preset.PREFILL else 4
            ) * chips
    if changes:
        # A new config derives the fields vLLM sets from these, as the command line's would.
        config.scheduler_config = replace(
            scheduler,
            **changes,
            max_model_len=config.model_config.max_model_len,
            is_encoder_decoder=config.model_config.is_encoder_decoder,
        )
    if cache.gpu_memory_utilization is None:
        cache.gpu_memory_utilization = UTILIZATION


def fit_context(config: VllmConfig, window: int) -> None:
    """Bound derived context length by `window` when unset/-1; refuse explicit overrides past it."""
    model = config.model_config
    if model.max_model_len <= window:
        return
    if model.original_max_model_len not in (None, -1):
        raise Refused("max_model_len", f"requires max_model_len at most {window}")
    model.max_model_len = window
    _ = config.scheduler_config.verify_max_model_len(window)


def shared(parallel: ParallelConfig, cache_dtype: str | None) -> Options:
    """The keyword options a target and a draft model both load with."""
    return {
        "chips": parallel.tensor_parallel_size,
        "kv_cache": cache_dtype,
        "batch_invariant": bool(envs.VLLM_BATCH_INVARIANT),
    }


class Options(TypedDict, total=False):
    """Keyword options of the engine's decoder roots."""

    chips: Required[int]
    kv_cache: str | None
    architecture: str
    batch_invariant: bool
    quantization: engine.Quantization | None
    adapters: bool
    # The rows a call should hold, a preference that a decoder of fewer still serves without.
    rows: int
