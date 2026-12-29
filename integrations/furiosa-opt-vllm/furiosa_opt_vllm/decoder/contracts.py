"""The vLLM options the plugin serves, each with the requirement the platform's refusal names.

- `Section` is the plugin's part of vLLM's `additional_config`: the options under its `furiosa` key.
- `CONTRACTS` checks one option each, after `offload` makes `--kv-offloading-size` select the
  plugin's KV connector, `CONNECTOR`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, ClassVar, Final

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError
from vllm import envs

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, LoRAConfig, ModelConfig, VllmConfig

# A chip or PE index, which no bool or float stands for.
Index = Annotated[int, Field(strict=True, ge=0)]


class Placement(BaseModel):
    """Physical chips, in rank order, and the half-open range `pes` of the PEs used on each."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chips: tuple[Index, ...]
    pes: tuple[Index, Index]

    @model_validator(mode="after")
    def placed(self) -> Placement:
        """The engine's placement decides which chips and PEs place a model."""
        try:
            _ = self.engine()
        except (ValueError, OverflowError) as error:
            raise PydanticCustomError("placement", str(error)) from None
        return self

    def engine(self) -> engine.Placement:
        """These chips and PEs as the engine's placement."""
        return engine.Placement(list(self.chips), range(*self.pes))


class Section(BaseModel):
    """The plugin's options, each at its default unless `additional_config["furiosa"]` sets it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    # Where the draft model loads; by default on the target's chips.
    draft_placement: Placement | None = None

    @classmethod
    def parse(cls, config: VllmConfig) -> Section:
        """The section of `config`'s `additional_config`, at its defaults without a `furiosa`
        key."""
        return Config.model_validate(config.additional_config).furiosa


class Config(BaseModel):
    """vLLM's `additional_config`, of which the plugin reads only the `furiosa` key."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    furiosa: Section = Section()


# vLLM's spellings of a `--kv-cache-dtype` of one element type, under the engine's dtype name;
# `auto` keeps the engine's. Whether a model caches in that dtype is the engine's to decide.
CACHE_DTYPES: Final[Mapping[str, str | None]] = MappingProxyType(
    {
        "auto": None,
        "bfloat16": "bfloat16",
        "fp8": "float8_e4m3fn",
        "fp8_e4m3": "float8_e4m3fn",
    }
)


# The KV connector `--kv-offloading-size` selects, by the class and module vLLM's factory loads.
CONNECTOR: Final = "RNGDOffloadingConnector"
CONNECTOR_MODULE: Final = "furiosa_opt_vllm.decoder.offload"


@dataclass(frozen=True, slots=True)
class Contract:
    option: str
    accepts: Callable[[VllmConfig], bool]
    requirement: str


def offload(config: VllmConfig) -> None:
    """Turn `--kv-offloading-size` into the transfer config vLLM derives from it for its own
    connector, naming `CONNECTOR` instead, and take the size: vLLM derives its config after the
    platform's check, from a size it still sees."""
    from vllm.config import KVTransferConfig

    cache = config.cache_config
    if (
        cache.kv_offloading_size is None
        or cache.kv_offloading_backend != "native"
        or envs.VLLM_USE_SIMPLE_KV_OFFLOAD
    ):
        return
    transfer = config.kv_transfer_config or KVTransferConfig()
    transfer.kv_connector = CONNECTOR
    transfer.kv_connector_module_path = CONNECTOR_MODULE
    transfer.kv_role = "kv_both"
    transfer.kv_connector_extra_config["cpu_bytes_to_use"] = cache.kv_offloading_size * (1 << 30)
    config.kv_transfer_config = transfer
    cache.kv_offloading_size = None


def offloading(config: VllmConfig) -> KVTransferConfig | None:
    """The transfer config of `config` when it offloads through `CONNECTOR`, or none without it."""
    transfer = config.kv_transfer_config
    return None if transfer is None or transfer.kv_connector != CONNECTOR else transfer


def engine_cache(model: ModelConfig | None) -> bool:
    """Whether the engine holds `model`'s cache: the paged attention cache of a generating decoder
    with no recurrent state or encoder memory."""
    return model is None or (
        model.runner_type == "generate" and not (model.has_inner_state or model.is_encoder_decoder)
    )


# The projections the engine adds an adapter's updates to, in BF16, and the packed projections
# vLLM names instead of some of them.
PROJECTIONS: Final = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)
PACKED: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"qkv_proj": ("q_proj", "k_proj", "v_proj"), "gate_up_proj": ("gate_proj", "up_proj")}
)

LORA: Final[tuple[tuple[str, Callable[[LoRAConfig], bool], str], ...]] = (
    (
        "lora_target_modules",
        lambda c: (
            c.target_modules is None
            or PROJECTIONS
            <= {name for target in c.target_modules for name in PACKED.get(target, (target,))}
        ),
        "applies LoRA to every attention and MLP projection together",
    ),
    (
        "lora_dtype",
        lambda c: c.lora_dtype in ("auto", "bfloat16", torch.bfloat16),
        "keeps LoRA weights in bfloat16",
    ),
    ("fully_sharded_loras", lambda c: not c.fully_sharded_loras, "shards no LoRA computation"),
    ("default_mm_loras", lambda c: not c.default_mm_loras, "applies no LoRA per modality"),
    (
        "enable_tower_connector_lora",
        lambda c: not c.enable_tower_connector_lora,
        "applies no LoRA to vision towers or connectors",
    ),
    (
        "enable_mixed_moe_lora_format",
        lambda c: not c.enable_mixed_moe_lora_format,
        "applies no LoRA to experts",
    ),
    (
        "enable_moe_shared_loras",
        lambda c: not c.enable_moe_shared_loras,
        "applies no LoRA to experts",
    ),
    (
        "max_lora_cls_labels",
        lambda c: c.max_lora_cls_labels is None,
        "applies no LoRA to classification heads",
    ),
)


# What offloading through `CONNECTOR` asks of the config and its transfer config, whose
# `kv_connector_extra_config` keys are read as vLLM's offloading reads them.
OFFLOADING: Final[tuple[tuple[str, Callable[[VllmConfig, KVTransferConfig], bool], str], ...]] = (
    (
        "kv_connector_extra_config",
        lambda _, t: (
            t.kv_connector_extra_config.get("spec_name", "CPUOffloadingSpec") == "CPUOffloadingSpec"
            and "spec_module_path" not in t.kv_connector_extra_config
        ),
        "keeps offloaded blocks in host memory by vLLM's CPUOffloadingSpec, so it takes no other "
        "spec_name or spec_module_path",
    ),
    (
        "kv_connector_extra_config",
        lambda _, t: not t.kv_connector_extra_config.get("canonical_layout"),
        "keeps offloaded blocks in the device's order, so it takes no canonical_layout",
    ),
    # A failed copy poisons the blocks and host rows it touched, so no request reruns on them.
    (
        "kv_load_failure_policy",
        lambda _, t: t.kv_load_failure_policy == "fail",
        "stops the engine when an offloaded block fails to copy: kv_load_failure_policy=fail",
    ),
    # vLLM's offloading scheduler ends a job once each of its ranks' workers reports it, and one
    # worker drives every chip of the replica.
    (
        "tensor_parallel_size",
        lambda c, _: c.parallel_config.tensor_parallel_size == 1,
        "offloads at tensor_parallel_size=1: vLLM awaits each rank; one worker drives all chips",
    ),
    (
        "pipeline_parallel_size",
        lambda c, _: c.parallel_config.pipeline_parallel_size == 1,
        "offloads at pipeline_parallel_size=1: vLLM awaits each rank; one worker drives all chips",
    ),
    # The worker joins vLLM's process groups as rank 0 of 1, which data parallelism renumbers.
    (
        "data_parallel_size",
        lambda c, _: c.parallel_config.data_parallel_size == 1,
        "offloads at data_parallel_size=1: vLLM ranks each replica's worker among all replicas",
    ),
    (
        "kv_offloading_size",
        lambda c, _: engine_cache(c.model_config),
        "offloads the attention cache of a decoder, not recurrent state or encoder memory",
    ),
    (
        "kv_offloading_size",
        lambda c, _: not c.is_mm_encoder_only,
        "offloads the attention cache of a decoder, which an encoder-only instance does not run",
    ),
    # Sleep mode frees the cache storage and allocates new storage on waking, while the host tier
    # keeps copying the storage it was built over.
    (
        "enable_sleep_mode",
        lambda c, _: not (c.model_config and c.model_config.enable_sleep_mode),
        "offloads the KV cache without sleep mode, which frees the cache its host tier copies",
    ),
)


CONTRACTS: Final = (
    Contract(
        "data_parallel_size",
        lambda c: (
            c.parallel_config.data_parallel_size == 1
            or c.model_config is None
            or not c.model_config.is_moe
        ),
        "requires data_parallel_size=1 for a mixture-of-experts model",
    ),
    Contract(
        "data_parallel_backend",
        lambda c: c.parallel_config.data_parallel_backend == "mp",
        "requires data_parallel_backend=mp",
    ),
    Contract(
        "data_parallel_size",
        lambda c: c.parallel_config.data_parallel_size == 1 or c.speculative_config is None,
        "requires data_parallel_size=1 with speculative decoding",
    ),
    *(
        Contract(
            option,
            lambda c, option=option: getattr(c.parallel_config, option) == 1,
            f"requires {option}=1",
        )
        for option in (
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
            "nnodes",
        )
    ),
    Contract(
        "enable_expert_parallel",
        lambda c: not c.parallel_config.enable_expert_parallel,
        "serves no expert parallelism",
    ),
    Contract(
        "enable_lora",
        lambda c: not c.is_mm_encoder_only or c.lora_config is None,
        "applies LoRA only to a decoder, which an encoder-only instance does not run",
    ),
    *(
        Contract(
            option,
            lambda c, accepts=accepts: c.lora_config is None or accepts(c.lora_config),
            requirement,
        )
        for option, accepts, requirement in LORA
    ),
    Contract(
        "enable_return_routed_experts",
        lambda c: not c.aux_output_config.enable_return_routed_experts,
        "returns no routed experts",
    ),
    Contract(
        "kv_offloading_backend",
        lambda c: (
            c.cache_config.kv_offloading_size is None
            or c.cache_config.kv_offloading_backend == "native"
        ),
        "offloads the KV cache with kv_offloading_backend=native",
    ),
    Contract(
        "VLLM_USE_SIMPLE_KV_OFFLOAD",
        lambda c: c.cache_config.kv_offloading_size is None or not envs.VLLM_USE_SIMPLE_KV_OFFLOAD,
        f"offloads through {CONNECTOR}, so it serves no VLLM_USE_SIMPLE_KV_OFFLOAD=1",
    ),
    Contract(
        "kv_transfer_config",
        lambda c: (
            c.kv_transfer_config is None
            or c.kv_transfer_config.kv_connector != "OffloadingConnector"
        ),
        f"offloads through {CONNECTOR}, which --kv-offloading-size selects: vLLM's "
        + "OffloadingConnector copies through CUDA streams",
    ),
    Contract(
        "kv_transfer_config",
        lambda c: (
            c.kv_transfer_config is None
            or (
                c.kv_transfer_config.kv_connector == CONNECTOR
                and c.kv_transfer_config.kv_connector_module_path == CONNECTOR_MODULE
            )
        ),
        f"serves no KV connector but {CONNECTOR}, which --kv-offloading-size selects",
    ),
    *(
        Contract(
            option,
            lambda c, accepts=accepts: (t := offloading(c)) is None or accepts(c, t),
            requirement,
        )
        for option, accepts, requirement in OFFLOADING
    ),
    # A consumer needs the checkpoint's language model, which the engine does not serve; of vLLM's
    # connectors, the example one saves a producer's host rows as they are.
    Contract(
        "ec_transfer_config",
        lambda c: (
            c.ec_transfer_config is None
            or (
                c.ec_transfer_config.is_encode_only
                and c.ec_transfer_config.ec_connector == "ECExampleConnector"
            )
        ),
        "serves an encoder cache connector only as an encoder-only ECExampleConnector producer",
    ),
    Contract(
        "VLLM_BATCH_INVARIANT",
        lambda c: not c.is_mm_encoder_only or not envs.VLLM_BATCH_INVARIANT,
        "serves VLLM_BATCH_INVARIANT=1 only for a decoder, which an encoder-only instance does not "
        + "run",
    ),
    Contract(
        "speculative_config",
        lambda c: not c.is_mm_encoder_only or c.speculative_config is None,
        "runs speculative decoding only for a decoder, which an encoder-only instance does not run",
    ),
    Contract(
        "cpu_offload_gb",
        lambda c: c.offload_config.uva.cpu_offload_gb == 0,
        "keeps every weight on the device, so it takes no --cpu-offload-gb",
    ),
    Contract(
        "offload_group_size",
        lambda c: c.offload_config.prefetch.offload_group_size == 0,
        "keeps every weight on the device, so it takes no --offload-group-size",
    ),
    Contract(
        "load_format",
        lambda c: c.load_config.load_format == "auto",
        "finds the checkpoint's weight files itself, so it takes only --load-format auto",
    ),
    Contract(
        "dtype",
        lambda c: not c.model_config or c.model_config.dtype == torch.bfloat16,
        "uses bfloat16 activations",
    ),
    Contract(
        "cache_dtype",
        lambda c: not c.is_mm_encoder_only or c.cache_config.cache_dtype == "auto",
        "takes --kv-cache-dtype only for a decoder, which an encoder-only instance does not run",
    ),
    Contract(
        "cache_dtype",
        lambda c: c.cache_config.cache_dtype in CACHE_DTYPES,
        "names the engine a cache dtype only for --kv-cache-dtype auto, bfloat16, fp8 or fp8_e4m3",
    ),
    Contract(
        "kv_cache_dtype_skip_layers",
        lambda c: not c.cache_config.kv_cache_dtype_skip_layers,
        "does not support --kv-cache-dtype-skip-layers",
    ),
    # Under Model Runner V2 vLLM admits only V2's processors, which read per-request buffers that
    # vLLM allocates on a torch device; the runner's batch holds V1's on the host.
    Contract(
        "logits_processors",
        lambda c: (
            not c.model_config or not c.model_config.logits_processors or not c.use_v2_model_runner
        ),
        "serves custom logits processors only under VLLM_USE_V2_MODEL_RUNNER=0",
    ),
    # A hybrid prefix hit at a match unit finer than the block asks the runner to copy the block;
    # the block size is aligned only after this check, so every explicit unit is refused.
    Contract(
        "prefix_match_unit",
        lambda c: (
            c.cache_config.prefix_match_unit is None
            or c.cache_config.mamba_cache_mode != "align"
            or not c.model_config
            or not c.model_config.is_hybrid
        ),
        "copies no cache blocks, so hybrid prefix caching takes no --prefix-match-unit",
    ),
)
