"""The vLLM options the plugin serves, as tables of what each must hold and the requirement its
refusal names."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Generic, TypeVar

import torch
from vllm import envs

from furiosa_opt_vllm import Refused

if TYPE_CHECKING:
    from vllm.config import LoRAConfig, VllmConfig

Subject = TypeVar("Subject")

# vLLM's spellings of a `--kv-cache-dtype` of one element type, under the engine's dtype name;
# `auto` keeps the engine's. Whether a model caches in that dtype is the engine's to decide.
CACHE_DTYPES: Final[Mapping[str, str | None]] = {
    "auto": None,
    "bfloat16": "bfloat16",
    "fp8": "float8_e4m3fn",
    "fp8_e4m3": "float8_e4m3fn",
}

# The projections the engine adds an adapter's updates to, in BF16, and the packed projections
# vLLM names instead of some of them.
PROJECTIONS: Final = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
PACKED: Final[Mapping[str, tuple[str, ...]]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}


@dataclass(frozen=True, slots=True)
class Contract(Generic[Subject]):
    """An option the plugin serves only where `accepts` holds, and what a refusal says it does."""

    option: str
    accepts: Callable[[Subject], bool]
    requirement: str


def refuse(contracts: tuple[Contract[Subject], ...], subject: Subject, reason: str = "") -> None:
    """Refuse `subject` by the first of `contracts` it breaks, for `reason` past the requirement."""
    for contract in contracts:
        if not contract.accepts(subject):
            raise Refused(contract.option, contract.requirement + reason)


LORA: Final[tuple[Contract[LoRAConfig], ...]] = (
    Contract(
        "lora_target_modules",
        lambda c: (
            c.target_modules is None
            or {name for target in c.target_modules for name in PACKED.get(target, (target,))}
            >= PROJECTIONS
        ),
        "applies LoRA to every attention and MLP projection together",
    ),
    Contract(
        "lora_dtype",
        lambda c: c.lora_dtype in ("auto", "bfloat16", torch.bfloat16),
        "keeps LoRA weights in bfloat16",
    ),
    *(
        Contract(option, lambda c, option=option: not getattr(c, option), requirement)
        for option, requirement in (
            ("fully_sharded_loras", "shards no LoRA computation"),
            ("default_mm_loras", "applies no LoRA per modality"),
            (
                "enable_tower_connector_lora",
                "applies no LoRA to vision towers or connectors",
            ),
            ("enable_mixed_moe_lora_format", "applies no LoRA to experts"),
            ("enable_moe_shared_loras", "applies no LoRA to experts"),
        )
    ),
    Contract(
        "max_lora_cls_labels",
        lambda c: c.max_lora_cls_labels is None,
        "applies no LoRA to classification heads",
    ),
)

SERVED: Final[tuple[Contract[VllmConfig], ...]] = (
    Contract(
        "data_parallel_size",
        lambda c: (
            c.parallel_config.data_parallel_size == 1
            or not (c.model_config and c.model_config.is_moe)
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
        "enable_return_routed_experts",
        lambda c: not c.aux_output_config.enable_return_routed_experts,
        "returns no routed experts",
    ),
    # A consumer needs the checkpoint's language model, which the engine does not serve; of vLLM's
    # connectors, the example one saves a producer's host rows as they are.
    Contract(
        "ec_transfer_config",
        lambda c: (
            not (t := c.ec_transfer_config)
            or (t.is_encode_only and t.ec_connector == "ECExampleConnector")
        ),
        "serves an encoder cache connector only as an encoder-only ECExampleConnector producer",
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
            not (c.model_config and c.model_config.logits_processors) or not c.use_v2_model_runner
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
            or not (c.model_config and c.model_config.is_hybrid)
        ),
        "copies no cache blocks, so hybrid prefix caching takes no --prefix-match-unit",
    ),
)

# An encoder-only instance runs no decoder, which each of these configures.
ENCODER_ONLY: Final[tuple[Contract[VllmConfig], ...]] = (
    Contract("enable_lora", lambda c: c.lora_config is None, "applies LoRA only to a decoder"),
    Contract(
        "VLLM_BATCH_INVARIANT",
        lambda _: not envs.VLLM_BATCH_INVARIANT,
        "serves VLLM_BATCH_INVARIANT=1 only for a decoder",
    ),
    Contract(
        "speculative_config",
        lambda c: c.speculative_config is None,
        "runs speculative decoding only for a decoder",
    ),
    Contract(
        "cache_dtype",
        lambda c: c.cache_config.cache_dtype == "auto",
        "takes --kv-cache-dtype only for a decoder",
    ),
)


def refuse_unserved(config: VllmConfig) -> None:
    """Refuse the first option of `config` the plugin does not serve, KV offloading aside."""
    refuse(SERVED, config)
    if config.is_mm_encoder_only:
        refuse(ENCODER_ONLY, config, ", which an encoder-only instance does not run")
    if config.lora_config is not None:
        refuse(LORA, config.lora_config)
