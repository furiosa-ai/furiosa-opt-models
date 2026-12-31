"""What the plugin serves of SGLang's options whatever model it runs, and the requirement each
refusal names.

- A `Contract` table states which values of an option the plugin serves; `refuse` applies one to any
  object that holds the options.
- `refuse_unserved` applies those of the whole server; each model kind has its own beside it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from operator import not_
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, Self

from furiosa_opt_sglang import Refused

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs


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
        return cls(option, cls.one_of(value), f"requires {option}={value}")

    @classmethod
    def off(cls, option: str, requirement: str | None = None) -> Self:
        """A feature the plugin does not serve: any false, empty or missing value leaves it off."""
        return cls(option, not_, requirement or f"does not support {option}")

    @classmethod
    def absent(cls, option: str, requirement: str | None = None) -> Self:
        """An option refused whenever it is given, even empty."""
        return cls(option, cls.one_of(None), requirement or f"does not support {option}")

    @staticmethod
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

# The checkpoint format of FP8 activations quantized per token, under which each request keeps its
# own cache.
PER_TOKEN: Final = "naive-quantized"

# The operator's choice of the options the platform pins or the engine replaces; SGLang's own
# defaults for them stand.
REQUESTED: Final = (
    Contract("dtype", Contract.one_of("auto", "bfloat16"), "requires bfloat16 weights"),
    Contract(
        "load_format", Contract.one_of("auto", "safetensors"), "loads safetensors checkpoints"
    ),
    Contract(
        "device", Contract.one_of(None, "cpu"), "keeps framework tensors on the host; omit --device"
    ),
    *(
        Contract(
            option,
            Contract.one_of(None, "torch_native"),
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
    Contract.equal("disaggregation_mode", "null"),
    Contract.equal("startup_weight_load_mode", "serial"),
    Contract(
        "kv_cache_dtype",
        Contract.one_of(*CACHE_DTYPES),
        "names the engine a cache dtype only for --kv-cache-dtype auto, bf16, bfloat16, fp8 or "
        + "fp8_e4m3",
    ),
)


def refuse_unserved(server_args: ServerArgs) -> None:
    """Refuse the first server option the plugin serves for no model."""
    # SGLang snapshots the options as the operator passed them before it resolves any.
    refuse(REQUESTED, SimpleNamespace(**server_args._raw_input))
    refuse(SERVED, server_args)
