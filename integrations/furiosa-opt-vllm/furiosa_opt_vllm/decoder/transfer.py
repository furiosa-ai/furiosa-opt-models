"""KV offloading as vLLM configures it: the transfer config that selects the plugin's connector, and
what the plugin asks of it."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

from vllm import envs

from furiosa_opt_vllm.decoder.contracts import Contract, refuse

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, ModelConfig, VllmConfig

# The KV connector `--kv-offloading-size` selects, by the class and module vLLM's factory loads.
CONNECTOR: Final = "RNGDOffloadingConnector"
CONNECTOR_MODULE: Final = "furiosa_opt_vllm.decoder.offload"


def offloading_transfer(config: VllmConfig) -> KVTransferConfig | None:
    """The transfer config `--kv-offloading-size` asks for, as vLLM derives one for its own
    connector but naming `CONNECTOR`, or none without that size or for another connector."""
    from vllm.config import KVTransferConfig

    size = config.cache_config.kv_offloading_size
    backend = config.cache_config.kv_offloading_backend
    if size is None or backend != "native" or envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
        return None
    transfer = config.kv_transfer_config or KVTransferConfig()
    return replace(
        transfer,
        kv_connector=CONNECTOR,
        kv_connector_module_path=CONNECTOR_MODULE,
        kv_role="kv_both",
        kv_connector_extra_config={
            **transfer.kv_connector_extra_config,
            "cpu_bytes_to_use": size * (1 << 30),
        },
    )


def holds_paged_cache(model: ModelConfig | None) -> bool:
    """Whether the engine holds `model`'s whole cache: a generating decoder's paged attention, with
    no recurrent state or encoder memory."""
    return model is None or (
        model.runner_type == "generate" and not (model.has_inner_state or model.is_encoder_decoder)
    )


SELECTION: Final[tuple[Contract[VllmConfig], ...]] = (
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
        lambda c: not (t := c.kv_transfer_config) or t.kv_connector != "OffloadingConnector",
        f"offloads through {CONNECTOR}, which --kv-offloading-size selects: vLLM's "
        + "OffloadingConnector copies through CUDA streams",
    ),
    Contract(
        "kv_transfer_config",
        lambda c: (
            not (t := c.kv_transfer_config)
            or (t.kv_connector, t.kv_connector_module_path) == (CONNECTOR, CONNECTOR_MODULE)
        ),
        f"serves no KV connector but {CONNECTOR}, which --kv-offloading-size selects",
    ),
)

# What offloading through `CONNECTOR` asks of its transfer config, whose `kv_connector_extra_config`
# keys are read as vLLM's offloading reads them.
TRANSFER: Final[tuple[Contract[KVTransferConfig], ...]] = (
    Contract(
        "kv_connector_extra_config",
        lambda t: (
            t.kv_connector_extra_config.get("spec_name", "CPUOffloadingSpec") == "CPUOffloadingSpec"
            and "spec_module_path" not in t.kv_connector_extra_config
        ),
        "keeps offloaded blocks in host memory by vLLM's CPUOffloadingSpec, so it takes no other "
        + "spec_name or spec_module_path",
    ),
    Contract(
        "kv_connector_extra_config",
        lambda t: not t.kv_connector_extra_config.get("canonical_layout"),
        "keeps offloaded blocks in the device's order, so it takes no canonical_layout",
    ),
    # A failed copy poisons the blocks and host rows it touched, so no request reruns on them.
    Contract(
        "kv_load_failure_policy",
        lambda t: t.kv_load_failure_policy == "fail",
        "stops the engine when an offloaded block fails to copy: kv_load_failure_policy=fail",
    ),
)

OFFLOADING: Final[tuple[Contract[VllmConfig], ...]] = (
    # vLLM's offloading scheduler ends a job once each of its ranks' workers reports it, and one
    # worker drives every chip of the replica.
    *(
        Contract(
            option,
            lambda c, option=option: getattr(c.parallel_config, option) == 1,
            f"offloads at {option}=1: vLLM awaits each rank; one worker drives all chips",
        )
        for option in ("tensor_parallel_size", "pipeline_parallel_size")
    ),
    # The worker joins vLLM's process groups as rank 0 of 1, which data parallelism renumbers.
    Contract(
        "data_parallel_size",
        lambda c: c.parallel_config.data_parallel_size == 1,
        "offloads at data_parallel_size=1: vLLM ranks each replica's worker among all replicas",
    ),
    Contract(
        "kv_offloading_size",
        lambda c: holds_paged_cache(c.model_config),
        "offloads the attention cache of a decoder, not recurrent state or encoder memory",
    ),
    Contract(
        "kv_offloading_size",
        lambda c: not c.is_mm_encoder_only,
        "offloads the attention cache of a decoder, which an encoder-only instance does not run",
    ),
    # Sleep mode frees the cache storage and allocates new storage on waking, while the host tier
    # keeps copying the storage it was built over.
    Contract(
        "enable_sleep_mode",
        lambda c: not (c.model_config and c.model_config.enable_sleep_mode),
        "offloads the KV cache without sleep mode, which frees the cache its host tier copies",
    ),
)


def refuse_unserved(config: VllmConfig) -> None:
    """Refuse a KV connector of `config` but the plugin's, or offloading it cannot do."""
    refuse(SELECTION, config)
    if (transfer := config.kv_transfer_config) is not None:
        refuse(TRANSFER, transfer)
        refuse(OFFLOADING, config)
