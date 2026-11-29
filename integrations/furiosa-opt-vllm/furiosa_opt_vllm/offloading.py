"""Configuration and admission helpers for the vLLM host offloading adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final, Literal

from vllm import envs

from furiosa_opt_vllm.contracts import Contract

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, ModelConfig, VllmConfig


# The connector selected for vLLM's native host and filesystem offloading.
CONNECTOR: Final = "RNGDOffloadingConnector"
CONNECTOR_MODULE: Final = "furiosa_opt_vllm.offload"
MOONCAKE_STORE_CONNECTOR: Final = "FuriosaMooncakeStoreConnector"
MOONCAKE_STORE_CONNECTOR_MODULE: Final = "furiosa_opt_vllm.mooncake_store"


@dataclass(frozen=True, slots=True)
class Offloading:
    """The supported spec and load failure policy of one offload connector."""

    supported_spec: bool
    load_failure_policy: Literal["recompute", "fail"]

    @classmethod
    def of(cls, transfer: KVTransferConfig) -> Offloading:
        extra: Mapping[str, object] = transfer.kv_connector_extra_config
        secondary_tiers = bool(extra.get("secondary_tiers"))
        spec_name = extra.get("spec_name")
        if spec_name is None:
            spec_name = "TieringOffloadingSpec" if secondary_tiers else "CPUOffloadingSpec"
        spec_module = extra.get("spec_module_path")
        supported_spec = spec_module is None and (
            (spec_name == "CPUOffloadingSpec" and not secondary_tiers)
            or spec_name == "TieringOffloadingSpec"
        )
        return cls(
            supported_spec=supported_spec,
            load_failure_policy=transfer.kv_load_failure_policy,
        )


def connector_configs(transfer: KVTransferConfig | None) -> tuple[KVTransferConfig, ...]:
    """Return the leaf configs from vLLM's native MultiConnector tree."""
    if transfer is None:
        return ()
    if transfer.kv_connector != "MultiConnector" or transfer.kv_connector_module_path is not None:
        return (transfer,)

    from vllm.config import KVTransferConfig

    entries = transfer.kv_connector_extra_config.get("connectors", [])
    return tuple(
        child
        for entry in entries
        for child in connector_configs(
            KVTransferConfig(**{"engine_id": transfer.engine_id, **entry})
        )
    )


def offloadings(config: VllmConfig) -> tuple[Offloading, ...]:
    """The plugin's offloading settings among the native connector configs."""
    return tuple(
        Offloading.of(transfer)
        for transfer in connector_configs(config.kv_transfer_config)
        if transfer.kv_connector == CONNECTOR
        and transfer.kv_connector_module_path == CONNECTOR_MODULE
    )


def engine_cache(model: ModelConfig | None) -> bool:
    """Whether the engine holds a decoder's paged attention cache."""
    return model is None or (
        model.runner_type == "generate" and not (model.has_inner_state or model.is_encoder_decoder)
    )


def offloading_extra(extra: Mapping[str, object], bytes_to_use: int | float) -> dict[str, object]:
    """Return vLLM offloading options with the byte budget and stock tier inference."""
    options = dict(extra)
    options["cpu_bytes_to_use"] = bytes_to_use
    if options.get("spec_name") is None:
        if options.get("secondary_tiers"):
            options["spec_name"] = "TieringOffloadingSpec"
        else:
            options.pop("spec_name", None)
    return options


def offloading_budget(config: VllmConfig) -> int | float | None:
    """The native offloading byte budget selected by `--kv-offloading-size`, if enabled."""
    cache = config.cache_config
    if (
        cache.kv_offloading_size is None
        or cache.kv_offloading_backend != "native"
        or envs.VLLM_USE_SIMPLE_KV_OFFLOAD
    ):
        return None
    return cache.kv_offloading_size * (1 << 30)


def offload(config: VllmConfig) -> None:
    """Add or update local offloading and consume vLLM's native size option."""
    from vllm.config import KVTransferConfig

    cache = config.cache_config
    bytes_to_use = offloading_budget(config)
    if bytes_to_use is None:
        return
    transfer = config.kv_transfer_config

    offload_config = {
        "kv_connector": CONNECTOR,
        "kv_connector_module_path": CONNECTOR_MODULE,
        "kv_role": "kv_both",
        "kv_connector_extra_config": offloading_extra({}, bytes_to_use),
    }
    if transfer is None:
        config.kv_transfer_config = KVTransferConfig(**offload_config)
    elif transfer.kv_connector == "MultiConnector" and transfer.kv_connector_module_path is None:
        extra = dict(transfer.kv_connector_extra_config)
        entries = list(extra.get("connectors", []))
        offload_indices = [
            index
            for index, entry in enumerate(entries)
            if entry.get("kv_connector") == CONNECTOR
            and entry.get("kv_connector_module_path") == CONNECTOR_MODULE
        ]
        if len(offload_indices) > 1:
            raise ValueError(f"--kv-offloading-size can configure only one {CONNECTOR}")
        if offload_indices:
            index = offload_indices[0]
            entry = dict(entries[index])
            entry["kv_connector_extra_config"] = offloading_extra(
                entry.get("kv_connector_extra_config", {}), bytes_to_use
            )
            entries[index] = entry
        else:
            entries.append(offload_config)
        extra["connectors"] = entries
        transfer.kv_connector_extra_config = extra
    elif transfer.kv_connector == CONNECTOR and transfer.kv_connector_module_path in (
        None,
        CONNECTOR_MODULE,
    ):
        transfer.kv_connector_module_path = CONNECTOR_MODULE
        transfer.kv_role = "kv_both"
        transfer.kv_connector_extra_config = offloading_extra(
            transfer.kv_connector_extra_config, bytes_to_use
        )
    elif (
        transfer.kv_connector == MOONCAKE_STORE_CONNECTOR
        and transfer.kv_connector_module_path == MOONCAKE_STORE_CONNECTOR_MODULE
    ):
        # Keep the native Store first; vLLM loads from the first matching child and stores to all.
        store_config = asdict(transfer)
        # vLLM supplies the parent engine_id when it constructs each child config.
        store_config.pop("engine_id", None)
        config.kv_transfer_config = KVTransferConfig(
            engine_id=transfer.engine_id,
            kv_connector="MultiConnector",
            kv_role=transfer.kv_role,
            kv_connector_extra_config={"connectors": [store_config, offload_config]},
        )
    else:
        # Leave unsupported explicit connectors intact for startup admission to refuse.
        return
    cache.kv_offloading_size = None


def offloading_contracts(
    settings_for: Callable[[VllmConfig], tuple[Offloading, ...]],
) -> tuple[Contract, ...]:
    """Requirements for the offloading connectors selected from a transfer config."""
    return (
        Contract(
            "kv_offloading_backend",
            lambda config: (
                config.cache_config.kv_offloading_size is None
                or config.cache_config.kv_offloading_backend == "native"
            ),
            "offloads the KV cache with kv_offloading_backend=native",
        ),
        Contract(
            "VLLM_USE_SIMPLE_KV_OFFLOAD",
            lambda config: (
                config.cache_config.kv_offloading_size is None
                or not envs.VLLM_USE_SIMPLE_KV_OFFLOAD
            ),
            f"offloads through {CONNECTOR}, so it serves no VLLM_USE_SIMPLE_KV_OFFLOAD=1",
        ),
        Contract(
            "kv_connector_extra_config",
            lambda config: all(settings.supported_spec for settings in settings_for(config)),
            "uses vLLM's CPUOffloadingSpec for host offload or TieringOffloadingSpec when "
            + "secondary_tiers are configured",
        ),
        Contract(
            "kv_load_failure_policy",
            lambda config: all(
                settings.load_failure_policy == "fail" for settings in settings_for(config)
            ),
            "stops the engine when an offloaded block fails to copy: kv_load_failure_policy=fail",
        ),
        Contract(
            "pipeline_parallel_size",
            lambda config: (
                not settings_for(config) or config.parallel_config.pipeline_parallel_size == 1
            ),
            (
                "offloads at pipeline_parallel_size=1: vLLM awaits each rank; "
                "one worker drives all chips"
            ),
        ),
        Contract(
            "data_parallel_size",
            lambda config: (
                not settings_for(config) or config.parallel_config.data_parallel_size == 1
            ),
            "offloads at data_parallel_size=1: vLLM ranks each replica's worker among all replicas",
        ),
        Contract(
            "kv_offloading_size",
            lambda config: not settings_for(config) or engine_cache(config.model_config),
            "offloads the attention cache of a decoder, not recurrent state or encoder memory",
        ),
        Contract(
            "kv_offloading_size",
            lambda config: not settings_for(config) or not config.is_mm_encoder_only,
            (
                "offloads the attention cache of a decoder, which an encoder-only "
                "instance does not run"
            ),
        ),
        Contract(
            "enable_sleep_mode",
            lambda config: (
                not settings_for(config)
                or not (config.model_config and config.model_config.enable_sleep_mode)
            ),
            "offloads the KV cache without sleep mode, which frees the cache its host tier copies",
        ),
    )


def direct_connector_contracts() -> tuple[Contract, ...]:
    """The direct and native MultiConnector leaves implemented by the Furiosa worker."""

    def accepted_connector(config: VllmConfig) -> bool:
        transfers = connector_configs(config.kv_transfer_config)
        return all(
            (
                transfer.kv_connector == CONNECTOR
                and transfer.kv_connector_module_path == CONNECTOR_MODULE
            )
            or (
                transfer.kv_connector == MOONCAKE_STORE_CONNECTOR
                and transfer.kv_connector_module_path == MOONCAKE_STORE_CONNECTOR_MODULE
            )
            for transfer in transfers
        )

    def supported_connector_count(config: VllmConfig) -> bool:
        transfers = connector_configs(config.kv_transfer_config)
        if config.kv_transfer_config is not None and not transfers:
            return False
        return (
            sum(transfer.kv_connector == CONNECTOR for transfer in transfers) <= 1
            and sum(transfer.kv_connector == MOONCAKE_STORE_CONNECTOR for transfer in transfers)
            <= 1
        )

    return (
        Contract(
            "kv_transfer_config",
            lambda config: (
                config.kv_transfer_config is None
                or config.kv_transfer_config.kv_connector != "OffloadingConnector"
            ),
            f"offloads through {CONNECTOR}, which --kv-offloading-size selects: vLLM's "
            + "OffloadingConnector copies through CUDA streams",
        ),
        Contract(
            "kv_transfer_config",
            accepted_connector,
            f"serves {CONNECTOR} for host offloading and "
            f"{MOONCAKE_STORE_CONNECTOR} for shared storage, directly or in a MultiConnector",
        ),
        Contract(
            "kv_transfer_config",
            supported_connector_count,
            f"uses at most one {CONNECTOR} and one {MOONCAKE_STORE_CONNECTOR} in a MultiConnector",
        ),
    )
