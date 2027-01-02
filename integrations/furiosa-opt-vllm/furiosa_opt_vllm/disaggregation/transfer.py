"""Configure vLLM's native NIXL and Mooncake connectors over RNGD page staging."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any, Final

from furiosa_opt_vllm.decoder.offloading import (
    CONNECTOR,
    CONNECTOR_MODULE,
    offloading_extra,
)

NIXL_CONNECTORS: Final = frozenset({"NixlConnector", "NixlPullConnector", "NixlPushConnector"})
NIXL_MODULE: Final = "furiosa_opt_vllm.disaggregation.nixl"
MOONCAKE_CONNECTORS: Final = frozenset({"MooncakeConnector"})
MOONCAKE_MODULE: Final = "furiosa_opt_vllm.disaggregation.mooncake"
REMOTE_MODULES: Final = {
    **dict.fromkeys(NIXL_CONNECTORS, NIXL_MODULE),
    **dict.fromkeys(MOONCAKE_CONNECTORS, MOONCAKE_MODULE),
}


def connector_leaves(transfer: Any):
    """Yield the leaf configs of a vLLM MultiConnector tree."""
    if transfer is None:
        return
    if _field(transfer, "kv_connector") == "MultiConnector":
        extra = _field(transfer, "kv_connector_extra_config", {}) or {}
        for child in extra.get("connectors", ()):
            yield from connector_leaves(child)
        return
    yield transfer


def has_connector(transfer: Any, names: set[str] | frozenset[str]) -> bool:
    return any(_field(leaf, "kv_connector") in names for leaf in connector_leaves(transfer))


def is_nixl(transfer: Any) -> bool:
    return (
        _field(transfer, "kv_connector") in NIXL_CONNECTORS
        and _field(transfer, "kv_connector_module_path") == NIXL_MODULE
    )


def is_mooncake(transfer: Any) -> bool:
    return (
        _field(transfer, "kv_connector") in MOONCAKE_CONNECTORS
        and _field(transfer, "kv_connector_module_path") == MOONCAKE_MODULE
    )


def is_offloading(transfer: Any) -> bool:
    return (
        _field(transfer, "kv_connector") == CONNECTOR
        and _field(transfer, "kv_connector_module_path") == CONNECTOR_MODULE
    )


def supports_transfer(transfer: Any) -> bool:
    """Admit one RNGD offloader, optionally beside exactly one staged remote connector."""
    if transfer is None:
        return True
    if _field(transfer, "kv_connector") == "MultiConnector":
        if _field(transfer, "kv_connector_module_path") is not None:
            return False
        extra = _field(transfer, "kv_connector_extra_config", {}) or {}
        children = extra.get("connectors", ())
        if not children:
            return False
    else:
        children = (transfer,)
    leaves = [leaf for child in children for leaf in connector_leaves(child)]
    if not leaves:
        return False
    if not all(is_offloading(leaf) or is_nixl(leaf) or is_mooncake(leaf) for leaf in leaves):
        return False
    return (
        sum(is_offloading(leaf) for leaf in leaves) <= 1
        and sum(is_nixl(leaf) or is_mooncake(leaf) for leaf in leaves) <= 1
    )


def prepare(config: Any) -> None:
    """Select this plugin's staged adapters and combine offloading with remote transfer."""
    transfer = config.kv_transfer_config
    transfer = _with_remote_modules(transfer)
    size = config.cache_config.kv_offloading_size
    backend = config.cache_config.kv_offloading_backend
    from vllm import envs

    if size is None or backend != "native" or envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
        config.kv_transfer_config = transfer
        return

    from vllm.config import KVTransferConfig

    bytes_to_use = size * (1 << 30)
    if transfer is None:
        transfer = KVTransferConfig()
    if _field(transfer, "kv_connector") == "MultiConnector":
        if _field(transfer, "kv_connector_module_path") is not None:
            config.kv_transfer_config = transfer
            return
        extra = dict(_field(transfer, "kv_connector_extra_config", {}) or {})
        children = [dict(child) for child in extra.get("connectors", ())]
        offloading = [index for index, child in enumerate(children) if is_offloading(child)]
        if len(offloading) > 1:
            raise ValueError("--kv-offloading-size configures only one RNGD offloader")
        entry = _offloading_entry(bytes_to_use)
        if offloading:
            index = offloading[0]
            children[index]["kv_connector_extra_config"] = entry["kv_connector_extra_config"]
        else:
            children.append(entry)
        extra["connectors"] = children
        transfer.kv_connector_extra_config = extra
        config.kv_transfer_config = transfer
    elif _field(transfer, "kv_connector") in NIXL_CONNECTORS | MOONCAKE_CONNECTORS:
        entry = asdict(transfer)
        entry.pop("engine_id", None)
        config.kv_transfer_config = KVTransferConfig(
            engine_id=transfer.engine_id,
            kv_connector="MultiConnector",
            kv_role=transfer.kv_role,
            kv_connector_extra_config={"connectors": [entry, _offloading_entry(bytes_to_use)]},
        )
    elif _field(transfer, "kv_connector") is None or is_offloading(transfer):
        config.kv_transfer_config = replace(
            transfer,
            kv_connector=CONNECTOR,
            kv_connector_module_path=CONNECTOR_MODULE,
            kv_role="kv_both",
            kv_connector_extra_config=offloading_extra(
                _field(transfer, "kv_connector_extra_config", {}), bytes_to_use
            ),
        )
    else:
        raise ValueError(
            "--kv-offloading-size can combine only with this plugin's RNGD offloader, NIXL, "
            "or Mooncake connector"
        )
    config.cache_config.kv_offloading_size = None


def _with_remote_modules(transfer: Any) -> Any:
    if transfer is None:
        return None
    if _field(transfer, "kv_connector") == "MultiConnector":
        if _field(transfer, "kv_connector_module_path") is not None:
            return transfer
        extra = dict(_field(transfer, "kv_connector_extra_config", {}) or {})
        extra["connectors"] = [
            _with_remote_modules(dict(child)) for child in extra.get("connectors", ())
        ]
        transfer.kv_connector_extra_config = extra
        return transfer
    connector = _field(transfer, "kv_connector")
    module = REMOTE_MODULES.get(connector)
    if module is None:
        return transfer
    current = _field(transfer, "kv_connector_module_path")
    if current not in (None, module):
        return transfer
    if isinstance(transfer, dict):
        transfer["kv_connector_module_path"] = module
    else:
        transfer.kv_connector_module_path = module
    return transfer


def _offloading_entry(bytes_to_use: int) -> dict[str, Any]:
    return {
        "kv_connector": CONNECTOR,
        "kv_connector_module_path": CONNECTOR_MODULE,
        "kv_role": "kv_both",
        "kv_connector_extra_config": offloading_extra({}, bytes_to_use),
    }


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)
