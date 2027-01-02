"""Decoder offloading configuration and admission, independent of cache connector initialization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

# The connector selected for vLLM's host offloading and secondary tiers.
CONNECTOR: Final = "RNGDOffloadingConnector"
CONNECTOR_MODULE: Final = "furiosa_opt_vllm.decoder.cache.offload"
SPEC_NAME: Final = "FuriosaOffloadingSpec"
SPEC_MODULE: Final = "furiosa_opt_vllm.decoder.cache.offload.spec"


def offloading_extra(extra: object, bytes_to_use: int | float) -> dict[str, object]:
    """Return vLLM offloading options with the byte budget and stock tier inference."""
    options = dict(TypeAdapter(dict[str, object]).validate_python(extra))
    options["cpu_bytes_to_use"] = bytes_to_use
    if options.get("spec_name") is None:
        if options.get("secondary_tiers"):
            options["spec_name"] = "TieringOffloadingSpec"
        else:
            options.pop("spec_name", None)
    return options


def supported_spec(extra: Mapping[str, object]) -> bool:
    """One admission rule for stock and plugin-local offloading specs."""
    name = extra.get("spec_name")
    module = extra.get("spec_module_path")
    tiers = bool(extra.get("secondary_tiers"))
    if name is None:
        name = "TieringOffloadingSpec" if tiers else "CPUOffloadingSpec"
    if name == SPEC_NAME:
        return module in (None, SPEC_MODULE)
    return module is None and (
        (name == "CPUOffloadingSpec" and not tiers) or name == "TieringOffloadingSpec"
    )


def prepare_spec(extra: dict[str, object]) -> None:
    """Normalize an admitted connector config to the plugin's page-aware spec."""
    if not supported_spec(extra):
        raise ValueError("unsupported vLLM offloading spec or module")
    extra["spec_name"] = SPEC_NAME
    extra["spec_module_path"] = SPEC_MODULE
