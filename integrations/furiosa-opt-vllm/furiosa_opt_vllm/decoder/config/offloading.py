"""What a decoder serves of KV cache offloading, and the connector it runs through.

- `Preset` is a server's side of a prefill/decode split.
- `offloading_transfer` turns `--kv-offloading-size` into the plugin's KV connector.
- `tier` sizes the host memory a server's blocks offload to.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final

from vllm import envs
from vllm.logger import init_logger

from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.config import Contract

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, ModelConfig, VllmConfig

logger = init_logger(__name__)

# The KV connector `--kv-offloading-size` selects, by the class and module vLLM's factory loads.
CONNECTOR: Final = "RNGDOffloadingConnector"
CONNECTOR_MODULE: Final = "furiosa_opt_vllm.decoder.cache.offload"

# The bytes a host tier leaves free on each NUMA node and to the engine's pinned memory of each
# chip, and the most it takes.
FLOOR: Final = 50 * 10**9
PINNED: Final = 256 << 20
TIER: Final = 200 * 10**9
MEMINFO: Final = Path("/proc/meminfo")
# The host's memory nodes, its chips' management nodes and its PCI devices, as sysfs lists them.
NODES: Final = Path("/sys/devices/system/node")
CHIPS: Final = Path("/sys/class/rngd_mgmt")
PCI: Final = Path("/sys/bus/pci/devices")
# The process's cgroup, whose memory limit bounds a container's host tier.
CGROUP: Final = Path("/sys/fs/cgroup")
# The host's chips, one management node each.
DEVICES: Final = Path("/dev/rngd")

CONNECTORS: Final[tuple[Contract[VllmConfig], ...]] = (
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
            t.kv_connector_extra_config.get("spec_name", "CPUOffloadingSpec")
            == (
                "TieringOffloadingSpec"
                if t.kv_connector_extra_config.get("secondary_tiers")
                else "CPUOffloadingSpec"
            )
            and "spec_module_path" not in t.kv_connector_extra_config
        ),
        "uses CPUOffloadingSpec for host memory and TieringOffloadingSpec with secondary tiers; "
        + "spec_module_path is unsupported",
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
    # The worker joins vLLM's process groups as rank 0 of 1, which data parallelism renumbers.
    Contract(
        "data_parallel_size",
        lambda c: c.parallel_config.data_parallel_size == 1,
        "offloads at data_parallel_size=1: vLLM ranks each replica's worker among all replicas",
    ),
    Contract(
        "kv_offloading_size",
        lambda c: not c.model_config or offloadable(c.model_config),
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


class Preset(StrEnum):
    """A P/D server's role, `kv_connector_extra_config.preset`; a server without one is both."""

    PREFILL = "prefill"
    DECODE = "decode"

    @classmethod
    def named(cls, extra: Mapping[str, object]) -> Preset | None:
        """The preset `extra` names, `None` without one; refuses another name."""
        name = extra.get("preset")
        if name is None:
            return None
        try:
            return cls(name)
        except ValueError:
            raise Refused(
                "kv_connector_extra_config.preset", "names a preset of prefill or decode"
            ) from None


def preset(config: VllmConfig) -> Preset | None:
    """The preset the server's connector names, `None` without one or without a connector."""
    transfer = config.kv_transfer_config
    return None if transfer is None else Preset.named(transfer.kv_connector_extra_config)


def offloadable(model: ModelConfig) -> bool:
    """Whether `model` generates from paged attention caches alone, whose blocks host memory
    keeps."""
    return model.runner_type == "generate" and not (
        model.has_inner_state or model.is_encoder_decoder
    )


def offloading_transfer(config: VllmConfig) -> KVTransferConfig | None:
    """The transfer config of `CONNECTOR`, or none for another connector: the one
    `--kv-offloading-size` asks for, as vLLM derives one for its own connector, or else the given
    one. vLLM's tiering spec serves one that names secondary tiers."""
    # The platform imports this module while vLLM's config package still loads.
    from vllm.config import KVTransferConfig

    transfer = config.kv_transfer_config
    size = config.cache_config.kv_offloading_size
    backend = config.cache_config.kv_offloading_backend
    if size is not None and backend == "native" and not envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
        given = transfer or KVTransferConfig()
        transfer = replace(
            given,
            kv_connector=CONNECTOR,
            kv_connector_module_path=CONNECTOR_MODULE,
            kv_role="kv_both",
            kv_connector_extra_config={
                **given.kv_connector_extra_config,
                "cpu_bytes_to_use": size * (1 << 30),
            },
        )
    if transfer is None or transfer.kv_connector != CONNECTOR:
        return None
    extra = transfer.kv_connector_extra_config
    if extra.get("secondary_tiers") and extra.get("spec_name") in (None, "CPUOffloadingSpec"):
        extra["spec_name"] = "TieringOffloadingSpec"
    return transfer


def tier(chips: int) -> int:
    """The bytes of the pinned host tier of a server on its first `chips` chips, in whole GB: the
    free memory of their NUMA nodes past `FLOOR` a node and `PINNED` a chip, in the share they
    hold of those nodes' chips; at most `TIER`, and what the cgroup's memory limit leaves. Chips on
    a node sysfs does not name take their share of the host's free memory."""
    # vLLM resolves the platform as this module loads.
    from vllm.platforms import current_platform

    used = [current_platform.device_id_to_physical_device_id(rank) for rank in range(chips)]
    host = [
        int(path.name.removeprefix("npu").removesuffix("mgmt")) for path in DEVICES.glob("npu*mgmt")
    ]
    placed = {chip: node(chip) for chip in host}
    found = {placed.get(chip) for chip in used}
    nodes = sorted(number for number in found if number is not None)
    if None in found:
        free = meminfo(MEMINFO)["MemFree"]
        floor = FLOOR * max(1, len(list(NODES.glob("node[0-9]*"))))
        mates = max(chips, len(host))
    else:
        free = sum(meminfo(NODES / f"node{number}" / "meminfo")["MemFree"] for number in nodes)
        floor = FLOOR * len(nodes)
        mates = max(chips, sum(at in nodes for at in placed.values()))
    limit = CGROUP / "memory.max"
    if limit.is_file() and (bound := limit.read_text().strip()).isdigit():
        free = min(free, int(bound) - int((CGROUP / "memory.current").read_text()))
    left = free - floor - PINNED * chips
    size = max(0, min(TIER, left * chips // mates // 10**9 * 10**9))
    logger.info(
        "Host tier of %d GB on chips %s of %d on %s: %.0f GB free, %.0f floor, %.0f pinned",
        size // 10**9,
        used,
        mates,
        "the host" if None in found else f"nodes {nodes}",
        free / 1e9,
        floor / 1e9,
        PINNED * chips / 1e9,
    )
    return size


def node(chip: int) -> int | None:
    """The NUMA node of `chip`'s PCI device, `None` where sysfs names none."""
    try:
        bus = (CHIPS / f"rngd!npu{chip}mgmt" / "busname").read_text().strip()
        number = int((PCI / bus / "numa_node").read_text())
    except (OSError, ValueError):
        return None
    return number if number >= 0 else None


def meminfo(path: Path) -> dict[str, int]:
    """The bytes of each kB field of the meminfo file at `path`, by name without a node prefix."""
    fields: dict[str, int] = {}
    for line in path.read_text().splitlines():
        if line.endswith(" kB"):
            name, value = line.removesuffix(" kB").split(":")
            fields[name.split()[-1]] = int(value) * 1024
    return fields
