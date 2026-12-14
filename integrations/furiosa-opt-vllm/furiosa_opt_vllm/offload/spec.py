"""Host storage shared by the one-process worker and vLLM's scheduler.

`kv_connector_extra_config.preset` names a P/D server's role: "prefill" stores each prompt whole in
its shared tiers with the partial record at the prompt's end and resumes at its own records,
"decode" loads those records. Without it a server is both, as a replica is. Explicit keys override
a preset's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, NamedTuple, final

from typing_extensions import override
from vllm.utils.math_utils import round_up
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

import furiosa_opt_engine as engine
from furiosa_opt_vllm.admission import Preset, Refused
from furiosa_opt_vllm.offload.disk import Disk
from furiosa_opt_vllm.offload.disk import Host as DiskHost
from furiosa_opt_vllm.offload.primary import Primary
from furiosa_opt_vllm.offload.tiering import Tiering
from furiosa_opt_vllm.offload.worker import Handler, HostCache, Spread

if TYPE_CHECKING:
    from pathlib import Path

    from vllm.v1.kv_offload.base import CanonicalKVCaches, OffloadingManager, OffloadingWorker
    from vllm.v1.kv_offload.config import OffloadingConfig
    from vllm.v1.kv_offload.tiering.base import SecondaryTierManager


# The extra configuration each preset sets, below the keys the server names itself.
KEYS: Final[dict[Preset, dict[str, bool]]] = {
    Preset.PREFILL: {"partial_store": True, "partial_resume": True},
    Preset.DECODE: {"partial_load": True},
}


class Versions(NamedTuple):
    """The decoder that keeps the committed version of each open C128 group state `cache`'s
    accumulator blocks hold."""

    decoder: engine.Decoder
    cache: engine.decoder.Cache


@dataclass(frozen=True, slots=True)
class Binding:
    """The engine cache's layers on `device` by the vLLM group that pages them, each with the bytes
    a block of it takes on a chip, or a cache of lanes' pages of the group's blocks; and the
    versions of its open C128 group states a partial record carries."""

    groups: dict[int, list[tuple[engine.HbmBuffer, int, Spread | None]] | engine.Pages]
    device: engine.Device
    versions: Versions | None = None


BINDINGS: Final[dict[str, Binding]] = {}
HOSTS: Final[dict[str, DiskHost]] = {}


@final
class FuriosaOffloadingSpec(CPUOffloadingSpec):
    """vLLM's CPU offloading spec over the engine's host slots, for a cache whose chips hold
    `copies` of each block, its tiers tracing into the `trace` directory and its loads logging
    their blocks' bytes there with `check`."""

    def __init__(
        self,
        config: OffloadingConfig,
        copies: engine.decoder.Copies | None = None,
        trace: Path | None = None,
        check: bool = False,
    ) -> None:
        super().__init__(config)
        self.preset = Preset.named(self.extra_config)
        if self.preset is not None:
            self.extra_config = {**KEYS[self.preset], **self.extra_config}
        self.trace = trace
        self.check = check
        if config.canonical_layout:
            raise ValueError("offloading keeps the engine's direct cache layout")
        # One worker owns every chip, so a chunk holds each block as the chips hold it: vLLM's
        # page on each of its ranks, or one rank's page of a cache that keeps it on one chip.
        copies_enum = getattr(engine.decoder, "Copies", None)
        self.copies = (
            copies
            if copies is not None
            else (copies_enum.EVERY if copies_enum is not None else None)
        )
        if copies_enum is not None and self.copies == copies_enum.ONE:
            chunk = config.worker_kv_bytes_per_block * self.blocks_per_chunk
            self.kv_bytes_per_chunk = round_up(chunk, self.BLOCK_SIZE_ALIGNMENT)
            self.num_chunks = int(self.extra_config["cpu_bytes_to_use"]) // self.kv_bytes_per_chunk
        if self.kv_bytes_per_chunk <= 0:
            raise ValueError("offloading chunks must contain bytes")
        self.handler: Handler | None = None

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self.handler is None:
            binding = BINDINGS.get(self.config.engine_id)
            if binding is None:
                raise RuntimeError("the engine cache must register before its offloading worker")
            if self.num_chunks == 0:
                raise ValueError("kv_offloading_size must hold at least one chunk of cache blocks")
            groups = [binding.groups[group.group_id] for group in self.config.groups]
            local = self.copies == engine.decoder.Copies.ONE
            laid = (layers for layers in groups if not isinstance(layers, engine.Pages))
            if any((spread is not None) != local for layers in laid for *_, spread in layers):
                raise RuntimeError("the bound cache's copies of a block differ from the spec's")
            host = HostCache(
                groups,
                binding.device,
                self.num_chunks,
                self.blocks_per_chunk,
                self.kv_bytes_per_chunk,
                self.trace,
                chunk_loads=self.preset is not Preset.PREFILL,
            )
            HOSTS[self.config.engine_id] = host
            self.handler = Handler(host, len(groups), self.blocks_per_chunk, self.trace, self.check)
        return self.handler

    @override
    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            primary = Primary(self)
            disks: list[SecondaryTierManager] = []
            for at, tier in enumerate(self.extra_config.get("secondary_tiers") or []):
                if tier.get("type") != "fs":
                    raise ValueError("shared secondary tiers support only fs")
                key = f"kv_connector_extra_config.secondary_tiers[{at}].root_dir"
                if not tier.get("root_dir"):
                    raise Refused(key, f"requires {key}, the directory of the fs tier's files")
                disks.append(
                    Disk(
                        self,
                        HOSTS[self.config.engine_id],
                        primary.holds,
                        root_dir=tier["root_dir"],
                        max_bytes=tier.get("max_bytes"),
                        shared=bool(tier.get("shared", False)),
                        whole=bool(tier.get("whole", self.preset is Preset.PREFILL)),
                        preset=self.preset,
                        checkpoint_windows=bool(
                            tier.get("checkpoint_windows", self.preset is Preset.PREFILL)
                        ),
                        # A prefill server owns its shared tier unless the tier says `owned: false`.
                        owns=bool(tier.get("owned", self.preset is Preset.PREFILL)),
                        direct_read=bool(tier.get("direct_read", True)),
                        trace=self.trace,
                    )
                )
            self._manager = Tiering(primary, disks, self.trace) if disks else primary
        return self._manager
