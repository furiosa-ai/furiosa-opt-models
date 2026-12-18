"""vLLM's LoRA adapters as engine adapters, with host revisions and reusable device slots.

- Loaded adapters, by LoRA ID: the worker's `add_lora`, or a step that schedules a request naming
  an adapter, builds the adapter's PEFT checkpoint on host, again when the request loads it in
  place; up to `max_cpu_loras` stay loaded, least recently used out first.
- Active adapters: the `max_loras` device adapters, allocated when the model loads, before the
  cache sizes, are the slots of the list each call takes. vLLM activates every adapter it adds; an
  inactive one loads its host revision into the device adapter of a free slot, or of the least
  recently used unpinned active adapter, and holds the slot once the load returned. Each engine
  request names its sequence's slot.
- A pinned adapter stays loaded and in its slot until it is removed. An add or a pin that needs a
  slot while pinned adapters hold every slot is refused before anything changes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, final

from vllm.lora.model_manager import AdapterLRUCache

import furiosa_opt_engine as engine

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vllm.config import LoRAConfig
    from vllm.lora.request import LoRARequest
    from vllm.v1.worker.gpu_input_batch import CachedRequestState


@final
@dataclass(slots=True)
class DeviceSlot:
    """A device adapter and the LoRA ID whose contents it currently holds."""

    adapter: engine.decoder.Adapter
    lora_id: int | None = None


@final
class Adapters:
    """The adapters vLLM loaded, by LoRA ID, and the device adapters of the calls' slots, each
    holding the active adapter's ID in its `DeviceSlot`."""

    def __init__(
        self,
        config: LoRAConfig,
        spec: engine.decoder.AdapterSpec,
        device: engine.Device,
        positions: int,
    ) -> None:
        """The adapters of a decoder of `spec` under vLLM's LoRA `config`; the device adapters
        are allocated now."""
        self.config: LoRAConfig = config
        self.spec: engine.decoder.AdapterSpec = spec
        self.device: engine.Device = device
        # The checkpoint's position limit, which vLLM's PEFT parser records.
        self.positions: int = positions
        self._slots: list[DeviceSlot] = [
            DeviceSlot(engine.decoder.Adapter(spec, device)) for _ in range(config.max_loras)
        ]
        self._call_slots: list[engine.decoder.Adapter | None] = [None] * config.max_loras
        # vLLM's caches: an inactive adapter frees its slot, an unloaded one leaves it.
        self.active: AdapterLRUCache[None] = AdapterLRUCache(config.max_loras, self._free)
        self.registered: AdapterLRUCache[engine.decoder.HostAdapter] = AdapterLRUCache(
            config.max_cpu_loras or config.max_loras, lambda lora_id: self.active.pop(lora_id, None)
        )

    @property
    def slots(self) -> list[engine.decoder.Adapter | None]:
        """A snapshot of the adapters each slot holds."""
        return [None if slot.lora_id is None else slot.adapter for slot in self._slots]

    def _forward_slots(self) -> list[engine.decoder.Adapter | None]:
        """The stable adapter list each engine call reads before it releases the GIL."""
        return self._call_slots

    def add(self, request: LoRARequest) -> bool:
        """Build the adapter of `request` on host unless it is loaded, or again when `request`
        loads it in place, unloading the least recently used one past `max_cpu_loras`; then
        activate it."""
        lora_id = request.lora_int_id
        # Preflight even a host-resident miss: refusal must precede either LRU touch.
        self._admit(lora_id)
        pinned = False
        if lora_id not in self.registered or request.load_inplace:
            host = self._read(request)
            pinned = lora_id in self.registered.pinned_items
            _ = self.remove(lora_id)
            if len(self.registered) + 1 > self.registered.capacity:
                self.registered.remove_oldest()
            self.registered[lora_id] = host
            if pinned:
                # Preserve the host pin if loading its new revision fails; a successful retry
                # below restores the active pin after the device write returns.
                self.registered.pin(lora_id)
        else:
            # A lookup touches the adapter's place in the cache.
            _ = self.registered.get(lora_id)
        self._activate(lora_id)
        if lora_id in self.registered.pinned_items:
            self.active.pin(lora_id)
        return True

    def remove(self, lora_id: int) -> bool:
        """Unload adapter `lora_id`, freeing its slot; `False` if it is not loaded. A request that
        names it loads it again."""
        return self.registered.pop(lora_id, None) is not None

    def remove_all(self) -> None:
        """Unload every adapter."""
        self.registered.clear()

    def pin(self, lora_id: int) -> bool:
        """Keep the loaded adapter `lora_id` loaded and in a slot until it is removed."""
        if lora_id not in self.registered:
            raise ValueError(f"Pinning failed. LoRA adapter {lora_id} is not loaded")
        self._admit(lora_id)
        self._activate(lora_id)
        self.registered.pin(lora_id)
        self.active.pin(lora_id)
        return True

    def ids(self) -> set[int]:
        """The LoRA IDs of the loaded adapters."""
        return set(self.registered)

    def activate(self, requests: Iterable[CachedRequestState]) -> dict[str, int]:
        """The slot of each of `requests` that names an adapter, once vLLM added each of their
        adapters in turn."""
        named: dict[str, LoRARequest] = {}
        adapters: dict[int, LoRARequest] = {}
        for request in requests:
            lora = request.lora_request
            if lora is None or not lora.lora_int_id:
                continue
            if request.req_id in named:
                named[request.req_id] = lora
                # Preserve dict-overwrite behavior for malformed duplicate request IDs.
                adapters = {item.lora_int_id: item for item in named.values()}
            else:
                named[request.req_id] = lora
                adapters[lora.lora_int_id] = lora
        if len(adapters) > (capacity := self.config.max_loras):
            requested = f"Number of requested LoRAs ({len(adapters)})"
            raise RuntimeError(
                f"{requested} is greater than the number of GPU LoRA slots ({capacity})."
            )
        pinned = self.active.pinned_items
        required_slots = len(set(adapters) | pinned)
        if required_slots > capacity:
            raise RuntimeError(
                f"This step needs {required_slots} GPU LoRA slots "
                f"({len(adapters)} requested, {len(pinned)} pinned), "
                f"but max_loras={capacity}; raise --max-loras or reduce requested/pinned adapters."
            )
        # Keep every loaded adapter this step needs newer than adapters it can evict while
        # loading misses. Touch both caches because host eviction also frees its active slot.
        for lora_id in adapters:
            self.active.touch(lora_id)
            self.registered.touch(lora_id)
        for lora in adapters.values():
            _ = self.add(lora)
        # An adapter a later one of the step evicted has no slot, which vLLM fails on as well.
        slot_by_id = {
            slot.lora_id: index
            for index, slot in enumerate(self._slots)
            if slot.lora_id is not None
        }
        result: dict[str, int] = {}
        for req_id, lora in named.items():
            try:
                result[req_id] = slot_by_id[lora.lora_int_id]
            except KeyError:
                raise ValueError(f"{lora.lora_int_id} is not in list") from None
        return result

    def _admit(self, lora_id: int) -> None:
        """Refuse an adapter needing a full cache or slot held only by pinned adapters."""
        registered = self.registered
        host_full = len(registered) >= registered.capacity
        # vLLM's LRU cache maintains `pinned_items` as a subset of its keys.
        host_all_pinned = len(registered) == len(registered.pinned_items)
        if host_full and host_all_pinned and lora_id not in registered:
            raise RuntimeError(
                f"LoRA adapter {lora_id}: all host adapters are pinned; raise --max-cpu-loras"
            )
        active = self.active
        active_all_pinned = len(active) == len(active.pinned_items)
        full = len(active) >= active.capacity and active_all_pinned
        if full and lora_id not in active:
            held = "pinned adapters hold every slot"
            raise RuntimeError(f"LoRA adapter {lora_id}: {held}; raise --max-loras")

    def _activate(self, lora_id: int) -> None:
        """Put the loaded adapter `lora_id` in a slot unless it holds one, loading its host
        revision into the slot's device adapter; the slot holds it once the load returned."""
        if lora_id not in self.active:
            if len(self.active) >= self.active.capacity:
                self.active.remove_oldest()
            index = next(index for index, slot in enumerate(self._slots) if slot.lora_id is None)
            self._slots[index].adapter.load(self.registered[lora_id])
            self.active[lora_id] = None
            self._slots[index].lora_id = lora_id
            self._call_slots[index] = self._slots[index].adapter
        self.active.touch(lora_id)

    def _free(self, lora_id: int) -> None:
        """Free the slot of the adapter `lora_id`, which left the active ones."""
        for index, slot in enumerate(self._slots):
            if slot.lora_id == lora_id:
                slot.lora_id = None
                self._call_slots[index] = None
                return

    def _read(self, request: LoRARequest) -> engine.decoder.HostAdapter:
        """The PEFT checkpoint of `request` on host, its `adapter_config.json` read once for
        vLLM's checks and the engine's."""
        from vllm.lora.peft_helper import PEFTHelper
        from vllm.lora.utils import get_adapter_absolute_path

        if request.tensorizer_config_dict is not None:
            raise ValueError(f"LoRA adapter {request.lora_name}: reads no tensorizer checkpoint")
        path = Path(get_adapter_absolute_path(request.lora_path))
        if not (path / "adapter_model.safetensors").is_file():
            raise ValueError(f"LoRA adapter {request.lora_name}: reads adapter_model.safetensors")
        config = json.loads((path / "adapter_config.json").read_text())
        if not isinstance(config, dict):
            raise ValueError(
                f"LoRA adapter {request.lora_name}: adapter_config.json must be an object"
            )
        # vLLM's own refusals, such as a rank above --max-lora-rank.
        peft = PEFTHelper.from_dict(config | {"vllm_max_position_embeddings": self.positions})
        peft.validate_legal(self.config)
        return engine.decoder.HostAdapter(self.spec, engine.Checkpoint(path, config))
