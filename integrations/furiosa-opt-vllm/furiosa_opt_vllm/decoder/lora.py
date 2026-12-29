"""vLLM's LoRA adapters as engine adapters, kept as vLLM's LRU LoRA manager keeps them.

- Loaded adapters, by LoRA ID: the worker's `add_lora`, or a step that schedules a request naming
  an adapter, loads the adapter's PEFT checkpoint onto the device, again when the request asks to
  load in place; up to `max_cpu_loras` stay loaded, least recently used out first.
- Active adapters: those that hold one of vLLM's `max_loras` slots. A load activates its adapter, as
  vLLM activates every adapter it adds.
- A pinned adapter stays loaded and active until it is removed. A load or a pin that would have to
  evict a pinned adapter, or an adapter of the step, is refused before anything changes.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Final, final

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Iterable, Set

    from vllm.config import LoRAConfig
    from vllm.lora.request import LoRARequest
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    from furiosa_opt_vllm.decoder.options import Root

# The LoRA IDs a load keeps by default besides the pinned ones: none.
NOTHING: Final[frozenset[int]] = frozenset()


@final
class Adapters:
    """The adapters vLLM loaded, by LoRA ID, and which of them are active."""

    def __init__(
        self,
        config: LoRAConfig,
        model: Root[engine.host.Storage],
        device: engine.Device,
        positions: int,
    ) -> None:
        self.config = config
        # The root whose calls run the adapters, which validates each one's checkpoint.
        self.model = model
        self.device = device
        # The checkpoint's position limit, which vLLM's PEFT parser records.
        self.positions = positions
        # LoRA ID -> its engine adapter, least recently used first.
        self.loaded: OrderedDict[int, engine.Adapter[engine.device.Dram]] = OrderedDict()
        self.pins: set[int] = set()
        # The LoRA IDs of the active adapters, least recently used first.
        self.active: OrderedDict[int, None] = OrderedDict()

    def add(self, request: LoRARequest, keep: Set[int] = NOTHING) -> bool:
        """Load the adapter of `request` unless it is loaded, or again in place when `request`
        asks to, under its pin, and activate it; refused, with nothing changed, when it needs room
        that only pinned adapters and those in `keep` hold."""
        lora_id = request.lora_int_id
        unloaded, displaced = self._admit(lora_id, keep)
        if lora_id not in self.loaded or request.load_inplace:
            adapter = self._read(request)
            if unloaded is not None:
                _ = self.remove(unloaded)
            self.loaded[lora_id] = adapter
        self.loaded.move_to_end(lora_id)
        self._activate(lora_id, displaced)
        return True

    def remove(self, lora_id: int) -> bool:
        """Unload adapter `lora_id`; `False` if it is not loaded. A request that names it loads it
        again."""
        self.pins.discard(lora_id)
        _ = self.active.pop(lora_id, None)
        return self.loaded.pop(lora_id, None) is not None

    def pin(self, lora_id: int) -> bool:
        """Keep the loaded adapter `lora_id` loaded and active until it is removed; refused, with
        nothing changed, when every active adapter is pinned."""
        if lora_id not in self.loaded:
            raise ValueError(f"LoRA adapter {lora_id} is not loaded")
        _, displaced = self._admit(lora_id, NOTHING)
        self._activate(lora_id, displaced)
        self.pins.add(lora_id)
        return True

    def ids(self) -> set[int]:
        """The LoRA IDs of the loaded adapters."""
        return set(self.loaded)

    def activate(
        self, requests: Iterable[CachedRequestState]
    ) -> dict[str, engine.Adapter[engine.device.Dram]]:
        """The adapter of each of `requests` that names one, loaded and active as `add` leaves
        it."""
        named = {
            request.req_id: lora
            for request in requests
            if (lora := request.lora_request) is not None and lora.lora_int_id
        }
        adapters = {lora.lora_int_id: lora for lora in named.values()}
        if len(adapters) > self.config.max_loras:
            raise RuntimeError(f"a step runs {len(adapters)} adapters, above --max-loras")
        step = frozenset(adapters)
        for lora in adapters.values():
            _ = self.add(lora, step)
        return {req_id: self.loaded[lora.lora_int_id] for req_id, lora in named.items()}

    def _admit(self, lora_id: int, keep: Set[int]) -> tuple[int | None, int | None]:
        """The adapters that make room for adapter `lora_id`, each the least recently used one
        neither pinned nor in `keep`: one to unload when `lora_id` is not loaded and
        `max_cpu_loras` are, and one to deactivate when `lora_id` is not active and `max_loras`
        still are once the first is unloaded; refused when there is no such one."""
        kept = self.pins | keep | {lora_id}
        unloaded = None
        capacity = self.config.max_cpu_loras or self.config.max_loras
        if lora_id not in self.loaded and len(self.loaded) >= capacity:
            unloaded = next((other for other in self.loaded if other not in kept), None)
            if unloaded is None:
                held = f"the {capacity} loaded adapters are pinned or in use"
                raise RuntimeError(f"LoRA adapter {lora_id}: {held}; raise --max-cpu-loras")
        active = [other for other in self.active if other != unloaded]
        displaced = None
        if lora_id not in self.active and len(active) >= self.config.max_loras:
            displaced = next((other for other in active if other not in kept), None)
            if displaced is None:
                held = "pinned or running adapters hold every slot"
                raise RuntimeError(f"LoRA adapter {lora_id}: {held}; raise --max-loras")
        return unloaded, displaced

    def _activate(self, lora_id: int, displaced: int | None) -> None:
        """Make the loaded adapter `lora_id` the last used active one, in place of `displaced`, as
        `_admit` found room."""
        if displaced is not None:
            del self.active[displaced]
        self.active[lora_id] = None
        self.active.move_to_end(lora_id)

    def _read(self, request: LoRARequest) -> engine.Adapter[engine.device.Dram]:
        """The PEFT checkpoint of `request` onto the device, its `adapter_config.json` read once
        for vLLM's checks and the engine's."""
        from vllm.lora.peft_helper import PEFTHelper
        from vllm.lora.utils import get_adapter_absolute_path

        if request.tensorizer_config_dict is not None:
            raise ValueError(f"LoRA adapter {request.lora_name}: reads no tensorizer checkpoint")
        path = Path(get_adapter_absolute_path(request.lora_path))
        if not (path / "adapter_model.safetensors").is_file():
            raise ValueError(f"LoRA adapter {request.lora_name}: reads adapter_model.safetensors")
        config = json.loads((path / "adapter_config.json").read_text())
        # vLLM's own refusals, such as a rank above --max-lora-rank.
        peft = PEFTHelper.from_dict(config | {"vllm_max_position_embeddings": self.positions})
        peft.validate_legal(self.config)
        checkpoint = engine.Checkpoint(
            {"adapter_config.json": config}, engine.checkpoint.tensors(path)
        )
        return self.model.adapter(checkpoint).to_device(self.device)
