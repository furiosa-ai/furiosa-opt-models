"""vLLM's own LRU caches decide which adapters stay loaded and which hold a device adapter: the
device adapters are allocated when the model loads, before the cache sizes, and a miss loads the
host revision built when vLLM added the adapter into one of them in place."""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast, final

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import LoRAConfig
from vllm.lora.request import LoRARequest

import furiosa_opt_engine as engine
from furiosa_opt_vllm.lora import Adapters

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.v1.worker.gpu_input_batch import CachedRequestState

# The engine adapter type of a loaded decoder; the engine double below never reads it.
SPEC: Final = cast("engine.decoder.AdapterSpec", object())
# What a device adapter holds after a load into it failed partway, and a checkpoint the engine
# refuses to build.
TORN: Final = "torn"
BROKEN: Final = "broken"
FACTOR: Final = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"


@dataclass(frozen=True)
class Host:
    """A revision in host memory of the checkpoint directory `name`, which nothing changes."""

    name: str


@dataclass
class Device:
    """The engine the host tests stand in for: the revisions built on host, the device adapters
    allocated, and each load as the index of the device adapter and the revision it writes."""

    hosts: list[str] = field(default_factory=list)
    sources: list[tuple[engine.Checkpoint, str]] = field(default_factory=list)
    adapters: list[Adapter] = field(default_factory=list)
    loads: list[tuple[int, str]] = field(default_factory=list)
    # Whether the next load into a device adapter fails partway.
    failing: bool = False


@final
class Adapter:
    """A device adapter of the double: allocated once, its revision replaced by a load."""

    def __init__(self, device: Device) -> None:
        self.device: Device = device
        self.holds: str | None = None

    def load(self, host: Host) -> None:
        self.device.loads.append((self.device.adapters.index(self), host.name))
        if self.device.failing:
            self.holds = TORN
            raise RuntimeError("the device fails")
        self.holds = host.name


@pytest.fixture
def device(monkeypatch: pytest.MonkeyPatch) -> Device:
    device = Device()
    checkpoint = engine.Checkpoint

    def read(path: str | Path, config: dict[str, object] | None = None) -> engine.Checkpoint:
        device.sources.append((checkpoint(path, config), Path(path).name))
        return device.sources[-1][0]

    def host(spec: object, source: object) -> Host:
        assert spec is SPEC, "a revision is of its decoder's adapter type"
        name = next(name for opened, name in device.sources if opened is source)
        if name == BROKEN:
            raise ValueError("lora_A is of rank 32, not the configured 8")
        device.hosts.append(name)
        return Host(name)

    def adapter(spec: object, target: object) -> Adapter:
        assert spec is SPEC, "a device adapter is of its decoder's adapter type"
        assert target is device, "the device adapter is allocated on the decoder's device"
        device.adapters.append(Adapter(device))
        return device.adapters[-1]

    monkeypatch.setattr(engine, "Checkpoint", read)
    monkeypatch.setattr(engine.decoder, "HostAdapter", host)
    monkeypatch.setattr(engine.decoder, "Adapter", adapter)
    return device


@pytest.fixture
def request_of(tmp_path: Path) -> Callable[..., LoRARequest]:
    """vLLM's requests of PEFT adapter directories by name, each name under an ID of its own."""
    ids: dict[str, int] = {}

    def make(name: str) -> LoRARequest:
        directory = tmp_path / name
        if not directory.is_dir():
            directory.mkdir()
            config = {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}
            _ = (directory / "adapter_config.json").write_text(json.dumps(config))
            save_file({FACTOR: torch.zeros(8, 16)}, directory / "adapter_model.safetensors")
        return LoRARequest(name, ids.setdefault(name, len(ids) + 1), str(directory))

    return make


def manager(device: Device, slots: int = 2, loaded: int = 3) -> Adapters:
    """The adapters of a decoder under `slots` device adapters and `loaded` host revisions."""
    config = LoRAConfig(max_lora_rank=32, max_loras=slots, max_cpu_loras=loaded)
    return Adapters(config, SPEC, device, 2048)


def held(adapters: Adapters) -> list[str | None]:
    """The revision each slot of the calls' list holds; None for an empty slot."""
    listed = [cast("Adapter | None", cast("object", slot)) for slot in adapters.slots]
    return [None if slot is None else slot.holds for slot in listed]


def step(adapters: Adapters, *loras: LoRARequest) -> dict[str, int]:
    """The slots of a step whose requests each name one of `loras`, by its name."""
    states = [SimpleNamespace(req_id=lora.lora_name, lora_request=lora) for lora in loras]
    return adapters.activate(cast("list[CachedRequestState]", states))


def test_activation_keeps_only_the_final_lora_for_duplicate_request_ids(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    adapters = manager(device)
    a, b = request_of("a"), request_of("b")
    requests = cast(
        "list[CachedRequestState]",
        [
            SimpleNamespace(req_id="same", lora_request=a),
            SimpleNamespace(req_id="other", lora_request=b),
            SimpleNamespace(req_id="same", lora_request=b),
        ],
    )

    assert adapters.activate(requests) == {"same": 0, "other": 0}
    assert device.hosts == ["b"]
    assert device.loads == [(0, "b")]


def test_cycles_more_adapters_than_slots(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """With more adapters than device adapters, a miss loads the host revision into the device
    adapter of the least recently used active adapter, and a hit loads nothing."""
    adapters = manager(device, loaded=4)
    a, b, c = (request_of(name) for name in "abc")
    for lora in [a, b, c]:
        assert adapters.add(lora)
    # vLLM activates every adapter it adds: c takes the device adapter of a.
    assert device.loads == [(0, "a"), (1, "b"), (0, "c")]
    assert step(adapters, a) == {"a": 1}
    assert step(adapters, c, a) == {"c": 0, "a": 1}
    assert step(adapters, b) == {"b": 0}
    assert device.loads[3:] == [(1, "a"), (0, "b")]
    assert held(adapters) == ["b", "a"]
    assert device.hosts == ["a", "b", "c"]
    assert all(map(operator.is_, adapters.slots, device.adapters))


def test_keeps_batch_adapters_while_loading_a_miss(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """A miss does not evict and reload a later requested hit."""
    adapters = manager(device, slots=2, loaded=3)
    a, y, x = (request_of(name) for name in "ayx")
    for lora in [a, y]:
        assert adapters.add(lora)

    assert device.loads == [(0, "a"), (1, "y")]
    assert held(adapters) == ["a", "y"]

    assert step(adapters, x, a) == {"x": 1, "a": 0}

    assert device.loads == [(0, "a"), (1, "y"), (1, "x")]
    assert device.hosts == ["a", "y", "x"]
    assert held(adapters) == ["a", "x"]


def test_reuses_the_call_slot_view(device: Device, request_of: Callable[..., LoRARequest]) -> None:
    """Decoding reads one persistent adapter-list view as slot owners change."""
    adapters = manager(device)
    slots = adapters._forward_slots()
    a, b = request_of("a"), request_of("b")

    assert adapters.add(a)
    assert adapters._forward_slots() is slots
    snapshot = adapters.slots
    snapshot[0] = None
    assert adapters._forward_slots() is slots
    assert slots == [device.adapters[0], None]

    assert adapters.remove(a.lora_int_id)
    assert adapters._forward_slots() is slots
    assert slots == [None, None]

    assert adapters.add(b)
    assert adapters._forward_slots() is slots
    assert slots == [device.adapters[0], None]


def test_builds_a_revision_once_per_add(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """An add builds its adapter's host revision once, and an add of a loaded adapter and its
    steps build and load none. A reload in place that the engine refuses keeps the old revision
    in its slot; one it accepts loads into the slot the old revision frees."""
    adapters = manager(device)
    a = request_of("a")
    assert adapters.add(a)
    _ = step(adapters, a)
    assert adapters.add(a)
    assert (device.hosts, device.loads) == (["a"], [(0, "a")])
    broken = LoRARequest("a", a.lora_int_id, request_of(BROKEN).lora_path, load_inplace=True)
    with pytest.raises(ValueError, match="not the configured 8"):
        _ = adapters.add(broken)
    assert (held(adapters), device.loads) == (["a", None], [(0, "a")])
    reload = LoRARequest("a", a.lora_int_id, request_of("a2").lora_path, load_inplace=True)
    assert adapters.add(reload)
    assert (device.hosts, device.loads) == (["a", "a2"], [(0, "a"), (0, "a2")])
    assert held(adapters) == ["a2", None]


def test_publishes_only_a_load_that_returned(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """A load into a device adapter that fails raises out of the step, and no slot lists that
    device adapter until a later load into it returns."""
    adapters = manager(device)
    a, b, c = (request_of(name) for name in "abc")
    assert adapters.add(a) and adapters.add(b)
    device.failing = True
    with pytest.raises(RuntimeError, match="the device fails"):
        _ = step(adapters, c)
    assert held(adapters) == [None, "b"]
    device.failing = False
    assert step(adapters, c) == {"c": 0}
    assert held(adapters) == ["c", "b"]
    assert device.hosts == ["a", "b", "c"]


def test_failed_pin_can_be_retried(device: Device, request_of: Callable[..., LoRARequest]) -> None:
    """A failed activation keeps its host entry; retry pins it after its device load succeeds."""
    adapters = manager(device, slots=2, loaded=3)
    a, b, c = (request_of(name) for name in "abc")
    for lora in [a, b, c]:
        assert adapters.add(lora)
    assert held(adapters) == ["c", "b"]
    device.failing = True

    with pytest.raises(RuntimeError, match="the device fails"):
        _ = adapters.pin(a.lora_int_id)

    assert adapters.registered.pinned_items == set()
    assert adapters.active.pinned_items == set()
    assert adapters.registered.get(a.lora_int_id) is not None
    assert held(adapters) == ["c", None]
    assert device.loads == [(0, "a"), (1, "b"), (0, "c"), (1, "a")]

    device.failing = False
    assert adapters.pin(a.lora_int_id)
    assert adapters.registered.pinned_items == {a.lora_int_id}
    assert adapters.active.pinned_items == {a.lora_int_id}
    assert held(adapters) == ["c", "a"]
    assert device.loads == [(0, "a"), (1, "b"), (0, "c"), (1, "a"), (1, "a")]


def test_refuses_non_object_adapter_config_before_registration(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """A valid JSON value with the wrong root type has a checkpoint-specific refusal."""
    request = request_of("malformed")
    _ = (Path(request.lora_path) / "adapter_config.json").write_text("[]")
    adapters = manager(device)

    with pytest.raises(
        ValueError, match="LoRA adapter malformed: adapter_config.json must be an object"
    ):
        _ = adapters.add(request)

    assert adapters.ids() == set()
    assert device.sources == []
    assert device.hosts == []
    assert device.loads == []


def test_unloads_the_least_recently_used_revision(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """An add past `max_cpu_loras` unloads the least recently used revision, which frees its slot
    for the new one, so no other active adapter leaves its slot."""
    adapters = manager(device, loaded=2)
    a, b, c = (request_of(name) for name in "abc")
    for lora in [a, b, c]:
        assert adapters.add(lora)
    assert adapters.ids() == {b.lora_int_id, c.lora_int_id}
    assert held(adapters) == ["c", "b"]


def test_keeps_pinned_adapters_in_their_slots(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """Pinning an inactive adapter loads it into a slot, a miss evicts an unpinned adapter around
    it, and with every slot pinned an add or a pin that needs a slot is refused before anything
    is built or unloaded; pinning an adapter that is not loaded is refused."""
    adapters = manager(device)
    spare, a, b, c = (request_of(name) for name in ["spare", "a", "b", "c"])
    for lora in [spare, a, b]:
        assert adapters.add(lora)
    assert adapters.pin(spare.lora_int_id)
    assert step(adapters, a) == {"a": 0}
    assert held(adapters) == ["a", "spare"]
    assert adapters.pin(a.lora_int_id)
    with pytest.raises(RuntimeError, match="hold every slot"):
        _ = adapters.add(c)
    with pytest.raises(RuntimeError, match="hold every slot"):
        _ = adapters.pin(b.lora_int_id)
    with pytest.raises(ValueError, match="not loaded"):
        _ = adapters.pin(c.lora_int_id)
    assert adapters.ids() == {spare.lora_int_id, a.lora_int_id, b.lora_int_id}
    assert device.hosts == ["spare", "a", "b"]
    assert adapters.remove(spare.lora_int_id)
    assert adapters.add(c) and adapters.pin(c.lora_int_id)
    assert held(adapters) == ["a", "c"]


def test_refuses_inactive_host_adapter_before_touching_pinned_caches(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """Directly adding a host-resident inactive adapter refuses without touching either cache."""
    adapters = manager(device, slots=2, loaded=3)
    inactive, a, b = (request_of(name) for name in ["inactive", "a", "b"])
    for lora in [inactive, a, b]:
        assert adapters.add(lora)
    assert held(adapters) == ["b", "a"]
    assert adapters.pin(a.lora_int_id) and adapters.pin(b.lora_int_id)
    assert inactive.lora_int_id in adapters.registered
    assert inactive.lora_int_id not in adapters.active

    registered_before = list(adapters.registered)
    active_before = list(adapters.active)
    registered_pins_before = set(adapters.registered.pinned_items)
    active_pins_before = set(adapters.active.pinned_items)
    slots_before = adapters.slots
    call_slots_before = list(adapters._forward_slots())
    sources_before = list(device.sources)
    hosts_before = list(device.hosts)
    loads_before = list(device.loads)

    with pytest.raises(RuntimeError, match="pinned adapters hold every slot"):
        _ = adapters.add(inactive)

    assert list(adapters.registered) == registered_before
    assert list(adapters.active) == active_before
    assert adapters.registered.pinned_items == registered_pins_before
    assert adapters.active.pinned_items == active_pins_before
    assert adapters.slots == slots_before
    assert adapters._forward_slots() == call_slots_before
    assert device.sources == sources_before
    assert device.hosts == hosts_before
    assert device.loads == loads_before


def test_refuses_when_every_host_adapter_is_pinned(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """A full pinned host cache refuses a new adapter before parsing or evicting anything."""
    adapters = manager(device, slots=1, loaded=1)
    a, b = request_of("a"), request_of("b")
    assert adapters.add(a) and adapters.pin(a.lora_int_id)

    with pytest.raises(RuntimeError) as error:
        _ = adapters.add(b)

    assert str(error.value) == (
        f"LoRA adapter {b.lora_int_id}: all host adapters are pinned; raise --max-cpu-loras"
    )
    assert adapters.ids() == {a.lora_int_id}
    assert held(adapters) == ["a"]
    assert [name for _, name in device.sources] == ["a"]
    assert device.hosts == ["a"]


def test_replacement_keeps_a_pinned_adapter_pinned(
    device: Device, request_of: Callable[..., LoRARequest]
) -> None:
    """An in-place replacement keeps pins, including after a failed write and retry."""
    adapters = manager(device, slots=1)
    a = request_of("a")
    assert adapters.add(a) and adapters.pin(a.lora_int_id)

    replacement = LoRARequest("a", a.lora_int_id, request_of("a2").lora_path, load_inplace=True)
    device.failing = True
    with pytest.raises(RuntimeError, match="the device fails"):
        _ = adapters.add(replacement)

    assert held(adapters) == [None]
    assert adapters.registered.pinned_items == {a.lora_int_id}
    assert adapters.active.pinned_items == set()

    device.failing = False
    assert adapters.add(replacement)

    assert held(adapters) == ["a2"]
    assert adapters.registered.pinned_items == {a.lora_int_id}
    assert adapters.active.pinned_items == {a.lora_int_id}
    with pytest.raises(RuntimeError, match="pinned adapters hold every slot"):
        _ = adapters.add(request_of("b"))


def test_bounds_a_step_as_vllm_does(device: Device, request_of: Callable[..., LoRARequest]) -> None:
    """A step exceeds either slot capacity or the capacity left after pins before doing work."""
    adapters = manager(device)
    pinned, a, b = (request_of(name) for name in ["pinned", "a", "b"])
    with pytest.raises(RuntimeError, match="greater than the number of GPU LoRA slots"):
        _ = step(adapters, pinned, a, b)
    assert adapters.add(pinned) and adapters.pin(pinned.lora_int_id)

    registered_before = list(adapters.registered)
    active_before = list(adapters.active)
    slots_before = adapters.slots
    call_slots_before = list(adapters._forward_slots())
    sources_before = list(device.sources)
    hosts_before = list(device.hosts)
    loads_before = list(device.loads)

    with pytest.raises(RuntimeError) as error:
        _ = step(adapters, a, b)

    assert "2 requested, 1 pinned" in str(error.value)
    assert "max_loras=2" in str(error.value)
    assert "--max-loras" in str(error.value)
    assert list(adapters.registered) == registered_before
    assert list(adapters.active) == active_before
    assert adapters.slots == slots_before
    assert adapters._forward_slots() == call_slots_before
    assert device.sources == sources_before
    assert device.hosts == hosts_before
    assert device.loads == loads_before
