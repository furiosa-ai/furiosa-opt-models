"""Disaggregated prefill on RNGD: `RNGDTransferConnector`, the consumer side of a prompt that a GPU
instance of vLLM prefilled.

- A request arrives with the `kv_transfer_params` its producer returned. The scheduler side reports
  the prompt's positions as loadable and, once vLLM assigned the request its blocks, names them to
  the worker side.
- The worker side, `receive.Receiver`, tells the producer where those blocks lie in the engine
  cache, which `register` exported to the NIC. The producer writes the prompt's keys and values
  into them over RDMA, from GPU memory to device memory, and the request resumes once the write
  ended: the engine computes the prompt's last position and decodes.

The producer side is `furiosa_opt_kvlink.producer.RNGDProducerConnector`, on a GPU instance.

With `kv_role` of `kv_producer` the connector serves the other direction: a request that asks for
`do_remote_decode` keeps its blocks when it finishes and returns `kv_transfer_params` that name
this instance's side channel, where a GPU instance (`furiosa_opt_kvlink.consumer`) reads the
prompt's keys and values out of the engine cache (`send.Sender`). `kv_connector_extra_config`
then needs `host`, the address consumers reach the side channel at, and takes `port` (default
`kv_port`) and `lease_seconds` (default 60).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, final

from typing_extensions import override
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorTransferResults,
)
from vllm.logger import init_logger

from furiosa_opt_kvlink.layout import layer_index
from furiosa_opt_vllm.kvlink.receive import Load, Part, Receiver, Release
from furiosa_opt_vllm.kvlink.send import Held, Sender

logger = init_logger("vllm.furiosa_opt_vllm.kvlink")

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    import furiosa_opt_models as engine


@dataclass
class TransferMetadata(KVConnectorMetadata):
    """The loads whose blocks vLLM assigned since the last step."""

    loads: list[Load] = field(default_factory=list)
    held: list[Held] = field(default_factory=list)
    """The prompts that finished since the last step, which a producer serves from now on."""
    releases: list[Release] = field(default_factory=list)
    """The prompts this instance takes from nowhere, whose producers may free them."""


def producer(request: Request) -> tuple[str, str, int] | None:
    """The request and side channel of the producer that holds `request`'s prompt, as its
    `kv_transfer_params` name them, if they name one that still holds it."""
    parameters = request.kv_transfer_params
    if not parameters or not parameters.get("do_remote_prefill"):
        return None
    match parameters:
        case {"remote_request_id": str(remote), "remote_host": str(host), "remote_port": int(port)}:
            return remote, host, port
        case _:
            return None


# The ID of vLLM's null block, which stands for every block a windowed group released.
NULL = 0


def covered(request: Request, reaches: list[int | None]) -> bool:
    """Whether the producer of `request`'s prompt still holds what the prompt's last position
    reads in windowed groups of `reaches`: a producer's vLLM releases the blocks its next
    position's window left, one position ahead of what the consumer computes first."""
    parameters = request.kv_transfer_params or {}
    held = parameters.get("remote_held_from")
    windows = [reach for reach in reaches if reach]
    if not isinstance(held, int) or not windows:
        return True
    return held <= max(0, request.num_prompt_tokens - min(windows))


def window(spec: object) -> int | None:
    """The positions a row of a cache group of `spec` reads back to, if not its whole history."""
    specs = getattr(spec, "kv_cache_specs", None)
    if specs:
        spec = next(iter(specs.values()))
    reach = getattr(spec, "sliding_window", None)
    return None if reach is None else int(reach)


def scales(model: str, groups: list[list[int]]) -> list[list[list[float]]]:
    """Each layer's key and value scale of the checkpoint in the directory `model`, group by
    group: a cached key is its code times the key scale, a value its code times the value scale."""
    from pathlib import Path

    from safetensors import safe_open

    found: dict[tuple[int, str], float] = {}
    for file in sorted(Path(model).glob("*.safetensors")):
        with safe_open(file, "pt") as tensors:  # pyright: ignore[reportUnknownVariableType]
            for name in tensors.keys():  # noqa: SIM118 - a safetensors file is no mapping
                match = re.search(r"layers\.(\d+)\.self_attn\.([kv])_scale$", name)
                if match is not None:
                    value = tensors.get_tensor(name).float().flatten()
                    found[int(match[1]), match[2]] = float(value[0])
    try:
        return [[[found[layer, "k"], found[layer, "v"]] for layer in group] for group in groups]
    except KeyError as missing:
        raise NotImplementedError(
            f"the checkpoint names no cache scale of layer {missing.args[0][0]}: a consumer "
            + "reads codes only under their scales"
        ) from None


def rows(kind: str, model: str, receiver: Receiver) -> tuple[str, list[list[list[float]]] | None]:
    """What a row of a cache of `kind` holds, as a consumer reads it: `bf16` keys and values, or
    `e4m3` codes with each layer's key and value scale, group by group."""
    if "bf" in kind or kind == "auto":
        return "bf16", None
    if "e4m3" in kind or "fp8" in kind or "float8" in kind:
        return "e4m3", scales(model, [group.layers for group in receiver.groups])
    raise NotImplementedError(f"a consumer reads no {kind} cache")


@final
class RNGDTransferConnector(KVConnectorBase_V1, SupportsHMA):
    """Loads a prompt's keys and values from the GPU instance that prefilled it."""

    def __init__(
        self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._block = vllm_config.cache_config.block_size
        # The model layers of each of vLLM's cache groups and the window its rows read, if any.
        self._groups = [
            (
                frozenset(layer_index(name) for name in group.layer_names),
                window(group.kv_cache_spec),
            )
            for group in kv_cache_config.kv_cache_groups
        ]
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        self._device: object = transfer.kv_connector_extra_config.get("rdma_device")
        self._timeout = float(transfer.kv_connector_extra_config.get("load_seconds", 30))
        self._assigned: list[Load] = []
        self._declined: list[Release] = []
        self._receiver: Receiver | None = None
        # A producer's side channel, which names where consumers read finished prompts.
        extra = transfer.kv_connector_extra_config
        self._producing = transfer.kv_role in ("kv_producer", "kv_both")
        self._host = str(extra.get("host", ""))
        self._port = int(extra.get("port", transfer.kv_port))
        self._lease = float(extra.get("lease_seconds", 60))
        if self._producing and not self._host:
            raise ValueError(
                "kv_connector_extra_config needs host, the address consumers reach this instance at"
            )
        self._finished: list[Held] = []
        self._sender: Sender | None = None
        self._model = str(vllm_config.model_config.model)

    def register(
        self, caches: Sequence[engine.decoder.Cache], device: engine.Device, kind: str
    ) -> None:
        """Receive into the blocks of `caches`, one for each of vLLM's cache groups, from now on.
        They lie on `device`, of one chip, and store keys and values as `kind`: vLLM registers
        caches as torch tensors, which the engine's cache layers are not."""
        chips = device.placement.chips
        if len(chips) != 1:
            raise NotImplementedError("a prompt is transferred into the cache of one chip")
        name = None if self._device is None else str(self._device)
        self._receiver = Receiver(caches, chips[0], name, self._timeout)
        if any(group.geometry.block != self._block for group in self._receiver.groups):
            raise NotImplementedError("a transfer fills caches paged in vLLM's block size")
        # Either side of a transfer learns what the caches' rows hold.
        element, scales = rows(kind, self._model, self._receiver)
        self._receiver.element, self._receiver.scales = element, scales
        if self._producing:
            self._sender = Sender(
                self._receiver.groups,
                self._host,
                self._port,
                self._receiver.device,
                self._lease,
                element,
                scales,
            )
            logger.info("kvlink sender serves %s rows", element)

    @property
    def receiver(self) -> Receiver:
        assert self._receiver is not None, "the runner registers the cache before the first step"
        return self._receiver

    # The scheduler side.

    @override
    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        # vLLM computes the prompt's last position itself once the load ended. The load ends a
        # position before it: positions vLLM counts as computed set what a windowed group keeps,
        # and the last position still reads the block a whole prompt's window just left.
        count = request.num_prompt_tokens - 1 - num_computed_tokens
        source = producer(request)
        if source is None:
            return 0, False
        if count > 0 and covered(request, [reach for _, reach in self._groups]):
            return count, True
        # Nothing is loaded: vLLM holds the prompt itself, or the producer released what the
        # last position's window still reads and the engine prefills the prompt. Either way the
        # producer's blocks wait for no one.
        logger.info("request %s: nothing is loaded from its producer", request.request_id)
        self._declined.append(Release(*source))
        assert request.kv_transfer_params is not None
        request.kv_transfer_params["do_remote_prefill"] = False
        return 0, False

    @override
    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        source = producer(request)
        # A resumed request arrives again, with nothing left to load.
        if source is None or num_external_tokens <= 0:
            return
        remote, host, port = source
        assigned = blocks.get_block_ids()
        # The positions vLLM found in its own cache end at a block boundary; the load fills the
        # blocks after them.
        prompt = request.num_prompt_tokens - 1
        skip = prompt - num_external_tokens
        last = -(-prompt // self._block)
        parts: list[Part] = []
        for (layers, reach), ids in zip(self._groups, assigned, strict=True):
            # A windowed group's rows read `reach` positions back, and vLLM holds no block
            # before them: the load starts at the group's first block that is the request's own.
            start = skip // self._block
            if reach is not None:
                start = max(start, (prompt - reach) // self._block - 1)
                while start < last - 1 and ids[start] == NULL:
                    start += 1
            parts.append(Part(layers, start * self._block, ids[start:last]))
        self._assigned.append(
            Load(request.request_id, remote, host, port, skip, num_external_tokens, parts)
        )
        logger.info("request %s: loads positions %d..%d", request.request_id, skip, prompt)
        assert request.kv_transfer_params is not None
        request.kv_transfer_params["do_remote_prefill"] = False

    @override
    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        loads, self._assigned = self._assigned, []
        held, self._finished = self._finished, []
        declined, self._declined = self._declined, []
        return TransferMetadata(loads, held, declined)

    @override
    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, object] | None]:
        return False, None

    @override
    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, object] | None]:
        parameters = request.kv_transfer_params
        asked = bool(parameters and parameters.get("do_remote_decode"))
        if not self._producing or not asked or not any(block_ids):
            return False, None
        prompt = request.num_prompt_tokens
        last = -(-prompt // self._block)
        parts: list[Part] = []
        for (layers, reach), ids in zip(self._groups, block_ids, strict=True):
            # A windowed group holds no block before its rows' window: its first held block.
            start = 0
            if reach is not None:
                start = max(0, (prompt - reach) // self._block - 1)
                while start < last - 1 and ids[start] == NULL:
                    start += 1
            parts.append(Part(layers, start * self._block, list(ids[start:last])))
        self._finished.append(Held(request.request_id, prompt, parts))
        held = max(
            (part.skip for part, (_, reach) in zip(parts, self._groups, strict=True) if reach),
            default=0,
        )
        return True, {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_request_id": request.request_id,
            "remote_host": self._host,
            "remote_port": self._port,
            "remote_num_tokens": prompt,
            "remote_held_from": held,
        }

    # The worker side.

    @override
    def start_load_kv(self, forward_context: ForwardContext, **kwargs: object) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, TransferMetadata)
        for load in metadata.loads:
            self.receiver.submit(load)
        for release in metadata.releases:
            self.receiver.release(release)
        if self._sender is not None:
            self._sender.hold(metadata.held)

    @override
    def wait_for_layer_load(self, layer_name: str) -> None:
        # A request runs only after its load ended.
        pass

    @override
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: object,
    ) -> None:
        pass

    @override
    def wait_for_save(self) -> None:
        pass

    @override
    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        if self._receiver is None:
            return KVConnectorTransferResults()
        loaded, failed = self._receiver.ended()
        # A failed load ends its request's wait too, which the failure policy then decides.
        sent = set() if self._sender is None else self._sender.released()
        return KVConnectorTransferResults(
            finished_sending=sent, finished_recving=loaded | failed, failed_recving=failed
        )

    @override
    def shutdown(self) -> None:
        # The sender first: it serves the dma-bufs the receiver closes.
        if self._sender is not None:
            self._sender.close()
        if self._receiver is not None:
            self._receiver.shutdown()
