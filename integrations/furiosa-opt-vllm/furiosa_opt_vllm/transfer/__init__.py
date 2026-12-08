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
from vllm.platforms import current_platform

from furiosa_opt_vllm.transfer.receive import Load, Part, Receiver

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    import furiosa_opt_engine as engine


@dataclass
class TransferMetadata(KVConnectorMetadata):
    """The loads whose blocks vLLM assigned since the last step."""

    loads: list[Load] = field(default_factory=list)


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


def layer_index(name: str) -> int:
    """The index of the model layer the cache `name` belongs to."""
    numbers = re.findall(r"\d+", name)
    if not numbers:
        raise ValueError(f"cache layer {name!r} names no layer index")
    return int(numbers[0])


def window(spec: object) -> int | None:
    """The positions a row of a cache group of `spec` reads back to, if not its whole history."""
    specs = getattr(spec, "kv_cache_specs", None)
    if specs:
        spec = next(iter(specs.values()))
    reach = getattr(spec, "sliding_window", None)
    return None if reach is None else int(reach)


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
        self._receiver: Receiver | None = None

    def register(self, cache: engine.decoder.Cache, chips: int) -> None:
        """Receive into the blocks of `cache`, whose layers lie on one chip, from now on: vLLM
        registers caches as torch tensors, which the engine's cache layers are not."""
        if chips != 1:
            raise NotImplementedError("a prompt is transferred into the cache of one chip")
        chip = current_platform.device_id_to_physical_device_id(0)
        device = None if self._device is None else str(self._device)
        self._receiver = Receiver(cache, chip, self._block, device, self._timeout)

    @property
    def receiver(self) -> Receiver:
        assert self._receiver is not None, "the runner registers the cache before the first step"
        return self._receiver

    # The scheduler side.

    @override
    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        # vLLM computes the prompt's last position itself once the load ended.
        count = request.num_prompt_tokens - num_computed_tokens
        if producer(request) is None or count <= 0:
            return 0, False
        return count, True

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
        prompt = request.num_prompt_tokens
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
        assert request.kv_transfer_params is not None
        request.kv_transfer_params["do_remote_prefill"] = False

    @override
    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        loads, self._assigned = self._assigned, []
        return TransferMetadata(loads)

    @override
    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, object] | None]:
        return False, None

    @override
    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, object] | None]:
        return False, None

    # The worker side.

    @override
    def start_load_kv(self, forward_context: ForwardContext, **kwargs: object) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, TransferMetadata)
        for load in metadata.loads:
            self.receiver.submit(load)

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
        return KVConnectorTransferResults(finished_recving=loaded | failed, failed_recving=failed)

    @override
    def shutdown(self) -> None:
        if self._receiver is not None:
            self._receiver.shutdown()
