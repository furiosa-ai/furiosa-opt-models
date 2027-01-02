"""The served weights as SGLang asks for them.

- `Module` is what SGLang calls the model, and what its runner updates and exports weights by: a
  `Decoder`, its token pool and its draft model. It releases and restores their device memory by
  SGLang's tags, and reloads the served checkpoint from its files.
- `Controls` answers the scheduler. It moves the module's memory in SGLang's order of tags, and
  refuses the updates and reads that SGLang would start before it asks the runner.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Final, NoReturn, final

import torch
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqOutput,
    EndWeightUpdateReqOutput,
    GetWeightsByNameReqOutput,
    UpdateWeightsFromDistributedReqOutput,
    UpdateWeightsFromTensorReqOutput,
)
from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
from sglang.srt.runtime_context import get_exec
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.io_struct import (
        BeginWeightUpdateReqInput,
        EndWeightUpdateReqInput,
        GetWeightsByNameReqInput,
        UpdateWeightsFromDistributedReqInput,
        UpdateWeightsFromTensorReqInput,
    )

    from furiosa_opt_sglang.decoder.cache import Cache
    from furiosa_opt_sglang.decoder.model import Decoder
    from furiosa_opt_sglang.decoder.speculative.drafter import Drafter


LOAD_UNSUPPORTED: Final = (
    "furiosa-opt-sglang updates weights from the served checkpoint's files alone, not from host "
    "tensors"
)
READ_UNSUPPORTED: Final = "furiosa-opt-sglang does not export the weights it serves"


@final
class Module(torch.nn.Module):
    """SGLang's model object: the decoder the worker runs scheduled batches on, the token pool that
    holds its cache storage, and the draft model beside it."""

    def __init__(self, decoder: Decoder, pool: Cache, drafter: Drafter | None) -> None:
        super().__init__()
        self.decoder = decoder
        self.pool = pool
        self.drafter = drafter
        # Whether the memory saver released the weights and has not restored them.
        self.asleep = False

    @override
    def forward(self) -> NoReturn:
        # SGLang only inspects this signature; the worker replaces its forward calls.
        raise RuntimeError("the plugin worker executes scheduled batches")

    def release(self, tag: str, flush: Callable[[], bool]) -> None:
        """Release the memory SGLang names `tag`; `flush` drops SGLang's cache."""
        match tag:
            case "kv_cache":
                self.pool.storage = None
            case "weights" if not self.asleep:
                self.decoder = self.decoder.sleep()
                self.asleep = True
                # Woken from the files, the weights may no longer be those the cached rows were
                # computed with, so they flush the cache as SGLang's own weight updates do.
                stale = self.decoder.staged is None and self.pool.storage is not None
                if stale and not flush():
                    raise RuntimeError("SGLang kept requests while releasing the weights")
            case _:
                # SGLang's `cuda_graph` names no memory of the engine.
                pass

    def wake(self, tag: str) -> None:
        """Restore the memory SGLang names `tag`, if released."""
        match tag:
            case "kv_cache" if self.pool.storage is None:
                self.pool.allocate()
            case "weights" if self.asleep:
                self.decoder = self.decoder.wake()
                self.asleep = False
            case _:
                pass

    def reload(self) -> None:
        """Load the awake weights, a draft model's with the target's, again from the checkpoints'
        files, into the device memory the served ones free first.

        Files that cannot be opened keep the served weights. A failed load leaves the target none on
        the device, and each decoder the ones it staged before."""
        if self.asleep:
            raise RuntimeError("resume the weights first")
        drafter = self.drafter
        source = self.decoder.reopen()
        draft = None if drafter is None else drafter.decoder.reopen()
        # The load takes the served weights' memory: their calls end, then their last reference
        # drops.
        self.decoder.device.synchronize()
        if drafter is not None:
            drafter.decoder.device.synchronize()
        self.decoder = asleep = self.decoder.sleep()
        loaded = asleep.reload(source)
        if drafter is not None and draft is not None:
            try:
                drafter.reload(draft)
            except BaseException:
                # The target's new weights leave with the draft's.
                del loaded
                raise
        self.decoder = loaded

    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: str | None,
        weight_name_filter: Callable[[str], bool] | None = None,
        recapture_cuda_graph: bool = False,
    ) -> tuple[bool, str]:
        """Reload the served checkpoint, which `model_path` names as the server did or by its
        directory; whether it did, and SGLang's message."""
        # The engine captures no CUDA graph.
        del recapture_cuda_graph
        if load_format not in (None, "auto"):
            return False, "checkpoint reload requires load_format=auto"
        if weight_name_filter is not None:
            return False, "checkpoint reload replaces every weight"
        source = self.decoder.source
        if model_path != source.model and Path(model_path).resolve() != source.directory:
            return False, "checkpoint reload reads only the served checkpoint"
        try:
            self.reload()
        except (OSError, RuntimeError, ValueError) as error:
            return False, str(error)
        return True, "Reloaded the served checkpoint."

    def update_refused(self, *args: object, **kwargs: object) -> tuple[bool, str]:
        return False, LOAD_UNSUPPORTED

    init_weights_update_group = update_refused
    destroy_weights_update_group = update_refused
    update_weights_from_ipc = update_refused

    def export_refused(self, *args: object, **kwargs: object) -> tuple[bool, str]:
        return False, READ_UNSUPPORTED

    init_weights_send_group_for_remote_instance = export_refused
    send_weights_to_remote_instance = export_refused

    def save_refused(self, *args: object, **kwargs: object) -> NoReturn:
        raise NotImplementedError(READ_UNSUPPORTED)

    save_remote_model = save_refused
    save_sharded_model = save_refused


@final
class Controls(SchedulerWeightUpdaterManager):
    """SGLang's scheduler side of the weights, over the runner's `Module`."""

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if get_exec().features.enable_memory_saver:
            # SGLang pauses and resumes the tags of a request on this adapter, in its own order.
            self.memory_saver_adapter = self

    def pause(self, tag: str) -> None:
        self.tp_worker.model_runner.model.release(tag, self.flush_cache)

    def resume(self, tag: str) -> None:
        self.tp_worker.model_runner.model.wake(tag)

    @override
    def begin_weight_update(
        self, recv_req: BeginWeightUpdateReqInput
    ) -> BeginWeightUpdateReqOutput:
        return BeginWeightUpdateReqOutput(success=False, message=LOAD_UNSUPPORTED)

    @override
    def end_weight_update(self, recv_req: EndWeightUpdateReqInput) -> EndWeightUpdateReqOutput:
        return EndWeightUpdateReqOutput(success=False, message=LOAD_UNSUPPORTED)

    @override
    def update_weights_from_tensor(
        self, recv_req: UpdateWeightsFromTensorReqInput
    ) -> UpdateWeightsFromTensorReqOutput:
        return UpdateWeightsFromTensorReqOutput(success=False, message=LOAD_UNSUPPORTED)

    @override
    # SGLang annotates a tuple but dispatches the request's output struct.
    def update_weights_from_distributed(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, recv_req: UpdateWeightsFromDistributedReqInput
    ) -> UpdateWeightsFromDistributedReqOutput:
        return UpdateWeightsFromDistributedReqOutput(success=False, message=LOAD_UNSUPPORTED)

    @override
    def get_weights_by_name(self, recv_req: GetWeightsByNameReqInput) -> GetWeightsByNameReqOutput:
        # The reply holds only the parameter, so the reason goes to the log.
        logging.getLogger(__name__).warning("Weight lookup refused: %s", READ_UNSUPPORTED)
        return GetWeightsByNameReqOutput(parameter=None)
