"""A decoder's weights in every memory that holds them, and SGLang's controls of them.

- `Decoder` holds an engine root in each memory its weights are in: `host.Storage` always, to reopen
  and to read limits from; `host.Dram` under `--enable-weights-cpu-backup`, from which the decoder
  wakes whatever later happens to the files; and `device.Dram` while awake.
- A served decoder caches every layer in one paged group of full-history attention, which SGLang's
  token pool pages as one pool.
- `Module` is SGLang's model object over a `Decoder`. `Saver` releases and restores its memory by
  SGLang's tags. Weights that come back from the files may differ from those the cached rows were
  computed with, so releasing them also flushes SGLang's cache, as its own weight updates do.
- The engine loads weights from a checkpoint's files only and reads none back, so `Updater`,
  `Exporter` and `Controls` refuse every other weight update or export with that reason.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, NoReturn, TypeAlias, TypeVar, final

import torch
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqOutput,
    EndWeightUpdateReqOutput,
    GetWeightsByNameReqOutput,
    UpdateWeightsFromDistributedReqOutput,
    UpdateWeightsFromTensorReqOutput,
)
from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
from sglang.srt.model_executor.model_runner_components.weight_exporter import WeightExporter
from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
from sglang.srt.runtime_context import get_model
from sglang.srt.utils.torch_memory_saver_adapter import _TorchMemorySaverAdapterNoop
from typing_extensions import override

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.io_struct import (
        BeginWeightUpdateReqInput,
        EndWeightUpdateReqInput,
        GetWeightsByNameReqInput,
        UpdateWeightsFromDistributedReqInput,
        UpdateWeightsFromTensorReqInput,
    )

    from furiosa_opt_sglang.checkpoint import Location
    from furiosa_opt_sglang.decoder.cache import Cache
    from furiosa_opt_sglang.decoder.drafter import Drafter
    from furiosa_opt_sglang.decoder.options import Options

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]

RELEASED: Final = (
    "the device memory this call reads is released: resume it, or reload the weights after a "
    "failed reload"
)
# TODO: Support tensor updates once the engine can load weights from host tensors.
LOAD_UNSUPPORTED: Final = "the engine has no API to load weights from host tensors"
READ_UNSUPPORTED: Final = "the engine has no API to read device weights"


@dataclass(frozen=True, slots=True)
class Decoder:
    """An engine root in each memory that holds its weights, the options and checkpoint it opens
    from, the device it runs on, the vocabulary its token IDs index, and the spec of its one paged
    cache."""

    model: Root[engine.host.Storage]
    # None while the memory saver, or a reload that failed, left the weights off the device.
    loaded: Root[engine.device.Dram] | None
    # The weights last loaded, when the server keeps them in host memory; None otherwise.
    staged: Root[engine.host.Dram] | None
    options: Options
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    cache: engine.decoder.cache.Spec.Paged

    @classmethod
    def load(
        cls,
        model: Root[engine.host.Storage],
        checkpoint: Location,
        device: engine.Device,
        vocabulary: int,
        *,
        options: Options,
        staged: bool = False,
    ) -> Decoder:
        """`checkpoint` loaded for `model` onto `device`, whose token IDs lie below `vocabulary`;
        by way of host memory that keeps the weights if `staged`. `options` are those `model` was
        opened with, which waking and a reload open it again with. Refuses caches other than one
        paged full-history one."""
        match model.spec.cache:
            case [
                engine.decoder.cache.Spec.Paged(window=engine.decoder.cache.Window.Full()) as cache
            ]:
                decoder = cls(model, None, None, options, checkpoint, device, vocabulary, cache)
                return decoder.place(model, staged=staged)
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention cache")

    def reopen(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.mapped(), **self.options)

    def place(self, source: Root[engine.host.Storage], *, staged: bool) -> Decoder:
        """This decoder awake with the weights of `source`, by way of host memory that keeps them
        if `staged`."""
        if not staged:
            return replace(self, loaded=source.to_device(self.device), staged=None)
        host = source.to_host()
        return replace(self, loaded=host.to_device(self.device), staged=host)

    def release(self) -> Decoder:
        """This decoder without weights on the device; its staged ones stay."""
        return replace(self, loaded=None)

    def wake(self) -> Decoder:
        """This decoder awake with its staged weights, or its files' when it keeps none."""
        if self.staged is None:
            return self.place(self.reopen(), staged=False)
        return replace(self, loaded=self.staged.to_device(self.device))

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.spec.rows

    @property
    def num_labels(self) -> int | None:
        """The labels a sequence classifier scores each kept row on, or None for another root."""
        return self.model.spec.num_labels

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        specs = [decoder.cache for decoder in (self, *others)]
        fits = memory // sum(spec.total_entry_bytes for spec in specs)
        return min(fits, *(spec.capacity for spec in specs))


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
                self.decoder = self.decoder.release()
                self.asleep = True
                # Woken from the files, the weights may no longer be those the cached rows hold.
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
        drafter, staged = self.drafter, self.decoder.staged is not None
        source = self.decoder.reopen()
        draft = None if drafter is None else drafter.decoder.reopen()
        # The load takes the served weights' memory: their calls end, then their last reference
        # drops.
        self.decoder.device.synchronize()
        if drafter is not None:
            drafter.decoder.device.synchronize()
        self.decoder = released = self.decoder.release()
        loaded = released.place(source, staged=staged)
        if drafter is not None and draft is not None:
            try:
                drafter.reload(draft, staged=staged)
            except BaseException:
                # The target's new weights leave with the draft's.
                del loaded
                raise
        self.decoder = loaded


@final
class Saver(_TorchMemorySaverAdapterNoop):
    """SGLang controls admission and tag order; this adapter moves engine storage."""

    # The scheduler builds its adapter before the model; `Controls` binds the two.
    module: Module
    flush: Callable[[], bool]

    @property
    @override
    def enabled(self) -> bool:
        return True

    @override
    def pause(self, tag: str) -> None:
        self.module.release(tag, self.flush)

    @override
    def resume(self, tag: str) -> None:
        self.module.wake(tag)


@dataclass(frozen=True, slots=True, kw_only=True)
class Updater(WeightUpdater):
    """Reloads the served checkpoint; `Controls` answers the updates SGLang does not ask here."""

    @override
    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: str | None,
        weight_name_filter: Callable[[str], bool] | None = None,
        recapture_cuda_graph: bool = False,
    ) -> tuple[bool, str]:
        if load_format not in (None, "auto"):
            return False, "checkpoint reload requires load_format=auto"
        if weight_name_filter is not None:
            return False, "the engine reloads the entire checkpoint"
        module: Module = self.get_model()
        path, configured = Path(model_path), get_model().model_path
        if path.is_dir():
            served = path.resolve() == Path(module.decoder.checkpoint.directory)
        else:
            served = model_path == configured and not Path(configured).is_dir()
        if not served:
            return False, "checkpoint reload reads only the served checkpoint"
        try:
            module.reload()
        except (OSError, RuntimeError, ValueError) as error:
            return False, str(error)
        return True, "Reloaded the served checkpoint."

    def refused(self, *args: object, **kwargs: object) -> tuple[bool, str]:
        return False, LOAD_UNSUPPORTED

    init_weights_update_group = refused
    destroy_weights_update_group = refused
    load_weights_from_distributed = refused
    update_weights_from_tensor = refused
    update_weights_from_ipc = refused


class Exporter(WeightExporter):
    """Refuses every read of the device's weights."""

    def refused(self, *args: object, **kwargs: object) -> tuple[bool, str]:
        return False, READ_UNSUPPORTED

    def unsupported(self, *args: object, **kwargs: object) -> NoReturn:
        raise NotImplementedError(READ_UNSUPPORTED)

    init_weights_send_group_for_remote_instance = refused
    send_weights_to_remote_instance = refused
    get_weights_by_name = unsupported
    save_remote_model = unsupported
    save_sharded_model = unsupported


class Controls(SchedulerWeightUpdaterManager):
    """Report unsupported operations that the base manager cannot defer to the runner."""

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.memory_saver_adapter, Saver):
            self.memory_saver_adapter.module = self.tp_worker.model_runner.model
            self.memory_saver_adapter.flush = self.flush_cache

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
