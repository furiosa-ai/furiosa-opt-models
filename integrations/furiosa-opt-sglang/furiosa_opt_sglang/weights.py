from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NoReturn, cast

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
from typing_extensions import override

from furiosa_opt_sglang import residency

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.io_struct import (
        BeginWeightUpdateReqInput,
        EndWeightUpdateReqInput,
        GetWeightsByNameReqInput,
        UpdateWeightsFromDistributedReqInput,
        UpdateWeightsFromIPCReqInput,
        UpdateWeightsFromTensorReqInput,
    )
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        LocalSerializedTensor,
    )
    from torch import Tensor, dtype

    from furiosa_opt_sglang.runner import Module


# TODO: Support tensor updates once the engine can load weights from host tensors.
LOAD_UNSUPPORTED: Final = "the engine has no API to load weights from host tensors"
READ_UNSUPPORTED: Final = "the engine has no API to read device weights"


@dataclass(frozen=True, slots=True, kw_only=True)
class Updater(WeightUpdater):
    module: Module
    repository: str | None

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
        _, decoder, _ = residency.served(self.module)
        path = Path(model_path)
        if path.is_dir():
            served = path.resolve() == Path(decoder.checkpoint.directory)
        else:
            served = model_path == self.repository
        if not served:
            return False, "checkpoint reload reads only the served checkpoint"
        try:
            residency.reload(self.module)
        except (OSError, RuntimeError, ValueError) as error:
            return False, str(error)
        return True, "Reloaded the served checkpoint."

    @override
    def init_weights_update_group(
        self,
        master_address: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        group_name: str,
        backend: str = "nccl",
    ) -> tuple[Literal[False], str]:
        return False, LOAD_UNSUPPORTED

    @override
    def destroy_weights_update_group(self, group_name: str) -> tuple[Literal[False], str]:
        return False, LOAD_UNSUPPORTED

    @override
    def receive_weights_from_distributed(
        self,
        *,
        names: list[str],
        dtypes: list[str | dtype],
        shapes: list[list[int]],
        group_name: str,
        load_format: str | None = None,
    ) -> NoReturn:
        raise NotImplementedError(LOAD_UNSUPPORTED)

    @override
    def load_weights_from_distributed(
        self, named_tensors: list[tuple[str, Tensor]]
    ) -> tuple[bool, str]:
        return False, LOAD_UNSUPPORTED

    @override
    def update_weights_from_tensor(
        self,
        named_tensors: list[tuple[str, Tensor | LocalSerializedTensor]],
        load_format: str | None = None,
    ) -> tuple[Literal[False], str]:
        return False, LOAD_UNSUPPORTED

    @override
    def update_weights_from_ipc(
        self, recv_req: UpdateWeightsFromIPCReqInput
    ) -> tuple[Literal[False], str]:
        return False, LOAD_UNSUPPORTED

    @override
    def begin_weight_update(self) -> NoReturn:
        raise NotImplementedError(LOAD_UNSUPPORTED)

    @override
    def end_weight_update(self, *, run_post_load: bool) -> NoReturn:
        raise NotImplementedError(LOAD_UNSUPPORTED)


class Exporter(WeightExporter):
    @override
    def init_weights_send_group_for_remote_instance(
        self,
        master_address: str,
        ports: str,
        group_rank: int,
        world_size: int,
        group_name: str,
        backend: str = "nccl",
    ) -> tuple[bool, str]:
        return False, READ_UNSUPPORTED

    @override
    def send_weights_to_remote_instance(
        self,
        master_address: str,
        ports: str,
        group_name: str,
    ) -> tuple[bool, str]:
        return False, READ_UNSUPPORTED

    @override
    def get_weights_by_name(self, name: str, truncate_size: int = 100) -> NoReturn:
        raise NotImplementedError(READ_UNSUPPORTED)

    @override
    def save_remote_model(self, url: str) -> NoReturn:
        raise NotImplementedError(READ_UNSUPPORTED)

    @override
    def save_sharded_model(
        self,
        path: str,
        pattern: str | None = None,
        max_size: int | None = None,
    ) -> NoReturn:
        raise NotImplementedError(READ_UNSUPPORTED)


class Controls(SchedulerWeightUpdaterManager):
    """Report unsupported operations that the base manager cannot defer to the runner."""

    @override
    def __post_init__(self) -> None:
        from furiosa_opt_sglang.worker import Worker

        super().__post_init__()
        if isinstance(self.memory_saver_adapter, residency.Adapter):
            self.memory_saver_adapter.bind(
                cast(Worker, self.tp_worker).runner.model,
                self.flush_cache,
                lambda: residency.transfer_managers(self),
            )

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
