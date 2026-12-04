import inspect
import os

from integrations.resources import chip_ordinal


def register() -> None:
    from vllm.platforms.interface import get_assigned_physical_gpu_ids

    from furiosa_opt_vllm.platform import FuriosaPlatform

    original = FuriosaPlatform.device_id_to_physical_device_id

    def physical(device_id: int) -> int:
        if get_assigned_physical_gpu_ids() is None and not os.getenv("FURIOSA_VISIBLE_CHIPS"):
            device_id += chip_ordinal()
        return original(device_id)

    if not inspect.isfunction(original):
        FuriosaPlatform.device_id_to_physical_device_id = staticmethod(physical)
