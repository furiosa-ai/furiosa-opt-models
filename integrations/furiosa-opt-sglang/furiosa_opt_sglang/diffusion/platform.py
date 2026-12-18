"""Keep SGLang Diffusion's tensors on the host; the engine owns device execution."""

from __future__ import annotations

from typing import final

import torch
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform
from sglang.multimodal_gen.runtime.platforms.interface import PlatformEnum
from typing_extensions import override


@final
class Platform(CpuPlatform):
    """Use CPU tensor operations for the framework's stages, not for model execution."""

    # Out of tree, so SGLang requires this package's plugins to load before it serves.
    _enum = PlatformEnum.OOT
    device_name = "furiosa"
    # Framework tensors are torch CPU tensors; SGLang's process groups use gloo for this type.
    device_type = "cpu"

    @override
    def is_cpu(self) -> bool:
        # The framework's host paths: no accelerator allocator to reset, measure or empty.
        return True

    @override
    def get_device(self, local_rank: int) -> torch.device:
        return torch.device("cpu")

    @override
    def get_all_to_all_communicator_cls(self) -> str:
        return self.get_device_communicator_cls()
