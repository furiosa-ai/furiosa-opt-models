from dataclasses import dataclass
from typing import ClassVar, final

from .. import GenerationOutput as GenerationOutput
from .._native import WanPipeline as Pipeline

__all__ = ["Pipeline", "GenerationOutput", "WanSampling", "wan_sampling"]

@final
@dataclass(frozen=True)
class WanSampling:
    __match_args__: ClassVar[tuple[str, ...]]
    steps: int
    flow_shift: float
    guidance: float
    guidance_2: float | None
    boundary_ratio: float | None
    def __init__(
        self,
        steps: int,
        flow_shift: float,
        guidance: float,
        guidance_2: float | None,
        boundary_ratio: float | None,
    ) -> None: ...

def wan_sampling(boundary_ratio: float | None) -> WanSampling: ...
