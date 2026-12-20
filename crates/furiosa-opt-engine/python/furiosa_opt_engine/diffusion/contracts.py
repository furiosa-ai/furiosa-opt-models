"""Structural lifecycle shared by model-typed native pipeline APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING, ParamSpec, Protocol, Self

if TYPE_CHECKING:
    from furiosa_opt_engine import Checkpoint, Device

    from . import GenerationOutput

P = ParamSpec("P")


class Pipeline(Protocol[P]):
    """Check/load are shared; P preserves each model's valid generate signature."""

    @staticmethod
    def check(checkpoint: Checkpoint) -> None: ...

    @classmethod
    def load(cls, checkpoint: Checkpoint, device: Device) -> Self: ...

    def generate(self, *args: P.args, **kwargs: P.kwargs) -> GenerationOutput: ...
