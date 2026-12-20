"""Shared native worker lifecycle for the diffusion Engine facade."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from furiosa_opt_engine.diffusion import GenerationOutput, GenerationRequest, Pipeline


class PipelineAdapter(nn.Module):
    """Keep framework weight admission and cancellation independent of model input policy."""

    device = torch.device("cpu")

    def __init__(self, owner: Pipeline) -> None:
        super().__init__()
        self.owner = owner

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        for name, _ in weights:
            raise ValueError(f"diffusion received unexpected framework weight {name}")
        return set()

    def generate(self, request: GenerationRequest) -> GenerationOutput:
        from vllm_omni.diffusion.cancellation import check_request_cancellation

        def checkpoint(_completed: int, _total: int) -> None:
            check_request_cancellation()

        return self.owner.generate(request, checkpoint=checkpoint)
