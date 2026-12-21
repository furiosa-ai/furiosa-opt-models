"""Shared native worker lifecycle for the diffusion Engine facade."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from vllm_omni.diffusion.worker.utils import StepRequestState

    from furiosa_opt_engine.diffusion import GenerationOutput, GenerationRequest, Pipeline, Session


_SESSION = "furiosa_diffusion_session"


@dataclass
class _AcceptedSession:
    request_id: str
    session: Session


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

    @staticmethod
    def checkpoint(_completed: int, _total: int) -> None:
        from vllm_omni.diffusion.cancellation import check_request_cancellation

        check_request_cancellation()

    def generate(self, request: GenerationRequest) -> GenerationOutput:
        return self.owner.generate(request, checkpoint=self.checkpoint)

    def begin(self, request: GenerationRequest) -> Session:
        return self.owner.begin(request, checkpoint=self.checkpoint)

    def install_session(self, state: StepRequestState, session: Session) -> None:
        state.extra[_SESSION] = _AcceptedSession(state.request_id, session)

    def session(self, state: StepRequestState) -> Session:
        accepted = state.extra.get(_SESSION)
        if not isinstance(accepted, _AcceptedSession) or accepted.request_id != state.request_id:
            raise ValueError("native diffusion request has no matching Engine session")
        return accepted.session

    def cancel_request(self, state: StepRequestState) -> None:
        accepted = state.extra.pop(_SESSION, None)
        if isinstance(accepted, _AcceptedSession):
            accepted.session.cancel()
