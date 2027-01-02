"""Request-scoped H3 Euler state retained by the engine between framework steps."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from types import MethodType
from typing import Any, Final

import torch

from furiosa_opt_vllm.diffusion.minimax_h3 import Step

_H3_SESSION: Final = "furiosa_opt_vllm_h3_session"
_H3_REQUEST: Final = "furiosa_opt_vllm_h3_request"


@dataclass(slots=True)
class H3RequestState:
    """Explicit request-owned state passed from encoding to the H3 adapter."""

    condition: Any | None = None
    metadata: Any | None = None
    position: torch.Tensor | None = None

    def close(self) -> None:
        self.condition = None
        self.metadata = None
        self.position = None


_CURRENT_REQUEST: ContextVar[H3RequestState | None] = ContextVar(
    "furiosa_opt_vllm_h3_request_state", default=None
)


@contextmanager
def request_scope() -> Iterator[H3RequestState]:
    """Capture HBM text output during one framework request's preparation."""
    request = H3RequestState()
    token: Token[H3RequestState | None] = _CURRENT_REQUEST.set(request)
    try:
        yield request
    finally:
        _CURRENT_REQUEST.reset(token)


def record_condition(condition: Any) -> None:
    """Attach text output to the active request state, never to a torch.Tensor."""
    request = _CURRENT_REQUEST.get()
    if request is None:
        raise RuntimeError("MiniMax H3 text encoding must run inside request preparation")
    if request.condition is not None:
        raise RuntimeError("MiniMax H3 request encoded text more than once")
    request.condition = condition


class H3RequestSession:
    """One scheduler request's video/audio HBM tensors and Euler position."""

    def __init__(self, state: Any, upstream: Any) -> None:
        self.request_id: str = state.request_id
        self.video_sigmas = tuple(
            float(value) for value in state.extra[upstream._STEP_SIGMAS_VIDEO]
        )
        self.audio_sigmas = tuple(
            float(value) for value in state.extra[upstream._STEP_SIGMAS_AUDIO]
        )
        self.step_index = 0
        self._session: Any | None = None
        self._device: Any | None = None
        self._decoded: tuple[Any, Any] | None = None

    @classmethod
    def from_state(cls, state: Any, upstream: Any) -> H3RequestSession:
        """Create a session or reject a MiniMax H3 profile not implemented by the engine."""
        extra = state.extra
        video_solver = extra.get(upstream._STEP_VIDEO_SOLVER)
        audio_solver = extra.get(upstream._STEP_AUDIO_SOLVER)
        branch = extra.get(upstream._STEP_BRANCH)
        if video_solver is None or audio_solver is None or branch is None:
            raise RuntimeError("MiniMax H3 request is missing pinned solver state")
        if video_solver.name != "euler" or audio_solver.name != "euler":
            raise NotImplementedError(
                "MiniMax H3 execution requires Euler solvers for both modalities"
            )
        if extra.get(upstream._STEP_COND_ANCHOR) is not None:
            raise NotImplementedError("MiniMax H3 execution does not support condition anchors")
        if extra.get(upstream._STEP_AUDIO_ANCHOR) is not None:
            raise NotImplementedError("MiniMax H3 execution does not support audio anchors")
        if extra.get(upstream._STEP_VIDEO_EDIT) is not None:
            raise NotImplementedError("MiniMax H3 execution does not support video edits")
        if extra.get(upstream._STEP_AUDIO_EDIT) is not None:
            raise NotImplementedError("MiniMax H3 execution does not support audio edits")
        if branch.locked_audio_rows is not None:
            raise NotImplementedError("MiniMax H3 execution does not support locked audio rows")
        if not bool(branch.update_mask.all()):
            raise NotImplementedError("MiniMax H3 execution requires every video row to update")
        if not bool(branch.audio_update_mask.all()):
            raise NotImplementedError("MiniMax H3 execution requires every audio row to update")
        if len(video_solver.sigmas) < 2 or len(video_solver.sigmas) != len(audio_solver.sigmas):
            raise NotImplementedError(
                "MiniMax H3 execution requires matching non-empty Euler schedules"
            )
        if not isinstance(state.request_id, str):
            raise TypeError("MiniMax H3 execution requires a string request ID")
        shape = extra.get(upstream._STEP_SHAPE)
        audio_rows = extra.get(upstream._STEP_AUDIO_ROWS)
        if shape is None or audio_rows is None:
            raise RuntimeError("MiniMax H3 request is missing latent shape state")
        if (
            shape.get("latent_t") != 37
            or shape.get("latent_h") != 48
            or shape.get("latent_w") != 84
            or shape.get("audio_t") != 207
            or shape.get("latent_upscale") is not None
        ):
            raise NotImplementedError(
                "MiniMax H3 execution currently supports latent shape 37x48x84, "
                "audio_t=207, and no latent upscale"
            )
        video_count = shape["latent_t"] * (shape["latent_h"] // 2) * (shape["latent_w"] // 2)
        audio_count = shape["audio_t"] * 2
        if (
            state.latents.shape != (video_count, 96)
            or audio_rows.shape != (audio_count, 32)
            or state.latents.dtype != torch.float32
            or audio_rows.dtype != torch.float32
        ):
            raise NotImplementedError(
                "MiniMax H3 execution requires FP32 video/audio latents with the supported shapes"
            )
        return cls(state, upstream)

    def step(self, transformer: Any, step: Step) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            if self._session is None:
                self._start(transformer, step)
            index = self.step_index
            if index >= len(self.video_sigmas) - 1:
                raise RuntimeError(f"H3 request {self.request_id!r} exhausted its Euler schedule")
            video_curr, video_next = self.video_sigmas[index : index + 2]
            audio_curr, audio_next = self.audio_sigmas[index : index + 2]
            time_video, time_audio = (float(value) for value in step.time.tolist())
            video_time_matches = abs((1.0 - video_curr) - time_video) <= 1e-6
            audio_time_matches = abs((1.0 - audio_curr) - time_audio) <= 1e-6
            if not video_time_matches or not audio_time_matches:
                raise RuntimeError(f"H3 request {self.request_id!r} scheduler timestep changed")
            assert self._session is not None and self._device is not None
            self._session.step(
                self._device,
                time_video=time_video,
                time_audio=time_audio,
                sigma_current_video=video_curr,
                sigma_next_video=video_next,
                sigma_current_audio=audio_curr,
                sigma_next_audio=audio_next,
            )
            self.step_index += 1
            # The framework's batched step interface requires velocity-shaped outputs. The native
            # session already applied the update and the patched scheduler ignores both values,
            # so return input views instead of allocating full host-sized zero tensors each step.
            return step.video, step.audio
        except BaseException:
            self.close()
            raise

    def _start(self, transformer: Any, step: Step) -> None:
        if self.step_index != 0:
            raise RuntimeError(f"H3 request {self.request_id!r} lost its device session")
        import furiosa_opt_models as engine

        metadata = transformer.conditioning(step)
        video = engine.Tensor.from_dlpack(step.video.contiguous())
        audio = engine.Tensor.from_dlpack(step.audio.contiguous())
        self._session = transformer.denoiser.minimax_h3_session(
            transformer.npu, video, audio, metadata
        )
        self._device = transformer.npu

    def advance_scheduler(self, state: Any, upstream: Any) -> None:
        """Advance only the pinned Euler bookkeeping; latent math already ran on the NPU."""
        if self.step_index != state.step_index + 1:
            raise RuntimeError(f"H3 request {self.request_id!r} scheduler advanced out of order")
        solvers = [
            state.extra[key] for key in (upstream._STEP_VIDEO_SOLVER, upstream._STEP_AUDIO_SOLVER)
        ]
        if any(
            solver.name != "euler" or solver.step_index != state.step_index for solver in solvers
        ):
            raise RuntimeError(f"H3 request {self.request_id!r} solver state changed")
        for solver in solvers:
            solver.step_index += 1
        state.extra.pop(upstream._STEP_AUDIO_NOISE_PRED, None)
        state.step_index += 1

    def finish(self, state: Any) -> None:
        """Run both H3 VAEs from HBM latents before vLLM-Omni packages the outputs."""
        if self.step_index != len(self.video_sigmas) - 1 or state.step_index != self.step_index:
            raise RuntimeError(f"H3 request {self.request_id!r} finished before its schedule")
        assert self._session is not None and self._device is not None
        self._decoded = self._session.decode(self._device)

    def decoded(self) -> tuple[Any, Any]:
        if self._decoded is None:
            raise RuntimeError(f"H3 request {self.request_id!r} has no decoded output")
        return self._decoded

    def close(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            session.close()
        self._device = None
        self._decoded = None


def install(pipeline: Any) -> None:
    """Bind request-owned H3 state and sessions to pinned vLLM-Omni request state."""
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as upstream

    if not isinstance(pipeline, upstream.MiniMaxH3Pipeline):
        return

    original_prepare: Callable[..., Any] = pipeline.prepare_encode
    original_forward: Callable[..., Any] = pipeline.forward
    original_denoise: Callable[..., Any] = pipeline.denoise_step
    original_decode: Callable[..., Any] = pipeline.post_decode

    def prepare_encode(this: Any, state: Any, **kwargs: Any) -> Any:
        request: H3RequestState | None = None
        prepared: Any | None = None
        try:
            with request_scope() as request:
                prepared = original_prepare(state, **kwargs)
            if request.condition is None:
                raise RuntimeError("MiniMax H3 request preparation produced no HBM text condition")
            session = H3RequestSession.from_state(prepared, upstream)
            transformer = prepared.extra[upstream._STEP_TRANSFORMER]
            if not hasattr(transformer, "for_request"):
                raise RuntimeError("MiniMax H3 transformer cannot accept request-owned state")
            prepared.extra[_H3_REQUEST] = request
            prepared.extra[_H3_SESSION] = session
            prepared.extra[upstream._STEP_TRANSFORMER] = transformer.for_request(session, request)
            return prepared
        except BaseException:
            if prepared is not None:
                close_state(prepared)
            if request is not None:
                request.close()
            raise

    def forward(this: Any, *args: Any, **kwargs: Any) -> Any:
        # The non-step pipeline has one request at a time and prepares/denoises inside forward.
        # Give its encoder and transformer the same explicit request scope as step execution.
        with request_scope() as request:
            try:
                return original_forward(*args, **kwargs)
            finally:
                request.close()

    def denoise_step(
        this: Any, input_batch: Any, *, states: Sequence[Any] | None = None, **kwargs: Any
    ) -> Any:
        active = list(states if states is not None else input_batch.states)
        try:
            return original_denoise(input_batch, states=states, **kwargs)
        except BaseException:
            for state in active:
                close_state(state)
            raise

    def step_scheduler(this: Any, state: Any, noise_pred: torch.Tensor, **kwargs: Any) -> None:
        session = state.extra.get(_H3_SESSION)
        if session is None:
            close_state(state)
            raise RuntimeError("MiniMax H3 request has no session when the scheduler advances")
        try:
            session.advance_scheduler(state, upstream)
        except BaseException:
            close_state(state)
            raise

    def post_decode(this: Any, state: Any, **kwargs: Any) -> Any:
        session = state.extra.get(_H3_SESSION)
        if session is None:
            close_state(state)
            raise RuntimeError("MiniMax H3 request has no session when decoding")
        try:
            session.finish(state)
            from furiosa_opt_vllm.diffusion.minimax_h3.runner import predecoded

            with predecoded(session.decoded(), session._device):
                return original_decode(state, **kwargs)
        finally:
            close_state(state)

    pipeline.prepare_encode = MethodType(prepare_encode, pipeline)
    pipeline.forward = MethodType(forward, pipeline)
    pipeline.denoise_step = MethodType(denoise_step, pipeline)
    pipeline.step_scheduler = MethodType(step_scheduler, pipeline)
    pipeline.post_decode = MethodType(post_decode, pipeline)


def close_state(state: Any) -> None:
    session = state.extra.pop(_H3_SESSION, None)
    if session is not None:
        session.close()
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as upstream

    transformer = state.extra.get(upstream._STEP_TRANSFORMER)
    close_request = getattr(transformer, "close_request", None)
    if close_request is not None:
        close_request()
    request = state.extra.pop(_H3_REQUEST, None)
    if request is not None:
        request.close()
