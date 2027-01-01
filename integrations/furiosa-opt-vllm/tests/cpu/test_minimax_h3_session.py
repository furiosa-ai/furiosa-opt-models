"""Request ownership and scheduler lifecycle for H3 device execution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from furiosa_opt_vllm.diffusion.minimax_h3 import text_ids
from furiosa_opt_vllm.diffusion.minimax_h3.session import (
    _H3_REQUEST,
    _H3_SESSION,
    H3RequestSession,
    close_state,
    record_condition,
    request_scope,
)


class Solver:
    def __init__(self, name: str = "euler") -> None:
        self.name = name
        self.sigmas = (1.0, 0.5, 0.0)
        self.step_index = 0


class Branch:
    def __init__(self, *, update: bool = True, audio_update: bool = True) -> None:
        self.update_mask = torch.full((37_296,), update, dtype=torch.bool)
        self.audio_update_mask = torch.full((414,), audio_update, dtype=torch.bool)
        self.locked_audio_rows = None


class PinnedH3:
    _STEP_SIGMAS_VIDEO = "video_sigmas"
    _STEP_SIGMAS_AUDIO = "audio_sigmas"
    _STEP_VIDEO_SOLVER = "video_solver"
    _STEP_AUDIO_SOLVER = "audio_solver"
    _STEP_BRANCH = "branch"
    _STEP_COND_ANCHOR = "condition_anchor"
    _STEP_AUDIO_ANCHOR = "audio_anchor"
    _STEP_VIDEO_EDIT = "video_edit"
    _STEP_AUDIO_EDIT = "audio_edit"
    _STEP_SHAPE = "shape"
    _STEP_AUDIO_ROWS = "audio_rows"
    _STEP_AUDIO_NOISE_PRED = "audio_velocity"


def request_state(
    request_id: str,
    *,
    video_solver: Solver | None = None,
    audio_solver: Solver | None = None,
    video_update: bool = True,
    audio_update: bool = True,
    condition_anchor: torch.Tensor | None = None,
    audio_anchor: torch.Tensor | None = None,
    video_edit: object | None = None,
    audio_edit: object | None = None,
    locked_audio_rows: torch.Tensor | None = None,
    latent_upscale: object | None = None,
) -> SimpleNamespace:
    branch = Branch(update=video_update, audio_update=audio_update)
    branch.locked_audio_rows = locked_audio_rows
    shape = {
        "latent_t": 37,
        "latent_h": 48,
        "latent_w": 84,
        "audio_t": 207,
    }
    if latent_upscale is not None:
        shape["latent_upscale"] = latent_upscale
    return SimpleNamespace(
        request_id=request_id,
        step_index=0,
        latents=torch.empty((37_296, 96), dtype=torch.float32),
        extra={
            PinnedH3._STEP_SIGMAS_VIDEO: (1.0, 0.5, 0.0),
            PinnedH3._STEP_SIGMAS_AUDIO: (1.0, 0.5, 0.0),
            PinnedH3._STEP_VIDEO_SOLVER: video_solver or Solver(),
            PinnedH3._STEP_AUDIO_SOLVER: audio_solver or Solver(),
            PinnedH3._STEP_BRANCH: branch,
            PinnedH3._STEP_COND_ANCHOR: condition_anchor,
            PinnedH3._STEP_AUDIO_ANCHOR: audio_anchor,
            PinnedH3._STEP_VIDEO_EDIT: video_edit,
            PinnedH3._STEP_AUDIO_EDIT: audio_edit,
            PinnedH3._STEP_SHAPE: shape,
            PinnedH3._STEP_AUDIO_ROWS: torch.empty((414, 32), dtype=torch.float32),
            PinnedH3._STEP_AUDIO_NOISE_PRED: torch.empty((414, 32)),
        },
    )


def test_sessions_follow_reordered_requests_independently() -> None:
    first_state, second_state = request_state("first"), request_state("second")
    first = H3RequestSession.from_state(first_state, PinnedH3)
    second = H3RequestSession.from_state(second_state, PinnedH3)
    assert first is not second

    # The framework may visit request states in either order; each solver and session follows
    # its own request state instead of a global current-request slot.
    second.step_index = 1
    second.advance_scheduler(second_state, PinnedH3)
    assert second_state.step_index == 1
    assert second_state.extra[PinnedH3._STEP_VIDEO_SOLVER].step_index == 1
    assert first_state.step_index == 0
    assert first_state.extra[PinnedH3._STEP_VIDEO_SOLVER].step_index == 0

    first.step_index = 1
    first.advance_scheduler(first_state, PinnedH3)
    assert first_state.step_index == 1
    assert first_state.extra[PinnedH3._STEP_AUDIO_SOLVER].step_index == 1


@pytest.mark.parametrize(
    "state",
    [
        request_state("multistep", video_solver=Solver("res_multistep")),
        request_state("audio-multistep", audio_solver=Solver("res_multistep")),
        request_state("masked", video_update=False),
        request_state("audio-masked", audio_update=False),
        request_state("anchored", condition_anchor=torch.empty((1, 96))),
        request_state("audio-anchored", audio_anchor=torch.empty((1, 32))),
        request_state("video-edit", video_edit=object()),
        request_state("audio-edit", audio_edit=object()),
        request_state("locked-audio", locked_audio_rows=torch.empty((1, 32))),
        request_state("upscaled", latent_upscale=object()),
    ],
    ids=[
        "video-solver",
        "audio-solver",
        "video-mask",
        "audio-mask",
        "video-anchor",
        "audio-anchor",
        "video-edit",
        "audio-edit",
        "locked-audio",
        "upscale",
    ],
)
def test_unsupported_profiles_are_rejected(state: SimpleNamespace) -> None:
    with pytest.raises(NotImplementedError, match="MiniMax H3 execution"):
        H3RequestSession.from_state(state, PinnedH3)


def test_scheduler_refuses_reordered_steps_and_does_not_consume_audio_noise() -> None:
    state = request_state("ordered")
    session = H3RequestSession.from_state(state, PinnedH3)
    session.step_index = 2

    with pytest.raises(RuntimeError, match="out of order"):
        session.advance_scheduler(state, PinnedH3)
    assert state.step_index == 0

    state.step_index = 0
    session.step_index = 1
    session.advance_scheduler(state, PinnedH3)
    assert PinnedH3._STEP_AUDIO_NOISE_PRED not in state.extra


def test_scheduler_validates_both_solvers_before_advancing_either() -> None:
    state = request_state("atomic")
    session = H3RequestSession.from_state(state, PinnedH3)
    session.step_index = 1
    video_solver = state.extra[PinnedH3._STEP_VIDEO_SOLVER]
    audio_solver = state.extra[PinnedH3._STEP_AUDIO_SOLVER]
    audio_solver.step_index = 1

    with pytest.raises(RuntimeError, match="solver state changed"):
        session.advance_scheduler(state, PinnedH3)

    assert video_solver.step_index == 0
    assert audio_solver.step_index == 1
    assert state.step_index == 0
    assert PinnedH3._STEP_AUDIO_NOISE_PRED in state.extra


def test_failed_native_step_closes_request_session() -> None:
    session = H3RequestSession.from_state(request_state("failed-native-step"), PinnedH3)

    class NativeSession:
        closed = False

        def step(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("native update failed")

        def close(self) -> None:
            self.closed = True

    native = NativeSession()
    session._session = native
    session._device = object()
    step = SimpleNamespace(
        time=torch.tensor([0.0, 0.0]),
        video=torch.empty((1,)),
        audio=torch.empty((1,)),
    )

    with pytest.raises(RuntimeError, match="native update failed"):
        session.step(object(), step)

    assert native.closed
    assert session._session is None
    assert session._device is None


def test_cleanup_releases_only_the_finished_request() -> None:
    first, second = request_state("first"), request_state("second")
    first_session = H3RequestSession.from_state(first, PinnedH3)
    second_session = H3RequestSession.from_state(second, PinnedH3)

    class Session:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    first_device, second_device = Session(), Session()
    first_session._session = first_device
    second_session._session = second_device
    first.extra[_H3_SESSION] = first_session
    second.extra[_H3_SESSION] = second_session

    close_state(first)
    assert first_device.closed
    assert _H3_SESSION not in first.extra
    assert not second_device.closed
    assert second.extra[_H3_SESSION] is second_session


def test_adapter_receives_hbm_condition_through_request_state() -> None:
    from torch import nn

    from furiosa_opt_vllm.diffusion.minimax_h3.runner import Transformer

    handle = object()
    session = object()
    with request_scope() as request:
        record_condition(handle)

    state = SimpleNamespace(extra={_H3_REQUEST: request})
    adapter = Transformer(nn.Identity(), nn.Identity(), object())
    bound = adapter.for_request(session, request)
    assert bound.session is session
    assert bound.h3_request is request
    assert bound.h3_request.condition is handle
    close_state(state)
    assert request.condition is None
    assert _H3_REQUEST not in state.extra


def test_request_adapter_requires_a_session() -> None:
    from torch import nn

    from furiosa_opt_vllm.diffusion.minimax_h3.runner import Transformer

    adapter = Transformer(nn.Identity(), nn.Identity(), object())
    with pytest.raises(ValueError, match="requires a request session"):
        adapter.for_request(None, object())


@pytest.mark.parametrize(
    "tokens",
    [
        torch.tensor([], dtype=torch.int64),
        torch.tensor([-1]),
        torch.tensor([151936]),
    ],
)
def test_text_ids_are_validated_before_hbm_upload(tokens: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="within the vocabulary"):
        text_ids(tokens)


def test_text_ids_are_formatted_before_hbm_upload() -> None:
    assert torch.equal(
        text_ids(torch.tensor([[1, 2]], dtype=torch.int64)),
        torch.tensor([1, 2], dtype=torch.int32),
    )


def test_predecoded_outputs_are_request_scoped_and_read_back_once() -> None:
    from furiosa_opt_vllm.diffusion.minimax_h3.runner import (
        _PREDECODED,
        _read_predecoded,
        predecoded,
    )

    class HbmOutput:
        def __init__(self, values: torch.Tensor) -> None:
            self.values = values
            self.reads = 0

        def to_host(self, device: object) -> torch.Tensor:
            assert device is expected_device
            self.reads += 1
            return self.values

    expected_device = object()
    video = HbmOutput(torch.arange(3, dtype=torch.float32))
    audio = HbmOutput(torch.arange(2, dtype=torch.float32) + 10)
    other_video = HbmOutput(torch.tensor([99.0]))
    other_audio = HbmOutput(torch.tensor([100.0]))

    with predecoded((video, audio), expected_device):
        outer = _PREDECODED.get()
        assert torch.equal(_read_predecoded(0), video.values)
        assert torch.equal(_read_predecoded(1), audio.values)
        with predecoded((other_video, other_audio), expected_device):
            assert torch.equal(_read_predecoded(0), other_video.values)
            assert torch.equal(_read_predecoded(1), other_audio.values)
        assert _PREDECODED.get() is outer

    assert _PREDECODED.get() is None
    with pytest.raises(RuntimeError, match="requires HBM outputs"):
        _read_predecoded(0)
    assert (video.reads, audio.reads, other_video.reads, other_audio.reads) == (1, 1, 1, 1)


def test_h3_vae_outputs_keep_framework_media_layout_without_decoding_latents() -> None:
    from furiosa_opt_vllm.diffusion.minimax_h3.runner import (
        AudioVaeAdapter,
        ChunkedVideoDecoder,
        predecoded,
    )

    class Component:
        pass

    class Skeleton(torch.nn.Module):
        def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
            raise AssertionError("device output must bypass latent denormalization and decode")

        def _revert_decoded_inplace(self, frames: torch.Tensor) -> torch.Tensor:
            return frames + 1

        def _normalize_decoded_frames(self, frames: torch.Tensor) -> torch.Tensor:
            return frames

    class HbmOutput:
        def __init__(self, values: torch.Tensor) -> None:
            self.values = values

        def to_host(self, device: object) -> torch.Tensor:
            assert device is expected_device
            return self.values

    expected_device = object()
    video_values = torch.arange(24, dtype=torch.float32).reshape(1, 3, 2, 2, 2)
    audio_values = torch.arange(12, dtype=torch.float32).reshape(2, 1, 6)
    video = ChunkedVideoDecoder(Component(), Skeleton(), expected_device)
    audio = AudioVaeAdapter(Component(), Skeleton(), expected_device)

    with predecoded((HbmOutput(video_values), HbmOutput(audio_values)), expected_device):
        decoded_video = video.decode_latent(torch.empty(0))
        decoded_audio = audio.decode_latent(torch.empty(0))

    assert torch.equal(decoded_video, video_values + 1)
    assert torch.equal(decoded_audio, audio_values.permute(1, 0, 2))
