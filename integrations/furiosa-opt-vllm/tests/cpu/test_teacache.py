"""The H3 TeaCache hook runs as a pure framework policy over `Denoiser::{embed, blocks, head}`."""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import cast, final

import pytest
import torch
from torch import nn
from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook, apply_teacache_hook
from vllm_omni.diffusion.cache.teacache.state import TeaCacheState
from vllm_omni.diffusion.hooks import HookRegistry

import furiosa_opt_models as engine
from furiosa_opt_vllm.diffusion import inputs as h3_inputs
from furiosa_opt_vllm.diffusion import teacache
from furiosa_opt_vllm.diffusion.adapter import TransformerAdapter

_REAL_FROM_DLPACK = engine.Tensor.from_dlpack


@final
class FakeTensor:
    """Device-tier test double supporting `to_device(out=...)` and `to_host` without an NPU."""

    def __init__(self, value: torch.Tensor, *, on: object | None = None) -> None:
        self.value = value
        self.on = on

    def to_device(self, device: object, out: object = None) -> object:
        if out is not None:
            assert isinstance(out, FakeTensor) and out.on is device
            _ = out.value.copy_(self.value)
            return SimpleNamespace(wait=lambda: None)
        return FakeTensor(self.value.clone(), on=device)

    def to_host(self, device: object) -> engine.Tensor[engine.host.Dram]:
        assert self.on is device
        return _REAL_FROM_DLPACK(self.value)


@final
class FakeStep:
    """Minimal `PreparedStep` stand-in returning the head's output directly."""

    def prompt(self) -> tuple[bytes, bytes]:
        return b"", b""

    def input(self, _device: object) -> object:
        return object()

    def to_device(self, _device: object) -> object:
        return object()

    def select(self, output: SimpleNamespace, device: object) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_dlpack(output.video.to_host(device)),
            torch.from_dlpack(output.audio.to_host(device)),
        )


@pytest.fixture(autouse=True)
def fake_operands(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the framework TeaCache policy from H3 metadata parsing and NPU transfers."""
    monkeypatch.setattr(h3_inputs, "transformer_inputs", lambda **_: FakeStep())
    monkeypatch.setattr(engine.Tensor, "from_dlpack", staticmethod(FakeTensor))


def test_decisions_match_stock_and_skip_tail_blocks() -> None:
    """Pure framework TeaCache matches stock decisions and skips `blocks[1:]` on cached steps."""
    configuration = TeaCacheConfig(transformer_type="MiniMaxH3DiTModel")
    stock = TeaCacheHook(configuration)
    native = Component()
    pipeline = MiniMaxH3Pipeline(native)
    apply_teacache_hook(pipeline.transformer, configuration)
    teacache.adopt(pipeline)
    registry = HookRegistry.get_or_create(pipeline.transformer)
    hook = registry.get_hook("teacache")
    assert isinstance(hook, teacache.Hook)

    state = TeaCacheState()
    base = torch.randn(4, 6, 5376, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    steps = [0.01, 0.02, 0.03, 0.05, 0.08, 0.02, 0.03, 0.06, 0.1, 0.012, 0.04]
    scales = itertools.accumulate(steps, lambda scale, step: scale * (1 + step), initial=1.0)
    last_residual: torch.Tensor | None = None
    for scale in scales:
        probe = (base.float() * scale).to(torch.bfloat16)
        expected = stock._should_compute_full_transformer(state, probe)  # pyright: ignore[reportPrivateUsage]
        native.next_probe = probe
        video, _ = pipeline.transformer()
        ran_tail = native.tail_calls[-1]
        assert ran_tail == expected
        assert (
            cast(TeaCacheState, hook.state_manager.get_state()).accumulated_rel_l1_distance
            == state.accumulated_rel_l1_distance
        )
        if expected:
            last_residual = (probe + native.delta) - probe
            torch.testing.assert_close(video, (probe + native.delta).float())
        else:
            assert last_residual is not None
            torch.testing.assert_close(video, (probe + last_residual).float())
        state.previous_modulated_input = probe
        state.cnt += 1
    assert native.prompts == 1
    assert True in native.tail_calls[1:] and False in native.tail_calls[1:]


def test_failure_and_new_generation() -> None:
    """Mid-step failures keep `cnt` unchanged and invalidate the anchor; reset needs no engine."""
    native = Component()
    pipeline = MiniMaxH3Pipeline(native)
    configuration = TeaCacheConfig(transformer_type="MiniMaxH3DiTModel", rel_l1_thresh=1e9)
    apply_teacache_hook(pipeline.transformer, configuration)
    teacache.adopt(pipeline)
    registry = HookRegistry.get_or_create(pipeline.transformer)
    hook = registry.get_hook("teacache")
    assert isinstance(hook, teacache.Hook)

    base = torch.ones((4, 2, 8), dtype=torch.bfloat16)
    native.delta = torch.full_like(base, 0.25)
    native.next_probe = base
    _ = pipeline.transformer()
    _ = pipeline.transformer()
    assert native.tail_calls == [True, False]
    state = cast(TeaCacheState, hook.state_manager.get_state())
    assert state.cnt == 2

    # Force a full compute on step 3 that fails inside blocks[1].
    configuration.rel_l1_thresh = 0.0
    native.fail_tail = True
    with pytest.raises(LookupError, match="tail block failure"):
        _ = pipeline.transformer()
    assert state.cnt == 2

    # Recovery must recompute full blocks because the failed step cleared the anchor.
    configuration.rel_l1_thresh = 1e9
    native.fail_tail = False
    _ = pipeline.transformer()
    assert native.tail_calls[-1] is True
    assert state.cnt == 3
    assert state.accumulated_rel_l1_distance == 0.0

    # Resetting the hook clears framework state with zero engine calls.
    registry.reset_hook("teacache")
    _ = pipeline.transformer()
    assert native.tail_calls[-1] is True
    assert cast(TeaCacheState, hook.state_manager.get_state()).cnt == 1


@final
class Component:
    """Stateless `Denoiser` test double exposing `embed()`, `blocks()`, and `head()`."""

    def __init__(self) -> None:
        self.next_probe = torch.zeros((4, 6, 5376), dtype=torch.bfloat16)
        self.delta = torch.full((4, 6, 5376), 0.5, dtype=torch.bfloat16)
        self.fail_tail = False
        self.tail_calls: list[bool] = []
        self._ran_tail = False
        self.prompts = 0

    def metadata(self, _input: object) -> SimpleNamespace:
        self.prompts += 1
        return SimpleNamespace(to_device=lambda _device: object())

    def forward(self, _npu: object, _step: object, _metadata: object) -> object:
        raise AssertionError("TeaCache hook must compose embed -> blocks -> head")

    def embed(self) -> SimpleNamespace:
        def _embed(device: object, _step: object, _metadata: object) -> tuple[FakeTensor, object]:
            self._ran_tail = False
            return FakeTensor(torch.zeros_like(self.next_probe), on=device), object()

        return SimpleNamespace(forward=_embed)

    def blocks(self) -> list[SimpleNamespace]:
        def _block0(
            device: object, _hidden: FakeTensor, _time: object, _metadata: object
        ) -> FakeTensor:
            return FakeTensor(self.next_probe.clone(), on=device)

        def _block1(
            device: object, hidden: FakeTensor, _time: object, _metadata: object
        ) -> FakeTensor:
            if self.fail_tail:
                raise LookupError("tail block failure")
            self._ran_tail = True
            return FakeTensor((hidden.value + self.delta).to(torch.bfloat16), on=device)

        return [SimpleNamespace(forward=_block0), SimpleNamespace(forward=_block1)]

    def head(self) -> SimpleNamespace:
        def _head(
            device: object, hidden: FakeTensor, _time: object, _metadata: object
        ) -> SimpleNamespace:
            self.tail_calls.append(self._ran_tail)
            return SimpleNamespace(
                video=FakeTensor(hidden.value.float(), on=device),
                audio=FakeTensor(torch.tensor([[2.0]], dtype=torch.float32), on=device),
            )

        return SimpleNamespace(forward=_head)


class MiniMaxH3DiTModel(nn.Module):
    """An architecture marker without upstream code or weights."""


@final
class MiniMaxH3Pipeline(nn.Module):
    def __init__(self, component: Component) -> None:
        super().__init__()
        self.partition = "fl2va"
        self.transformer = TransformerAdapter(component, MiniMaxH3DiTModel(), object())
