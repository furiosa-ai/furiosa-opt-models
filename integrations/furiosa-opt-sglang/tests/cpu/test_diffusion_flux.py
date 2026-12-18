"""SGLang Diffusion's `FluxPipeline` reaches each engine call through the arguments its stages pass
the components, one batch row per call, and reads back what the components return."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("sglang.multimodal_gen")

from diffusers import FlowMatchEulerDiscreteScheduler
from sglang.multimodal_gen.configs.pipeline_configs.flux import FluxPipelineConfig
from sglang.multimodal_gen.runtime.pipelines_core.stages import base

from furiosa_opt_sglang.diffusion import flux


class Engine:
    """An engine pipeline that records its calls and answers with values of their shapes."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.schedules: list[list[float]] = []

    def pooled(self, ids: np.ndarray) -> np.ndarray:
        self.calls.append(("pooled", (ids,)))
        return np.full(768, float(ids[0]), dtype=np.float32)

    def prompt(self, ids: np.ndarray) -> np.ndarray:
        self.calls.append(("prompt", (ids,)))
        return np.full((512, 4096), float(ids[0]), dtype=np.float32)

    def schedule(
        self, timesteps: list[float], prompt: torch.Tensor, pooled: torch.Tensor, guidance: float
    ) -> int:
        self.calls.append(("schedule", (timesteps, prompt, pooled, guidance)))
        self.schedules.append(timesteps)
        return len(self.schedules) - 1

    def scheduled_velocity(
        self, id: int, latents: torch.Tensor, timestep: float
    ) -> np.ndarray | None:
        self.calls.append(("scheduled_velocity", (id, latents, timestep)))
        if timestep not in self.schedules[id]:
            return None
        return np.ones_like(latents.numpy())

    def decode(self, latents: torch.Tensor) -> np.ndarray:
        self.calls.append(("decode", (latents,)))
        return np.full((3, 1024, 1024), float(latents[0, 0, 0]), dtype=np.float32)


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> FluxPipelineConfig:
    config = FluxPipelineConfig()
    config.dit_config.update_model_arch({"in_channels": 64})
    config.vae_config.update_model_arch({"block_out_channels": [128, 256, 512, 512]})
    config.vae_config.post_init()
    server_args = SimpleNamespace(pipeline_config=config, comfyui_mode=False)
    monkeypatch.setattr(base, "get_global_server_args", lambda: server_args)
    return config


def test_components_answer_as_the_framework_reads_them() -> None:
    engine = Engine()
    clip = flux.ClipEncoder(engine, {"hidden_size": 768})  # pyright: ignore[reportArgumentType]
    t5 = flux.T5Encoder(engine, {"d_model": 4096})  # pyright: ignore[reportArgumentType]
    vae = flux.Vae(engine, {"scaling_factor": 0.3611})  # pyright: ignore[reportArgumentType]
    assert clip.config.hidden_size == 768
    assert [*clip.parameters()] == []
    assert clip.dtype == torch.bfloat16
    assert vae.dtype == torch.float32

    pooled = clip(input_ids=torch.tensor([[1] * 77, [2] * 77]), output_hidden_states=True)
    assert pooled.pooler_output.shape == (2, 768)
    assert pooled.pooler_output[1, 0] == 2
    rows = t5(input_ids=torch.tensor([[3] * 512]), output_hidden_states=True)
    assert rows.last_hidden_state.shape == (1, 512, 4096)
    assert rows.pooler_output is None
    image = vae.decode(torch.full((1, 16, 128, 128), 0.5, dtype=torch.bfloat16))
    assert image.shape == (1, 3, 1024, 1024)
    assert [name for name, _ in engine.calls] == ["pooled", "pooled", "prompt", "decode"]
    ids = engine.calls[0][1][0]
    assert isinstance(ids, np.ndarray) and ids.dtype == np.int32


def test_denoising_steps_each_row_through_its_schedule(config: FluxPipelineConfig) -> None:
    engine = Engine()
    transformer = flux.Transformer(engine, {})  # pyright: ignore[reportArgumentType]
    scheduler = FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(4)
    latents = torch.zeros(2, flux.IMAGE_ROWS, flux.LATENT, dtype=torch.bfloat16)
    pooled = torch.stack([torch.full((768,), 1.0), torch.full((768,), 2.0)])
    batch = SimpleNamespace(
        do_classifier_free_guidance=False,
        latents=latents,
        raw_latent_shape=latents.shape,
        prompt_embeds=[pooled, torch.zeros(2, 512, 4096)],
        pooled_embeds=[pooled],
        timesteps=scheduler.timesteps,
        scheduler=scheduler,
        height=1024,
        width=1024,
        is_warmup=True,
    )
    stage = flux.DenoisingStage(transformer, scheduler)
    out = stage.forward(batch, base.get_global_server_args())  # pyright: ignore[reportArgumentType]

    schedules = [args for name, args in engine.calls if name == "schedule"]
    assert len(schedules) == 2
    expected = [float(t) / 1000 for t in scheduler.timesteps]
    assert schedules[0][0] == pytest.approx(expected)
    assert schedules[1][2][0] == 2
    assert schedules[0][3] == config.embedded_cfg_scale
    steps = [args for name, args in engine.calls if name == "scheduled_velocity"]
    assert [(id, step) for id, _, step in steps[:2]] == [(0, expected[0]), (1, expected[0])]
    assert len(steps) == 2 * len(expected)
    # Each Euler step moves the latents by the step's sigma difference times the unit velocity.
    assert out.latents.shape == (2, 16, 128, 128)
    assert float(out.latents.float().mean()) == pytest.approx(-1.0, abs=1e-2)


def test_denoising_refuses_what_the_engine_does_not_compute(config: FluxPipelineConfig) -> None:
    del config
    transformer = flux.Transformer(Engine(), {})  # pyright: ignore[reportArgumentType]
    stage = flux.DenoisingStage(transformer, None)
    small = SimpleNamespace(
        do_classifier_free_guidance=False, latents=torch.zeros(1, 1024, flux.LATENT)
    )
    with pytest.raises(NotImplementedError, match="1024x1024"):
        _ = stage.forward(small, base.get_global_server_args())  # pyright: ignore[reportArgumentType]
    guided = SimpleNamespace(do_classifier_free_guidance=True)
    with pytest.raises(NotImplementedError, match="negative prompt"):
        _ = stage.forward(guided, base.get_global_server_args())  # pyright: ignore[reportArgumentType]
