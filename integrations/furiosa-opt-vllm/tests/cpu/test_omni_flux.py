"""vLLM-Omni's `FluxPipeline` reaches each engine call through the arguments it passes its
components, one batch row per call, and reads back what the components return."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from furiosa_opt_vllm.omni import flux


class Engine:
    """An engine pipeline that records its calls and answers with values of their shapes."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def pooled(self, ids: np.ndarray) -> np.ndarray:
        self.calls.append(("pooled", (ids,)))
        return np.full(768, float(ids[0]), dtype=np.float32)

    def prompt(self, ids: np.ndarray) -> np.ndarray:
        self.calls.append(("prompt", (ids,)))
        return np.full((512, 4096), float(ids[0]), dtype=np.float32)

    def velocity(
        self,
        latents: torch.Tensor,
        prompt: torch.Tensor,
        pooled: torch.Tensor,
        timestep: float,
        guidance: float,
    ) -> np.ndarray:
        self.calls.append(("velocity", (latents, prompt, pooled, timestep, guidance)))
        return latents.numpy() * 2

    def schedule(self, timesteps: list[float], pooled: torch.Tensor, guidance: float) -> None:
        self.calls.append(("schedule", (timesteps, pooled, guidance)))

    def decode(self, latents: torch.Tensor) -> np.ndarray:
        self.calls.append(("decode", (latents,)))
        return np.full((3, 1024, 1024), float(latents[0, 0, 0]), dtype=np.float32)


class Pipeline(nn.Module):
    """The components' places in the framework's pipeline, as skeletons."""

    def __init__(self) -> None:
        super().__init__()
        self.text_encoder = nn.Linear(1, 1)
        self.text_encoder_2 = nn.Linear(1, 1)
        self.transformer = nn.Linear(1, 1)
        self.vae = nn.Linear(1, 1)
        self.vae.config = SimpleNamespace(scaling_factor=0.3611, shift_factor=0.1159)
        self.weights_sources = [
            SimpleNamespace(prefix="transformer."),
            SimpleNamespace(prefix="text_encoder_2."),
        ]

    def forward(self, batch: SimpleNamespace) -> list[tuple[int, int]]:
        return [(r.sampling_params.width, r.sampling_params.height) for r in batch.requests]

    def diffuse(
        self,
        pooled_prompt_embeds: torch.Tensor,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        guidance: torch.Tensor,
    ) -> torch.Tensor:
        """The framework's loop, passing the transformer each step's `timestep` as it does."""
        for t in timesteps:
            timestep = t.expand(latents.shape[0]).to(dtype=latents.dtype)
            _ = self.transformer(
                hidden_states=latents,
                encoder_hidden_states=torch.zeros(latents.shape[0], 512, 4096),
                pooled_projections=pooled_prompt_embeds,
                timestep=timestep / 1000,
                guidance=guidance,
            )
        return latents


@pytest.fixture
def composed() -> tuple[Pipeline, Engine]:
    engine = Engine()
    pipeline = flux.compose(Pipeline(), engine)  # pyright: ignore[reportArgumentType]
    assert isinstance(pipeline, Pipeline)
    return pipeline, engine


def test_components_answer_as_the_framework_reads_them(
    composed: tuple[Pipeline, Engine],
) -> None:
    pipeline, engine = composed
    assert pipeline.weights_sources == []
    # The framework reads the VAE's config from its skeleton and casts encoder outputs.
    assert pipeline.vae.config.scaling_factor == 0.3611
    assert pipeline.text_encoder.dtype == torch.bfloat16
    assert pipeline.transformer.in_channels == 64
    assert pipeline.transformer.guidance_embeds

    ids = torch.tensor([[1] * 77, [2] * 77])
    pooled = pipeline.text_encoder(ids, output_hidden_states=False).pooler_output
    assert pooled.shape == (2, 768)
    assert pooled[1, 0] == 2

    t5 = pipeline.text_encoder_2(torch.tensor([[3] * 512]))[0]
    assert t5.shape == (1, 512, 4096)

    latents = torch.randn(2, 4096, 64, dtype=torch.bfloat16)
    velocity = pipeline.transformer(
        hidden_states=latents,
        timestep=torch.tensor([0.5, 0.5]),
        guidance=torch.tensor([3.5]).expand(2),
        pooled_projections=pooled,
        encoder_hidden_states=torch.zeros(2, 512, 4096, dtype=torch.bfloat16),
        txt_ids=torch.zeros(512, 3),
        img_ids=torch.zeros(4096, 3),
        joint_attention_kwargs={},
        return_dict=False,
    )[0]
    assert velocity.dtype == torch.bfloat16
    assert torch.equal(velocity, (latents.float() * 2).to(torch.bfloat16))
    steps = [call for name, call in engine.calls if name == "velocity"]
    assert [(step[3], step[4]) for step in steps] == [(0.5, 3.5), (0.5, 3.5)]
    assert all(step[0].dtype == torch.float32 for step in steps)

    image = pipeline.vae.decode(torch.full((1, 16, 128, 128), 0.25), return_dict=False)[0]
    assert image.shape == (1, 3, 1024, 1024)
    assert image[0, 0, 0, 0] == 0.25


def test_transformer_refuses_another_resolution(composed: tuple[Pipeline, Engine]) -> None:
    pipeline, _ = composed
    with pytest.raises(NotImplementedError, match="1024x1024"):
        _ = pipeline.transformer(
            hidden_states=torch.zeros(1, 1024, 64),
            timestep=torch.tensor([0.5]),
            guidance=torch.tensor([3.5]),
            pooled_projections=torch.zeros(1, 768),
            encoder_hidden_states=torch.zeros(1, 512, 4096),
        )


def request(request_id: str, side: int | None) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id, sampling_params=SimpleNamespace(height=side, width=side)
    )


def test_pipeline_warms_up_at_the_engine_size_and_refuses_others(
    composed: tuple[Pipeline, Engine],
) -> None:
    pipeline, _ = composed
    # The framework's warmup asks for 512x512; the engine computes 1024x1024 alone.
    warmup = SimpleNamespace(requests=[request("dummy_req_id", 512)])
    assert pipeline.forward(warmup) == [(1024, 1024)]
    served = SimpleNamespace(requests=[request("a", None), request("b", 1024)])
    assert pipeline.forward(served) == [(None, None), (1024, 1024)]
    with pytest.raises(NotImplementedError, match="1024x1024 images, not 768x768"):
        _ = pipeline.forward(SimpleNamespace(requests=[request("c", 768)]))


def test_diffusion_schedules_each_row_at_the_timesteps_the_transformer_receives(
    composed: tuple[Pipeline, Engine],
) -> None:
    pipeline, engine = composed
    latents = torch.randn(2, 4096, 64, dtype=torch.bfloat16)
    pooled = torch.randn(2, 768, dtype=torch.bfloat16)
    timesteps = torch.tensor([1000.0, 987.3, 501.25, 3.1])
    guidance = torch.full([1], 3.5).expand(2)
    _ = pipeline.diffuse(pooled, latents, timesteps, guidance)
    schedules = [call for name, call in engine.calls if name == "schedule"]
    assert [scale for _, _, scale in schedules] == [3.5, 3.5]
    for (steps, row, _), expected in zip(schedules, pooled, strict=True):
        assert torch.equal(torch.as_tensor(row), expected.float())
        velocities = [call for name, call in engine.calls if name == "velocity"]
        assert sorted({timestep for *_, timestep, _ in velocities}) == sorted(steps)
