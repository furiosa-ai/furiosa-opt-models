"""Shared Engine execution control and native SGLang output presentation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs

if TYPE_CHECKING:
    from furiosa_opt_engine.diffusion import GenerationOutput, GenerationRequest, Pipeline


class GenerationStage(PipelineStage):
    """Map SGLang's progress hook to the common per-request Rust lifecycle."""

    def __init__(self, owner: Pipeline) -> None:
        super().__init__()
        self.owner = owner

    def generate(self, request: GenerationRequest, batch: Req, steps: int) -> GenerationOutput:
        with self.progress_bar(total=steps, batch=batch) as progress:

            def checkpoint(completed: int, total: int) -> None:
                progress.total = total
                progress.update(completed - progress.n)

            return self.owner.generate(request, checkpoint=checkpoint)


def present(output: GenerationOutput, batch: Req, server_args: ServerArgs) -> OutputBatch:
    """Both models publish the same channel-first Engine media and optional payloads."""
    video = server_args.pipeline_config.post_decoding(torch.from_numpy(output.video), server_args)
    trajectory = output.trajectory_latents
    times = output.trajectory_timesteps
    return OutputBatch(
        output=video,
        audio=None if output.audio is None else torch.from_numpy(output.audio),
        audio_sample_rate=output.audio_sample_rate,
        trajectory_latents=None
        if trajectory is None
        else torch.from_numpy(trajectory).swapaxes(0, 1),
        trajectory_timesteps=None if times is None else torch.from_numpy(times),
        metrics=batch.metrics,
        usage=batch.usage,
    )
