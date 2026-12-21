"""Translate vLLM Omni H3 requests to one Engine-owned generation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, cast, final

import torch
from torch import nn
from typing_extensions import override
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError

from ..generation import PipelineAdapter

if TYPE_CHECKING:
    from vllm_omni.diffusion.worker.utils import InputBatch, StepRequestState
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    import furiosa_opt_engine as engine


class _Frames:
    """Publish completed Engine frames through Omni's vLLM MP4 consumer."""

    chunk_value_range = (0.0, 1.0)

    def decode_with_chunks(
        self, z: torch.Tensor, *, on_chunk: Callable[[torch.Tensor], None]
    ) -> None:
        on_chunk(z)


@final
class H3Pipeline(PipelineAdapter):
    """Omni owns request translation and media delivery; Rust owns model execution."""

    supports_step_execution: ClassVar[bool] = True

    def __init__(
        self,
        owner: engine.diffusion.Pipeline,
        presentation: nn.Module,
        config: OmniDiffusionConfig,
    ) -> None:
        super().__init__(owner)
        self.profile = cast("engine.diffusion.H3Profile", owner.profile)
        object.__setattr__(self, "presentation", presentation)
        self.od_config = config

    @override
    def forward(self, batch: DiffusionRequestBatch) -> DiffusionOutput:
        return self._present(self.generate(self._request(batch)), batch.sampling_params)

    def _request(self, batch: DiffusionRequestBatch) -> engine.diffusion.GenerationRequest:
        from vllm_omni.diffusion.cancellation import check_request_cancellation
        from vllm_omni.diffusion.models.minimax_h3.continuation import (
            plan_continuation_windows,
            resolve_continuation,
        )
        from vllm_omni.diffusion.models.minimax_h3.latent_upscaler import (
            parse_minimax_h3_latent_refine_request,
        )
        from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
            MiniMaxH3Pipeline as FrameworkPipeline,
        )
        from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
            prepare_encoder_inputs,
        )
        from vllm_omni.model_executor.models.minimax_h3.preprocessing import (
            build_minimax_h3_presentation,
        )

        import furiosa_opt_engine as engine

        check_request_cancellation()
        if len(batch.prompts) != 1:
            raise OmniClientError("MiniMax H3 supports one request at a time")
        params = batch.sampling_params
        extra = params.extra_args or {}
        additional = self.od_config.additional_config or {}
        # These require a different model/geometry, not another execution of the loaded profile.
        for name in ("latent_upscale",):
            if extra.get(name) not in (None, False, "full"):
                raise OmniClientError(f"MiniMax H3 fixed T2VA does not support {name}")
        raw = batch.prompts[0]
        media_inputs = (raw.get("multi_modal_data") or {}) if isinstance(raw, dict) else {}
        if not isinstance(media_inputs, Mapping):
            raise OmniClientError("MiniMax H3 source media must be a mapping")
        if any(
            value is not None and not (isinstance(value, (list, tuple, dict)) and not value)
            for value in media_inputs.values()
        ):
            raise OmniClientError(
                "MiniMax H3 fixed T2VA does not accept source media or editing inputs"
            )
        information = (raw.get("additional_information") or {}) if isinstance(raw, dict) else {}
        if not isinstance(information, Mapping):
            raise OmniClientError("MiniMax H3 additional information must be a mapping")
        payload = information.get("encoder_output")
        external = FrameworkPipeline._extract_text_conditioning(raw)
        prepared = None
        if isinstance(payload, dict) and "kv_metadata" in payload:
            media = FrameworkPipeline._extract_encoder_conditioning(raw)
            task = extra.get("task", media.task)
            if task != media.task:
                raise OmniClientError("MiniMax H3 encoder task does not match the request")
        else:
            task = extra.get("task", "t2va")
            prepared = prepare_encoder_inputs(raw, params, task=task)
            media = prepared.media
        if task != "t2va":
            raise OmniClientError("MiniMax H3 fixed profile serves task=t2va only")
        for name in (
            "visual_condition",
            "audio_condition",
            "video_edit_clean_rows",
            "audio_edit_clean_rows",
            "video_edit",
            "audio_edit",
        ):
            value = getattr(media, name, None)
            if value is not None and not (isinstance(value, torch.Tensor) and value.numel() == 0):
                raise OmniClientError(
                    "MiniMax H3 fixed T2VA does not accept source media or editing inputs"
                )
        shape = (media.height, media.width, media.num_frames)
        _, _, frames_count, height, width = self.profile.output_shape
        if shape != (height, width, frames_count) or (media.latent_t, media.audio_t) != (
            self.profile.noise_shapes[0][2],
            self.profile.noise_shapes[1][1],
        ):
            raise OmniClientError("MiniMax H3 requires 1344x768 and 124 frames")
        continuation = resolve_continuation(
            extra, task=task, step_execution=bool(self.od_config.step_execution)
        )
        prompts = extra.get("continuation_prompts")
        if continuation is not None:
            windows = plan_continuation_windows(media.num_frames, *continuation)
            if len(windows) != 1 or windows[0].end - windows[0].start != frames_count:
                raise OmniClientError(
                    "MiniMax H3 fixed profile requires one full continuation window"
                )
            if prompts is not None:
                if (
                    not isinstance(prompts, list)
                    or len(prompts) != 1
                    or not isinstance(prompts[0], str)
                    or not prompts[0].strip()
                ):
                    raise OmniClientError("MiniMax H3 requires one nonempty continuation prompt")
                if prepared is None or external is not None:
                    raise OmniClientError("continuation_prompts requires a local text presentation")
                prepared = replace(prepared, prompt=prompts[0])
        elif prompts is not None:
            raise OmniClientError("continuation_prompts requires continuation mode")
        if params.num_outputs_per_prompt != 1:
            raise OmniClientError("MiniMax H3 supports one output per prompt")
        text_input: dict[str, Any] = {}
        if external is not None:
            text_input = {
                "encoded_prompt": engine.HostTensor.from_dlpack(
                    external.hidden_states.detach().cpu()
                ),
                "token_tags": external.token_tags.detach().cpu().tolist(),
            }
        else:
            assert prepared is not None
            ids, _ = build_minimax_h3_presentation(
                self.presentation.tokenizer,
                prompt=prepared.prompt,
                task=task,
                condition_labels=prepared.condition_labels,
                image_grid_thw=None,
                video_grid_thw=None,
                video_timestamps=prepared.video_timestamps,
                merge_size=int(self.presentation.processor.image_processor.merge_size),
            )
            text_input = {"tokens": ids.tolist()}
        seed = int(params.seed if params.seed is not None else 42)
        video_noise, audio_noise = seeded_noise(self.profile.noise_shapes, seed)
        refine = parse_minimax_h3_latent_refine_request(
            extra.get("latent_refine", additional.get("latent_refine"))
        )
        if refine is not None and continuation is not None:
            raise OmniClientError("MiniMax H3 refinement does not support continuation")
        cache: dict[str, Any] = {}
        if self.od_config.cache_backend == "tea_cache":
            config = self.od_config.cache_config or {}
            get = (
                config.get if isinstance(config, dict) else lambda name: getattr(config, name, None)
            )
            cache = {"cache_enabled": True}
            if get("rel_l1_thresh") is not None:
                cache["cache_threshold"] = get("rel_l1_thresh")
            if get("coefficients") is not None:
                cache["cache_coefficients"] = get("coefficients")

        accepted = engine.diffusion.GenerationRequest.h3(
            engine.HostTensor.from_dlpack(video_noise),
            engine.HostTensor.from_dlpack(audio_noise),
            num_inference_steps=params.num_inference_steps
            if params.num_inference_steps is not None
            else self.profile.steps,
            video_shift=extra.get("flow_shift"),
            audio_shift=extra.get("audio_flow_shift"),
            solver=extra.get("sampler", "euler"),
            refine=refine.strength if refine is not None else None,
            retain_trajectory=params.return_trajectory_latents,
            **cache,
            **text_input,
        )
        return accepted

    def _present(
        self, output: engine.diffusion.GenerationOutput, params: OmniDiffusionSamplingParams
    ) -> DiffusionOutput:
        from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
            get_minimax_h3_post_process_func,
        )

        extra = params.extra_args or {}
        _, _, _, height, width = self.profile.output_shape
        fps, sample_rate = self.profile.rates
        video = torch.from_numpy(output.video)
        if output.audio is None:
            raise OmniClientError("MiniMax H3 engine result did not include audio")
        audio = torch.from_numpy(output.audio)
        if extra.get("preencode_mp4"):
            from vllm_omni.diffusion.utils.chunked_video import decode_to_mp4
            from vllm_omni.diffusion.utils.media_utils import (
                normalize_preencode_batch_frames,
                normalize_video_codec_options,
            )

            [payload] = decode_to_mp4(
                _Frames(),
                video,
                fps=fps,
                audio_waveforms=[audio[0].numpy()],
                audio_sample_rate=sample_rate,
                batch_frames=normalize_preencode_batch_frames(
                    extra.get("preencode_batch_frames", 17)
                ),
                video_codec_options=normalize_video_codec_options(
                    extra.get("video_codec_options", {"preset": "ultrafast", "threads": "0"})
                ),
                crop=(height, width),
            )
            return DiffusionOutput(
                output=(payload, None),
                post_process_func=get_minimax_h3_post_process_func(self.od_config),
            )
        frames = (
            video.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 4, 1).contiguous()
        )
        return DiffusionOutput(
            output=(frames, audio),
            video_output_index=0,
            post_process_func=get_minimax_h3_post_process_func(self.od_config),
        )

    def prepare_encode(self, state: StepRequestState, **kwargs: Any) -> StepRequestState:
        from vllm_omni.diffusion.request import OmniDiffusionRequest

        del kwargs
        extra = state.sampling.extra_args or {}
        if getattr(state.sampling, "quality", None) == "high":
            raise OmniClientError("MiniMax H3 step execution does not support quality=high")
        if (
            extra.get(
                "latent_refine", (self.od_config.additional_config or {}).get("latent_refine")
            )
            is not None
        ):
            raise OmniClientError("MiniMax H3 step execution does not support latent_refine")
        self.cancel_request(state)
        batch = DiffusionRequestBatch(
            [
                OmniDiffusionRequest(
                    prompt=state.prompt, sampling_params=state.sampling, request_id=state.request_id
                )
            ]
        )
        session = self.begin(self._request(batch))
        try:
            state.timesteps = torch.tensor(session.timesteps, dtype=torch.float32)
            state.step_index = 0
            state.latents = torch.from_numpy(session.latents.video_rows)
            state.do_true_cfg = False
            self.install_session(state, session)
        except BaseException:
            session.cancel()
            raise
        return state

    def denoise_step(
        self,
        input_batch: InputBatch,
        *,
        states: list[StepRequestState] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        batch = list(states if states is not None else input_batch.states)
        if len(batch) != 1:
            raise OmniClientError("MiniMax H3 step execution requires one request")
        state = batch[0]
        try:
            prediction = self.session(state).predict(checkpoint=self.checkpoint)
            return torch.from_numpy(prediction.video_velocity)
        except BaseException:
            self.cancel_request(state)
            raise

    def step_scheduler(
        self, state: StepRequestState, noise_pred: torch.Tensor, **kwargs: Any
    ) -> None:
        del kwargs
        session = self.session(state)
        try:
            if noise_pred.ndim != 2:
                raise OmniClientError("MiniMax H3 step scheduler requires one video velocity")
            completed, _ = session.advance(
                noise_pred.detach().float().cpu().contiguous().numpy(),
                checkpoint=self.checkpoint,
            )
            state.latents = torch.from_numpy(session.latents.video_rows)
            state.step_index = completed
        except BaseException:
            self.cancel_request(state)
            raise

    def post_decode(self, state: StepRequestState, **kwargs: Any) -> DiffusionOutput:
        del kwargs
        session = self.session(state)
        try:
            return self._present(session.decode(checkpoint=self.checkpoint), state.sampling)
        finally:
            self.cancel_request(state)


def seeded_noise(
    shapes: tuple[tuple[int, ...], tuple[int, ...]], seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep Omni's independent, identically seeded CPU streams for the two modalities."""
    video = torch.randn(
        shapes[0], generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32
    )
    audio = torch.randn(
        shapes[1], generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32
    )
    return video, audio
