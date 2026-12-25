"""vLLM-Omni's code2wav stage on the device: each request's codec frames, which the talker stage
sends as its prompt, decoded into waveform samples by the engine's speech decoder, which the
engine's registry loads as the `Qwen3TTSCode2Wav` architecture.

- The stage's prompt is the frames' codes codebook-major, sixteen codebooks of the request's
  frames, the reference's context frames first; their samples are left out, as vLLM-Omni's
  `Qwen3TTSCode2Wav` leaves them out.
- A request completes in the step that schedules its whole prompt, so the stage holds no cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Final

import numpy as np
import torch
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime import (
    needs_omni_connector,
)
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin

import furiosa_opt_engine as engine
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.omni import stage

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

ARCHITECTURE: Final = "Qwen3TTSCode2Wav"
CONTEXT_FRAMES: Final = 72


class Runner(OmniConnectorModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.async_chunk = bool(getattr(self.model_config, "async_chunk", False))
        # req_id -> its prompt, the frames' codes codebook-major, once the payload arrives.
        self.requests: dict[str, list[int]] = {}
        # req_id -> sliding history of up to 72 previous codec frames `[F, groups]` for async_chunk.
        self.history: dict[str, np.ndarray] = {}
        # req_id -> left_context_size from additional_information when not in local stage payload.
        self.pending_context: dict[str, int] = {}
        self.model_intermediate_buffer: dict[str, dict[str, Any]] = {}
        self.vocoder: engine.Vocoder | None = None
        self.vocoder_weights: engine.Weights | None = None
        if needs_omni_connector(self.model_config):
            self.init_omni_connectors(model_config=self.model_config)

    def load_model(self) -> None:
        location = checkpoint.located(self.model_config, self.vllm_config.load_config.download_dir)
        ckpt = engine.Checkpoint(location.directory)
        vocoder = engine.Vocoder(ckpt, architecture=ARCHITECTURE)
        self.vocoder = vocoder
        self.vocoder_weights = vocoder.load(ckpt, stage.device())

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {}

    def available_memory(self) -> int:
        return 0

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        if config.kv_cache_groups:
            raise ValueError("the speech decoder holds no cache")

    def execute_model(self, scheduler_output: SchedulerOutput) -> OmniModelRunnerOutput:
        vocoder, vocoder_weights = self.vocoder, self.vocoder_weights
        if vocoder is None or vocoder_weights is None:
            raise RuntimeError("load_model must precede execution")
        groups, entries = vocoder.groups, vocoder.entries
        for handle in getattr(scheduler_output, "pending_input_registrations", ()):
            self.register_chunk_recv(handle)
        self.recv_full_payload_inputs(scheduler_output)
        for req_id in scheduler_output.finished_req_ids:
            self.requests.pop(req_id, None)
            self.history.pop(req_id, None)
            self.pending_context.pop(req_id, None)
            self.cleanup_finished_request(req_id)
        for new in scheduler_output.scheduled_new_reqs:
            self.requests[new.req_id] = list(new.prompt_token_ids or ())
            info = deserialize_additional_information(getattr(new, "additional_information", None))
            if isinstance(info, dict):
                ctx = _integer(
                    info.get("meta.left_context_size")
                    or (info.get("meta", {}) if isinstance(info.get("meta"), dict) else {}).get(
                        "left_context_size"
                    )
                    or info.get("left_context_size", 0)
                )
                if ctx > 0:
                    self.pending_context[new.req_id] = ctx
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, prompt in (getattr(cached, "prompt_token_ids", None) or {}).items():
            self.requests[req_id] = list(prompt or ())
        req_ids = list(scheduler_output.num_scheduled_tokens)
        if not req_ids:
            return self.attach_omni_connector_output(empty())
        audio: list[dict[str, object]] = []
        for req_id in req_ids:
            prompt = self.requests.get(req_id, [])
            payload = self.get_local_stage_payload(req_id) or {}
            meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
            if not prompt and isinstance(payload, dict):
                codes_payload = payload.get("codes", {})
                if isinstance(codes_payload, dict):
                    raw = codes_payload.get("audio")
                    if isinstance(raw, torch.Tensor) and raw.numel() > 0:
                        prompt = raw.reshape(-1).tolist()
            if not prompt:
                audio.append(
                    {
                        "model_outputs": torch.zeros(0, dtype=torch.float32),
                        "sr": torch.tensor(vocoder.rate, dtype=torch.int32),
                    }
                )
                continue
            if len(prompt) % groups:
                raise ValueError(
                    f"{req_id}: the prompt holds {len(prompt)} codes, not frames of {groups}"
                )
            codes = np.asarray(prompt, dtype=np.int64).reshape(groups, -1).T
            # Rows of a frame with an entry outside the codebooks are vLLM-Omni's padding.
            codes = codes[((codes >= 0) & (codes < entries)).all(axis=1)]
            if not len(codes):
                audio.append(
                    {
                        "model_outputs": torch.zeros(0, dtype=torch.float32),
                        "sr": torch.tensor(vocoder.rate, dtype=torch.int32),
                    }
                )
                continue
            context = _integer(meta.get("left_context_size", 0))
            if context == 0:
                context = self.pending_context.pop(req_id, 0)
            else:
                self.pending_context.pop(req_id, None)
            if self.async_chunk:
                prev = self.history.get(req_id)
                if prev is not None and len(prev) > 0:
                    # Follow-up async chunk carries only new frames; prepend sliding history.
                    full = np.concatenate([prev, codes], axis=0)
                    effective_context = len(prev) + context
                else:
                    full = codes
                    effective_context = context
                self.history[req_id] = full[-CONTEXT_FRAMES:].copy()
                wave = vocoder.decode(vocoder_weights, full.tolist(), context=effective_context)
            else:
                wave = vocoder.decode(vocoder_weights, codes.tolist(), context=context)
            audio.append(
                {
                    "model_outputs": torch.from_numpy(wave.copy()),
                    "sr": torch.tensor(vocoder.rate, dtype=torch.int32),
                }
            )
        output = OmniModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: at for at, req_id in enumerate(req_ids)},
            sampled_token_ids=[[] for _ in req_ids],
            multimodal_outputs=audio,
            inter_stage_outputs=audio,
        )
        output.omni_connector_output = self.get_omni_connector_output()
        return output


def empty() -> OmniModelRunnerOutput:
    return OmniModelRunnerOutput(req_ids=[], req_id_to_index={})


def _integer(value: object) -> int:
    match value:
        case list() | tuple():
            return _integer(value[0]) if value else 0
        case torch.Tensor():
            return int(value.reshape(-1)[0].item()) if value.numel() else 0
        case None:
            return 0
        case _:
            return int(value)  # type: ignore[call-overload]


class Worker(stage.Worker):
    model_runner_cls: ClassVar[type[stage.Runner]] = Runner  # type: ignore[assignment]
