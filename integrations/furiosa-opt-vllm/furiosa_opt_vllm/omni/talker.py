"""vLLM-Omni's Qwen3-TTS talker stage on the device: the engine's speaker, the talker, its codec
head and its code predictor, returns each scheduled request's scores of its next frame's first
entry, which the host samples and vLLM schedules on; the speaker's predictor then draws the
frame's other fifteen, and the frames reach the code2wav stage as the stage connector's full
payload.

- A request's prompt rows are built on the device, as vLLM-Omni's prompt builder lays them out for
  a Base voice clone: the text's rows through the talker's text table and projection, each over
  its codec table row, the reference clip's speaker embedding among them, which the engine's
  speaker encoder computes. The host tokenizes the text, and decodes, resamples and takes the mel
  spectrogram of the clip.
- An in-context clone's prompt then reads the reference's codec frames, which the engine's speech
  encoder computes from the clip, each frame's sixteen codebook rows summed over the reference's
  and the request's text rows; the frames lead the code2wav payload as its context.
- A later row is the sum of the frame before's sixteen codebook rows, in FP32 and rounded once,
  plus the request's next text row, as Transformers sums them, also on the device.
- Every row is an override; the cache is the engine's, paged as vLLM's block tables say.
- The first entry is drawn as the request's sampling parameters say, at least two frames before the
  codec's end; the others as the stage's `subtalker_sampling_params` say, both from the request's
  seed when it gives one.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm.multimodal.audio import AudioResampler
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime import (
    needs_omni_connector,
)
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    REF_AUDIO_CACHE_KEY,
    build_assistant_text,
    build_instruct_text,
    build_ref_text,
    load_audio_to_np,
    mel_spectrogram,
)
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin

import furiosa_opt_engine as engine
from furiosa_opt_engine._speech_request import FRAME_BLOCK
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.omni import stage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

ARCHITECTURE: Final = "Qwen3TTSTalkerForConditionalGeneration"
# The token of every row, all of which the caller's rows override: the codec pad.
PAD: Final = 2148
GROUPS: Final = 16
# The talker's rows: 2048 entries of each codebook and 1024 control rows; the compiled rows past
# them score lowest.
ROWS: Final = 3072
# Official qwen-tts generates at least two frames before the codec's end.
MIN_FRAMES: Final = 2
# Reference clips whose speaker embeddings the stage keeps, as vLLM-Omni's builder keeps them.
VOICES: Final = 1024
TEXT_CACHE: Final = 4096
# The code predictor's draws when the stage names none, as vLLM-Omni's stage config sets them.
SUBTALKER: Final = {"do_sample": True, "temperature": 0.9, "top_k": 50, "top_p": 1.0}
_RUNAWAY_STUCK_RUN: Final = 20
_RUNAWAY_MIN_CYCLE_SPAN: Final = 48
_RUNAWAY_MAX_PERIOD: Final = 16
_RUNAWAY_LOW_ENTROPY_WINDOW: Final = 64
_RUNAWAY_LOW_ENTROPY_UNIQUE: Final = 6
_EOS_INCLUDE_MIN_FRAMES: Final = 192
_EOS_INCLUDE_FRAMES_PER_TEXT: Final = 12
_RUNAWAY_HARD_MIN_FRAMES: Final = 320
_RUNAWAY_HARD_FRAMES_PER_TEXT: Final = 20
_RUNAWAY_BUDGET_GUARD_MIN_MAX: Final = 256


def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, limit: int) -> list[Any]:
    cache[key] = value
    cache.move_to_end(key)
    evicted: list[Any] = []
    while len(cache) > limit:
        old_key, _ = cache.popitem(last=False)
        evicted.append(old_key)
    return evicted


def _is_repetition_runaway(tokens: Sequence[int], *, min_step: int, low_entropy_step: int) -> bool:
    n = len(tokens)
    if n < min_step:
        return False
    if n >= _RUNAWAY_STUCK_RUN and len(set(tokens[-_RUNAWAY_STUCK_RUN:])) == 1:
        return True
    if n >= _RUNAWAY_MIN_CYCLE_SPAN:
        for period in range(1, _RUNAWAY_MAX_PERIOD + 1):
            span = max(_RUNAWAY_MIN_CYCLE_SPAN, 4 * period)
            if n < span:
                break
            tail = tokens[-span:]
            if tail[:-period] == tail[period:]:
                return True
    if n >= low_entropy_step and n >= _RUNAWAY_LOW_ENTROPY_WINDOW:
        if len(set(tokens[-_RUNAWAY_LOW_ENTROPY_WINDOW:])) <= _RUNAWAY_LOW_ENTROPY_UNIQUE:
            return True
    return False


def _needs_eos_inclusion(state: State) -> bool:
    n_out = len(state.output_token_ids)
    if n_out < state.sampler.min_tokens or n_out < len(state.texts):
        return False
    if state.target_text_tokens <= 0:
        return False
    horizon = max(_EOS_INCLUDE_MIN_FRAMES, _EOS_INCLUDE_FRAMES_PER_TEXT * state.target_text_tokens)
    return n_out >= horizon


def _should_force_eos(state: State) -> bool:
    n_out = len(state.output_token_ids)
    if n_out < state.sampler.min_tokens or n_out < len(state.texts):
        return False
    n_text = max(state.target_text_tokens, 1)
    min_step = max(len(state.texts) + 32, 64)
    low_entropy_step = max(160, 10 * n_text)
    if _is_repetition_runaway(
        state.output_token_ids, min_step=min_step, low_entropy_step=low_entropy_step
    ):
        return True
    if state.target_text_tokens > 0:
        hard_limit = max(
            _RUNAWAY_HARD_MIN_FRAMES, _RUNAWAY_HARD_FRAMES_PER_TEXT * state.target_text_tokens
        )
        if n_out >= hard_limit:
            return True
    if state.max_tokens >= _RUNAWAY_BUDGET_GUARD_MIN_MAX and n_out >= state.max_tokens - 1:
        return True
    return False


@dataclass
class Sampler:
    """How a request draws its frames' first entries, from its own generator."""

    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    min_tokens: int
    eos: int
    generator: torch.Generator
    seen_tokens: list[int] = field(default_factory=list)
    seen_ids: set[int] = field(default_factory=set)
    seen_rows: torch.Tensor = field(default_factory=lambda: torch.empty(ROWS, dtype=torch.long))

    @classmethod
    def of(cls, params: SamplingParams | None, eos: int) -> Sampler:
        generator = torch.Generator()
        seed = getattr(params, "seed", None)
        generator.manual_seed(seed if seed is not None else torch.seed())
        if params is None:
            return cls(0.0, 0, 1.0, 1.0, MIN_FRAMES, eos, generator)
        return cls(
            temperature=float(params.temperature),
            top_k=max(int(params.top_k), 0),
            top_p=float(params.top_p),
            repetition_penalty=float(params.repetition_penalty),
            min_tokens=max(int(params.min_tokens), MIN_FRAMES),
            eos=eos,
            generator=generator,
        )

    def first(
        self, scores: torch.Tensor, history: Sequence[int], *, include_eos: bool = False
    ) -> int:
        """The first entry drawn from the talker head's FP32 `scores` after the frames whose first
        entries are `history`: the end held back before `min_tokens` frames, each entry drawn
        before scaled by the repetition penalty, then the temperature, top-k and top-p."""
        scores = scores[:ROWS].double().clone()
        if len(history) < self.min_tokens:
            scores[self.eos] = float("-inf")
        if self.repetition_penalty != 1.0 and (self.seen_tokens or history):
            seen = (
                self.seen_rows[: len(self.seen_tokens)]
                if self.seen_tokens
                else torch.tensor(sorted(set(history)), dtype=torch.long)
            )
            picked = scores[seen]
            scores[seen] = torch.where(
                picked > 0, picked / self.repetition_penalty, picked * self.repetition_penalty
            )
        if self.temperature <= 0:
            return int(torch.argmax(scores))
        scores = scores / self.temperature
        if 0 < self.top_k < len(scores):
            threshold = torch.topk(scores, self.top_k).values[-1]
            mask = scores >= threshold
            if include_eos and len(history) >= self.min_tokens and torch.isfinite(scores[self.eos]):
                mask[self.eos] = True
            cands = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        else:
            cands = torch.nonzero(torch.isfinite(scores), as_tuple=False).squeeze(-1)
            if cands.numel() == 0:
                return int(torch.argmax(scores))
        vals = scores[cands]
        vals = vals - vals.max()
        probs = torch.exp(vals)
        probs = probs / probs.sum()
        if self.top_p < 1.0:
            ordered, order = torch.sort(probs, descending=True)
            outside = ordered.cumsum(0) - ordered >= self.top_p
            probs[order[outside]] = 0.0
            keep = probs > 0.0
            cands = cands[keep]
            probs = probs[keep]
            probs = probs / probs.sum()
        cdf = probs.cumsum(0)
        u = torch.rand((), dtype=torch.float64, generator=self.generator).item()
        pick = min(int(torch.searchsorted(cdf, u, right=True)), cands.numel() - 1)
        return int(cands[pick])

    def observe(self, token: int) -> None:
        """Remember a first entry once, without rebuilding/sorting the full request history."""
        if token not in self.seen_ids:
            if not 0 <= token < ROWS:
                raise ValueError(f"talker token {token} lies outside its {ROWS} rows")
            self.seen_ids.add(token)
            self.seen_tokens.append(token)
            self.seen_rows[len(self.seen_tokens) - 1] = token

    def seed(self) -> int:
        """A seed of the code predictor's draws of a frame."""
        return int(torch.randint(0, 2**63 - 1, (1,), generator=self.generator))


def _sample_first_batch(states: Sequence[State], host: np.ndarray | torch.Tensor) -> list[int]:
    """Batched first-codebook sampling matching `Sampler.first` in FP64 with exact top-k tie
    inclusion, min_tokens EOS masking, repetition_penalty, and runaway EOS finalization."""
    if not states:
        return []
    first_s = states[0].sampler
    if (
        first_s.temperature > 0.0
        and 0 < first_s.top_k < ROWS
        and first_s.top_p >= 1.0
        and all(
            s.sampler.temperature == first_s.temperature
            and s.sampler.top_k == first_s.top_k
            and s.sampler.top_p >= 1.0
            and s.sampler.repetition_penalty == first_s.repetition_penalty
            and s.sampler.eos == first_s.eos
            for s in states[1:]
        )
    ):
        arr = host if isinstance(host, np.ndarray) else host.detach().cpu().numpy()
        rs_sampler = getattr(getattr(engine, "qwen3_tts", None), "Speaker", None)
        rs_fn = getattr(rs_sampler, "sample_first_batch", None)
        if rs_fn is not None and arr.dtype == np.float32 and arr.ndim == 2:
            uniforms = [
                torch.rand((), dtype=torch.float64, generator=s.sampler.generator).item()
                for s in states
            ]
            mask_eos = [len(s.output_token_ids) < s.sampler.min_tokens for s in states]
            include_eos = [
                (not m) and _needs_eos_inclusion(s) for s, m in zip(states, mask_eos, strict=True)
            ]
            seen = [
                list(s.seen_tokens) if first_s.repetition_penalty != 1.0 else [] for s in states
            ]
            drawn = rs_fn(
                arr,
                uniforms,
                seen,
                mask_eos,
                include_eos,
                first_s.eos,
                first_s.temperature,
                first_s.top_k,
                first_s.repetition_penalty,
            )
        else:
            logits = np.array(arr[:, :ROWS], dtype=np.float64, copy=True)
            rp = first_s.repetition_penalty
            r_idx: list[int] = []
            c_idx: list[int] = []
            eos_include: list[int] = []
            for idx, state in enumerate(states):
                sampler = state.sampler
                if len(state.output_token_ids) < sampler.min_tokens:
                    logits[idx, sampler.eos] = -np.inf
                elif _needs_eos_inclusion(state) and np.isfinite(logits[idx, sampler.eos]):
                    eos_include.append(idx)
                if rp != 1.0 and state.seen_tokens:
                    seen_s = state.seen_tokens
                    r_idx.extend([idx] * len(seen_s))
                    c_idx.extend(seen_s)
            if r_idx:
                ra = np.asarray(r_idx, dtype=np.intp)
                ca = np.asarray(c_idx, dtype=np.intp)
                picked = logits[ra, ca]
                logits[ra, ca] = np.where(picked > 0.0, picked / rp, picked * rp)
            logits /= first_s.temperature
            k = first_s.top_k
            b = len(states)
            thresholds = np.partition(logits, ROWS - k, axis=-1)[:, ROWS - k]
            mask = logits >= thresholds[:, None]
            for idx in eos_include:
                mask[idx, states[idx].sampler.eos] = True
            u = np.fromiter(
                (
                    torch.rand((), dtype=torch.float64, generator=s.sampler.generator).item()
                    for s in states
                ),
                dtype=np.float64,
                count=b,
            )
            counts = mask.sum(axis=-1)
            if np.all(counts == k):
                _, c_mat_flat = np.nonzero(mask)
                c_mat = c_mat_flat.reshape(b, k)
                vals = logits[np.arange(b)[:, None], c_mat]
                vals -= vals.max(axis=-1, keepdims=True)
                probs = np.exp(vals)
                probs /= probs.sum(axis=-1, keepdims=True)
                cdf = np.cumsum(probs, axis=-1)
                pick = np.minimum((cdf <= u[:, None]).sum(axis=-1), k - 1)
                drawn = c_mat[np.arange(b), pick].tolist()
            else:
                drawn = []
                for idx in range(b):
                    cands = np.flatnonzero(mask[idx])
                    vals = logits[idx, cands]
                    vals = vals - vals.max()
                    probs = np.exp(vals)
                    probs /= probs.sum()
                    cdf = np.cumsum(probs)
                    pick = min(int(np.searchsorted(cdf, u[idx], side="right")), len(cands) - 1)
                    drawn.append(int(cands[pick]))
    else:
        tensor = torch.from_numpy(host) if isinstance(host, np.ndarray) else host
        drawn = [
            state.sampler.first(
                row, state.output_token_ids, include_eos=_needs_eos_inclusion(state)
            )
            for state, row in zip(states, tensor, strict=True)
        ]
    for idx, state in enumerate(states):
        if drawn[idx] != state.sampler.eos and _should_force_eos(state):
            drawn[idx] = state.sampler.eos
    return drawn


@dataclass(frozen=True)
class Reference:
    """An in-context clone's reference: its text's token IDs past the role, and its codec frames."""

    ids: list[int]
    frames: list[list[int]]


@dataclass(frozen=True)
class CachedVoicePrefix:
    """Immutable leading prompt rows for a cached Base ICL voice + reference text."""

    rows: engine.HbmTensor
    prefix_len: int
    ref_frames_consumed: int
    used_bos: bool


@dataclass(frozen=True)
class Built:
    """A request's prompt rows on the device, the text rows its frames read, and the reference's
    codec frames an in-context clone decodes before its own."""

    prompt: engine.HbmTensor
    texts: list[engine.HbmTensor]
    reference: list[list[int]] | None
    target_text_tokens: int = 0
    prefix_key: tuple[Any, ...] | None = None
    prefix_len: int = 0
    prompt_offset: int = 0
    prompt_len: int = 0

    def __post_init__(self) -> None:
        if self.prompt_len == 0 and self.prompt is not None:
            object.__setattr__(self, "prompt_len", int(self.prompt.shape[0]) + self.prompt_offset)


@dataclass
class State:
    """A request on the talker: its block table, its prompt rows and text rows on the device, its
    sampler, its first entries so far and the row its next position reads."""

    req_id: str
    blocks: list[int]
    prompt: engine.HbmTensor
    texts: list[engine.HbmTensor]
    sampler: Sampler
    computed: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    seen_tokens: set[int] = field(default_factory=set)
    next: engine.HbmTensor | None = None
    reference: list[list[int]] | None = None
    max_tokens: int = 2048
    audio_history: list[list[int]] = field(default_factory=list)
    pending_frames: list[list[int]] = field(default_factory=list)
    chunk_index: int = 0
    submitted_at: float = field(default_factory=time.perf_counter)
    emitted_frames: int = 0
    first_audio_at: float | None = None
    effective_ramp: tuple[int, ...] = (25,)
    slot: int | None = None
    prompt_offset: int = 0
    prompt_len: int = 0
    kv_prefix_len: int = 0
    pending_prefix: tuple[tuple[Any, ...], int] | None = None
    prefill_contiguous_end: int = 0
    target_text_tokens: int = 0
    last_frame: list[int] | None = None
    on_device_next: bool = False
    seen_reset_needed: bool = True
    seen_on_device_valid: bool = True

    def __post_init__(self) -> None:
        if self.prompt_len == 0 and self.prompt is not None:
            self.prompt_len = int(self.prompt.shape[0]) + self.prompt_offset

    @property
    def request_id(self) -> str:
        return self.req_id

    def next_chunk_target(self) -> int:
        ramp = self.effective_ramp
        return ramp[min(self.chunk_index, len(ramp) - 1)]

    def codec_urgency(self, now: float, edf_margin_s: float = 0.25) -> tuple[int, float]:
        """Three-tier EDF priority (TCL H10/H13):
        0: playing stream with < edf_margin_s audio buffer left (protect gap-free playback)
        1: first chunk not yet emitted (protect TTFP p50/p99)
        2: playing stream with >= edf_margin_s buffer (ordered by smallest margin).
        """
        if self.emitted_frames == 0:
            return (1, self.submitted_at)
        assert self.first_audio_at is not None
        margin_s = (self.first_audio_at + self.emitted_frames * 0.08) - now - 0.08
        if margin_s < edf_margin_s:
            return (0, margin_s)
        return (2, margin_s)


class Runner(OmniConnectorModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.requests: dict[str, State] = {}
        self.model_intermediate_buffer: dict[str, dict[str, Any]] = {}
        self.speaker: engine.qwen3_tts.Speaker | None = None
        self.vocoder: engine.Vocoder | None = None
        self.vocoder_weights: engine.Weights | None = None
        self.cache: engine.decoder.Cache | None = None
        subtalker = getattr(self.model_config, "subtalker_sampling_params", None) or {}
        self.subtalker = SUBTALKER | dict(subtalker)
        extra = getattr(vllm_config, "additional_config", None) or {}
        self.fused_audio = getattr(
            self.model_config, "engine_output_type", None
        ) == "audio" or bool(extra.get("talker_stream_decode", False))
        ramp = extra.get("codec_chunk_ramp")
        if isinstance(ramp, (list, tuple)) and ramp:
            self.chunk_ramp = tuple(max(1, int(x)) for x in ramp)
        else:
            first_c = int(extra.get("initial_codec_chunk_frames", 25))
            steady_c = int(extra.get("codec_chunk_frames", 25))
            self.chunk_ramp = (max(1, first_c), max(1, steady_c))
        busy_ramp = extra.get("busy_chunk_ramp")
        self.busy_chunk_ramp: tuple[int, ...] | None = (
            tuple(max(1, int(x)) for x in busy_ramp)
            if isinstance(busy_ramp, (list, tuple)) and busy_ramp
            else None
        )
        self.busy_streams = max(1, int(extra.get("busy_streams", 8)))
        self.max_codecs_per_step = max(0, int(extra.get("max_codecs_per_step", 0)))
        self.edf_margin_s = float(extra.get("edf_margin_s", 0.25))
        self.rescue_margin_s = max(0.0, float(extra.get("rescue_margin_s", 0.12)))
        self.context_frames = int(extra.get("ref_code_context_frames", 72))
        self._has_connector = needs_omni_connector(self.model_config)
        self._use_fast_talker = os.environ.get("FURIOSA_FAST_TALKER", "1") != "0"
        self._use_fast_step = os.environ.get("FURIOSA_DISABLE_FAST_STEP", "0") != "1"
        self._free_slots: list[int] = list(range(64))
        self._slot_prefixes: dict[int, tuple[tuple[Any, ...], int]] = {}
        self._staged_fast_slots: set[int] = set()
        self._profile = os.environ.get("FURIOSA_TTS_PROFILE") == "1"
        self._prof: dict[str, float] = {
            "steps": 0,
            "reqs": 0,
            "new_reqs": 0,
            "prefill_rows": 0,
            "kv_prefix_hits": 0,
            "voc_calls": 0,
            "npu_enc": 0.0,
            "admit": 0.0,
            "prefill": 0.0,
            "fwd": 0.0,
            "samp": 0.0,
            "frames": 0.0,
            "frows": 0.0,
            "voc": 0.0,
            "outside": 0.0,
        }
        self._last_exit: float | None = None
        if self._has_connector:
            self.init_omni_connectors(model_config=self.model_config)

    def load_model(self) -> None:
        location = checkpoint.located(self.model_config, self.vllm_config.load_config.download_dir)
        self.device = stage.device()
        ckpt = engine.Checkpoint(location.directory)
        speaker = engine.qwen3_tts.Speaker(ckpt, self.device)
        self.speaker = speaker
        self._free_slots = list(range(int(getattr(speaker, "max_slots", 64))))
        self._slot_prefixes.clear()
        self._staged_fast_slots.clear()
        if self.fused_audio:
            vocoder = engine.Vocoder(ckpt, architecture="Qwen3TTSCode2Wav")
            self.vocoder = vocoder
            self.vocoder_weights = vocoder.load(ckpt, self.device)
        self.prompts = Prompts(self.model_config, location.directory, speaker, self.device)
        if self._use_fast_talker and hasattr(speaker, "fast_decode"):
            # Pre-allocate and zero-init dense TalkKv at startup (~11 ms) rather than first TTFP.
            speaker.fast_decode([0], [0], [self.prompts.pad])
            if (
                self._use_fast_step
                and int(getattr(speaker, "max_slots", 64)) <= 32
                and hasattr(speaker, "fast_step_pe4")
            ):
                sub = self._subtalker()
                speaker.fast_step_pe4(
                    [],
                    [0],
                    [0],
                    [(0, self.prompts.pad)],
                    [self.prompts.pad],
                    [0],
                    [True],
                    [0],
                    [0],
                    eos_id=self.prompts.eos,
                    first_temperature=0.9,
                    first_top_k=50,
                    repetition_penalty=1.05,
                    subtalker_temperature=float(sub.get("temperature", 0.9)),
                    subtalker_top_k=int(sub.get("top_k", 50)),
                    subtalker_top_p=float(sub.get("top_p", 1.0)),
                )
                if hasattr(speaker, "reset_first_seen_pe4"):
                    speaker.reset_first_seen_pe4([0])
                self._staged_fast_slots.clear()

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        cache = self._speaker().cache
        specs: dict[str, KVCacheSpec] = {}
        for group in cache.groups:
            pool = cache.pools[group.pool]
            spec = FullAttentionSpec(
                block_size=pool.block, num_kv_heads=8, head_size=128, dtype=torch.bfloat16
            )
            if spec.page_size_bytes != pool.bytes:
                raise ValueError(
                    f"the engine pages {pool.bytes} bytes a block, vLLM {spec.page_size_bytes}"
                )
            specs |= {f"talker.layers.{index}": spec for index in group.layers}
        return specs

    def available_memory(self) -> int:
        scheduler, config = self.vllm_config.scheduler_config, self.model_config
        spec = self.get_kv_cache_spec()
        block = next(iter(spec.values())).block_size
        # Every request at the context it may reach, and vLLM's null block.
        blocks = scheduler.max_num_seqs * -(-config.max_model_len // block) + 1
        return blocks * sum(layer.page_size_bytes for layer in spec.values())

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        blocks = (
            16
            if (self._use_fast_talker and hasattr(self._speaker(), "fast_decode"))
            else config.num_blocks
        )
        assert self.device is not None
        self.cache = engine.decoder.Cache(self._speaker().cache, self.device, blocks)

    def execute_model(self, scheduler_output: SchedulerOutput) -> OmniModelRunnerOutput:
        t_enter = time.perf_counter()
        if self._profile and self._last_exit is not None:
            self._prof["outside"] += t_enter - self._last_exit
        speaker, cache = self._speaker(), self.cache
        if cache is None:
            raise RuntimeError("the cache must be initialized before execution")
        new_reqs = list(scheduler_output.scheduled_new_reqs)
        new_infos: dict[str, dict[str, Any]] = {
            new.req_id: deserialize_additional_information(
                getattr(new, "additional_information", None)
            )
            for new in new_reqs
        }
        prep_plan = self.prompts.submit_encode_batch(new_infos) if new_reqs else None
        if self._has_connector:
            for handle in getattr(scheduler_output, "pending_input_registrations", ()):
                self.register_chunk_recv(handle)
            self.recv_full_payload_inputs(scheduler_output)
            if self._pending_full_payload_send:
                pending = {
                    req_id
                    for req_id in self._pending_full_payload_send
                    if req_id not in self.requests
                }
                self.flush_full_payload_outputs(set(scheduler_output.finished_req_ids) | pending)
        for req_id in scheduler_output.finished_req_ids:
            done = self.requests.pop(req_id, None)
            if done is not None and done.slot is not None:
                self._free_slots.append(done.slot)
                self._free_slots.sort()
                staged = getattr(self, "_staged_fast_slots", None)
                if staged is not None:
                    staged.discard(done.slot)
            if self._has_connector:
                self.cleanup_finished_request(req_id)
        cached = scheduler_output.scheduled_cached_reqs
        for at, req_id in enumerate(cached.req_ids):
            state = self.requests[req_id]
            blocks = cached.new_block_ids[at]
            if blocks is not None:
                resumed = req_id in getattr(cached, "resumed_req_ids", ())
                state.blocks = list(blocks[0]) if resumed else state.blocks + list(blocks[0])
        t_enc0 = time.perf_counter()
        encoded_map = self.prompts.finish_encode_batch(prep_plan) if prep_plan is not None else {}
        if self._profile and new_reqs:
            self._prof["npu_enc"] += time.perf_counter() - t_enc0
            self._prof["new_reqs"] += len(new_reqs)
        admit_demand = len(self.requests) + len(new_reqs)
        for new in new_reqs:
            t_ad0 = time.perf_counter()
            self.requests[new.req_id] = self._admit(
                new, new_infos[new.req_id], encoded_map.get(new.req_id), demand=admit_demand
            )
            if self._profile:
                self._prof["admit"] += time.perf_counter() - t_ad0
        scheduled = dict(scheduler_output.num_scheduled_tokens)
        req_ids = list(scheduled)
        if not req_ids:
            empty_out = OmniModelRunnerOutput(req_ids=[], req_id_to_index={})
            return (
                self.attach_omni_connector_output(empty_out) if self._has_connector else empty_out
            )
        prefill_work: list[tuple[str, int]] = []
        decode_work: list[tuple[str, int]] = []
        completing_prefill_rids: set[str] = set()
        for req_id in req_ids:
            state = self.requests[req_id]
            positions = list(self._positions(req_id, scheduled[req_id]))
            if not positions:
                continue
            completes = positions[-1] + 1 >= state.prompt_len
            if completes:
                if len(positions) > 1:
                    prefill_work.extend((req_id, p) for p in positions[:-1])
                    completing_prefill_rids.add(req_id)
                decode_work.append((req_id, positions[-1]))
            else:
                prefill_work.extend((req_id, p) for p in positions)

        def _record_prefix_progress(meta: list[tuple[State, int, int]]) -> None:
            for state, start_pos, count in meta:
                if state.pending_prefix is not None and state.slot is not None:
                    if start_pos == state.prefill_contiguous_end:
                        state.prefill_contiguous_end += count
                        prefix_key, prefix_len = state.pending_prefix
                        if state.prefill_contiguous_end >= prefix_len:
                            self._slot_prefixes[state.slot] = (prefix_key, prefix_len)
                            state.pending_prefix = None

        t_pf0 = time.perf_counter()
        paged_prefill: list[tuple[str, int]] = []
        fast_prefill_by_req: dict[str, list[int]] = {}
        actual_pf_rows = 0
        if prefill_work:
            by_req: dict[str, list[int]] = {}
            for rid, pos in prefill_work:
                by_req.setdefault(rid, []).append(pos)
            for rid, positions in by_req.items():
                state = self.requests[rid]
                if state.slot is not None and positions[-1] < 2303:
                    if state.kv_prefix_len > 0:
                        positions = [p for p in positions if p >= state.kv_prefix_len]
                        if not positions:
                            continue
                    fast_prefill_by_req[rid] = positions
                    actual_pf_rows += len(positions)
                else:
                    paged_prefill.extend((rid, p) for p in positions)
                    actual_pf_rows += len(positions)

        fast_decode_work = [
            (rid, pos)
            for rid, pos in decode_work
            if self.requests[rid].slot is not None and pos < 2303
        ]
        paged_decode_work = [
            (rid, pos)
            for rid, pos in decode_work
            if not (self.requests[rid].slot is not None and pos < 2303)
        ]

        use_prefill_head = (
            bool(fast_decode_work)
            and hasattr(speaker, "fast_prefill_head")
            and all(rid in completing_prefill_rids for rid, _ in fast_decode_work)
        )
        use_mixed_step = (
            not use_prefill_head
            and bool(fast_prefill_by_req)
            and bool(fast_decode_work)
            and hasattr(speaker, "fast_mixed_step")
        )

        if fast_prefill_by_req and not use_prefill_head and not use_mixed_step:
            fast_items = [
                (
                    int(self.requests[rid].slot),  # type: ignore[arg-type]
                    positions[0],
                    self._rows(self.requests[rid], positions),
                )
                for rid, positions in fast_prefill_by_req.items()
            ]
            fast_meta = [
                (self.requests[rid], positions[0], len(positions))
                for rid, positions in fast_prefill_by_req.items()
            ]
            if hasattr(speaker, "fast_prefill_batch"):
                speaker.fast_prefill_batch(fast_items)
            else:
                for slot, start_pos, rows_t in fast_items:
                    speaker.fast_prefill(slot, start_pos, rows_t)
            _record_prefix_progress(fast_meta)

        if self._profile:
            self._prof["prefill_rows"] += actual_pf_rows
        while paged_prefill:
            limit = min(len(paged_prefill), speaker.rows)
            counts: dict[str, int] = {}
            multi = 0
            take = 0
            for idx in range(limit):
                rid = paged_prefill[idx][0]
                prev = counts.get(rid, 0)
                if prev == 1 and multi >= 8:
                    break
                if prev == 1:
                    multi += 1
                counts[rid] = prev + 1
                take = idx + 1
            call, paged_prefill = paged_prefill[:take], paged_prefill[take:]
            requests = []
            for req_id in dict.fromkeys(rid for rid, _ in call):
                state = self.requests[req_id]
                positions = [pos for owner, pos in call if owner == req_id]
                requests.append(
                    engine.decoder.Request(
                        [state.blocks],
                        positions[0],
                        self.prompts.pads(len(positions)),
                        engine.decoder.Keep.NONE,
                        overrides=[(0, self._rows(state, positions))],
                    )
                )
            speaker.forward(requests, cache)
        if self._profile:
            self._prof["prefill"] += time.perf_counter() - t_pf0

        frames: dict[str, list[int]] = {}
        if fast_decode_work:
            completing = [rid for rid, _ in fast_decode_work]
            states = [self.requests[rid] for rid in completing]
            staged_slots: set[int] = getattr(self, "_staged_fast_slots", set())
            first_s = states[0].sampler
            sub = self._subtalker()
            can_fast_step = (
                not use_prefill_head
                and getattr(self, "_use_fast_step", True)
                and int(getattr(speaker, "max_slots", 64)) <= 32
                and hasattr(speaker, "fast_step_pe4")
                and first_s.top_p >= 1.0
                and (
                    first_s.temperature == 0.0
                    or (first_s.temperature > 0.0 and 0 < first_s.top_k < ROWS)
                )
                and all(
                    s.sampler.temperature == first_s.temperature
                    and s.sampler.top_k == first_s.top_k
                    and s.sampler.top_p >= 1.0
                    and s.sampler.repetition_penalty == first_s.repetition_penalty
                    and s.sampler.eos == first_s.eos
                    for s in states[1:]
                )
                and all(
                    s.seen_on_device_valid
                    or s.seen_reset_needed
                    or first_s.repetition_penalty == 1.0
                    for s in states
                )
                and not any(_needs_eos_inclusion(s) or _should_force_eos(s) for s in states)
            )
            t0 = time.perf_counter()
            if can_fast_step:
                fast_items = (
                    [
                        (
                            int(self.requests[rid].slot),  # type: ignore[arg-type]
                            pf_pos[0],
                            self._rows(self.requests[rid], pf_pos),
                        )
                        for rid, pf_pos in fast_prefill_by_req.items()
                    ]
                    if use_mixed_step
                    else []
                )
                fast_meta = (
                    [
                        (self.requests[rid], pf_pos[0], len(pf_pos))
                        for rid, pf_pos in fast_prefill_by_req.items()
                    ]
                    if use_mixed_step
                    else []
                )
                slots = [int(state.slot) for state in states]  # type: ignore[arg-type]
                positions = [pos for _, pos in fast_decode_work]
                need_lazy = [
                    state
                    for state, s, pos in zip(states, slots, positions, strict=True)
                    if pos >= state.prompt_len
                    and not (state.on_device_next and s in staged_slots)
                    and state.next is None
                ]
                if need_lazy:
                    self._ensure_host_next(need_lazy)
                override_rows = [
                    (s, self._rows(state, [pos]))
                    for state, s, pos in zip(states, slots, positions, strict=True)
                    if not (pos >= state.prompt_len and state.on_device_next and s in staged_slots)
                ]
                next_texts = [
                    state.texts[len(state.output_token_ids)]
                    if len(state.output_token_ids) < len(state.texts)
                    else self.prompts.pad
                    for state in states
                ]
                reset_seen_slots = [
                    s for state, s in zip(states, slots, strict=True) if state.seen_reset_needed
                ]
                mask_eos = [
                    len(state.output_token_ids) < state.sampler.min_tokens for state in states
                ]
                first_seeds = [state.sampler.seed() for state in states]
                pred_seeds = [state.sampler.seed() for state in states]
                drawn_list = speaker.fast_step_pe4(
                    fast_items,
                    slots,
                    positions,
                    override_rows,
                    next_texts,
                    reset_seen_slots,
                    mask_eos,
                    first_seeds,
                    pred_seeds,
                    eos_id=first_s.eos,
                    first_temperature=float(first_s.temperature),
                    first_top_k=int(first_s.top_k) if first_s.temperature > 0.0 else 0,
                    repetition_penalty=float(first_s.repetition_penalty),
                    subtalker_temperature=float(sub.get("temperature", 0.9)),
                    subtalker_top_k=int(sub.get("top_k", 50)),
                    subtalker_top_p=float(sub.get("top_p", 1.0)),
                )
                if fast_meta:
                    _record_prefix_progress(fast_meta)
                t1 = time.perf_counter()
                for req_id, state, frame in zip(completing, states, drawn_list, strict=True):
                    frames[req_id] = frame
                    state.last_frame = frame
                    state.next = None
                    state.on_device_next = True
                    state.seen_reset_needed = False
                    state.seen_on_device_valid = True
                self._staged_fast_slots = set(slots)
                if self._profile:
                    self._prof["fwd"] += t1 - t0
            else:
                self._ensure_host_next(
                    [
                        state
                        for state, (_, pos) in zip(states, fast_decode_work, strict=True)
                        if pos >= state.prompt_len and state.next is None
                    ]
                )
                if use_prefill_head:
                    head_items: list[tuple[int, int, engine.HbmTensor, bool]] = []
                    head_meta: list[tuple[State, int, int]] = []
                    remaining_pf = dict(fast_prefill_by_req)
                    for state, (rid, last_pos) in zip(states, fast_decode_work, strict=True):
                        full_pos = remaining_pf.pop(rid, []) + [last_pos]
                        head_items.append(
                            (int(state.slot), full_pos[0], self._rows(state, full_pos), True)  # type: ignore[arg-type]
                        )
                        head_meta.append((state, full_pos[0], len(full_pos)))
                    for rid, pf_pos in remaining_pf.items():
                        pf_state = self.requests[rid]
                        head_items.append(
                            (int(pf_state.slot), pf_pos[0], self._rows(pf_state, pf_pos), False)  # type: ignore[arg-type]
                        )
                        head_meta.append((pf_state, pf_pos[0], len(pf_pos)))
                    scores_np = speaker.fast_prefill_head(head_items)
                    _record_prefix_progress(head_meta)
                elif use_mixed_step:
                    fast_items = [
                        (
                            int(self.requests[rid].slot),  # type: ignore[arg-type]
                            pf_pos[0],
                            self._rows(self.requests[rid], pf_pos),
                        )
                        for rid, pf_pos in fast_prefill_by_req.items()
                    ]
                    fast_meta = [
                        (self.requests[rid], pf_pos[0], len(pf_pos))
                        for rid, pf_pos in fast_prefill_by_req.items()
                    ]
                    slots = [int(state.slot) for state in states]  # type: ignore[arg-type]
                    positions = [pos for _, pos in fast_decode_work]
                    rows_list = [
                        self._rows(state, [pos])
                        for state, pos in zip(states, positions, strict=True)
                    ]
                    scores_np = speaker.fast_mixed_step(fast_items, slots, positions, rows_list)
                    _record_prefix_progress(fast_meta)
                else:
                    slots = [int(state.slot) for state in states]  # type: ignore[arg-type]
                    positions = [pos for _, pos in fast_decode_work]
                    rows_list = [
                        self._rows(state, [pos])
                        for state, pos in zip(states, positions, strict=True)
                    ]
                    scores_np = speaker.fast_decode(slots, positions, rows_list)
                t1 = time.perf_counter()
                firsts = _sample_first_batch(states, scores_np)
                t2 = time.perf_counter()
                drawn = speaker.fast_frames(
                    firsts,
                    [state.sampler.seed() for state in states],
                    **sub,
                )
                drawn_list = drawn.tolist()
                t3 = time.perf_counter()
                for req_id, state, frame in zip(completing, states, drawn_list, strict=True):
                    frames[req_id] = frame
                    state.last_frame = frame
                    state.on_device_next = False
                self._next(states, drawn_list)
                if int(getattr(speaker, "max_slots", 64)) <= 32 and hasattr(
                    speaker, "sync_first_seen_pe4"
                ):
                    sync_items = [
                        (int(state.slot), list(state.seen_tokens | {tok}))
                        for state, tok in zip(states, firsts, strict=True)
                        if state.slot is not None and state.sampler.repetition_penalty != 1.0
                    ]
                    if sync_items:
                        speaker.sync_first_seen_pe4(sync_items)
                    for state in states:
                        state.seen_on_device_valid = True
                        state.seen_reset_needed = False
                else:
                    for state in states:
                        state.seen_on_device_valid = False
                self._staged_fast_slots = set()
                t4 = time.perf_counter()
                if self._profile:
                    self._prof["fwd"] += t1 - t0
                    self._prof["samp"] += t2 - t1
                    self._prof["frames"] += t3 - t2
                    self._prof["frows"] += t4 - t3

        while paged_decode_work:
            call, paged_decode_work = (
                paged_decode_work[: speaker.rows],
                paged_decode_work[speaker.rows :],
            )
            self._ensure_host_next(
                [
                    self.requests[rid]
                    for rid, pos in call
                    if pos >= self.requests[rid].prompt_len and self.requests[rid].next is None
                ]
            )
            requests, completing = [], []
            for req_id, pos in call:
                state = self.requests[req_id]
                requests.append(
                    engine.decoder.Request(
                        [state.blocks],
                        pos,
                        self.prompts.pads(1),
                        engine.decoder.Keep.LAST,
                        overrides=[(0, self._rows(state, [pos]))],
                    )
                )
                completing.append(req_id)
            t0 = time.perf_counter()
            scores = speaker.forward(requests, cache)
            host = torch.from_numpy(scores.to_host().numpy())
            t1 = time.perf_counter()
            states = [self.requests[req_id] for req_id in completing]
            firsts = _sample_first_batch(states, host)
            t2 = time.perf_counter()
            drawn = speaker.frames(
                scores,
                firsts,
                [state.sampler.seed() for state in states],
                **self._subtalker(),
            )
            drawn_list = drawn.tolist()
            t3 = time.perf_counter()
            for req_id, frame in zip(completing, drawn_list, strict=True):
                frames[req_id] = frame
            self._next(states, drawn_list)
            t4 = time.perf_counter()
            if self._profile:
                self._prof["fwd"] += t1 - t0
                self._prof["samp"] += t2 - t1
                self._prof["frames"] += t3 - t2
                self._prof["frows"] += t4 - t3

        for req_id in req_ids:
            self.requests[req_id].computed += scheduled[req_id]
        sampled, outputs = [], []
        if self.fused_audio:
            vocoder = self.vocoder
            if vocoder is None:
                raise RuntimeError("fused_audio requires a loaded vocoder")
            sr_tensor = torch.tensor(vocoder.rate, dtype=torch.int32)
            empty_wave = torch.zeros(0, dtype=torch.float32)
            now_cd = time.perf_counter()
            final_jobs: list[tuple[int, State, list[list[int]], int, int, bool]] = []
            stream_jobs: list[
                tuple[tuple[int, float], int, State, list[list[int]], int, int, bool]
            ] = []
            near_quad: list[
                tuple[tuple[int, float], int, State, list[list[int]], int, int, bool]
            ] = []
            near_pair: list[
                tuple[tuple[int, float], int, State, list[list[int]], int, int, bool]
            ] = []
            multi_active = len(self.requests) >= 4
            for idx, req_id in enumerate(req_ids):
                state, frame = self.requests[req_id], frames.get(req_id)
                if frame is None:
                    sampled.append([])
                    outputs.append(None)
                    continue
                state.output_token_ids.append(frame[0])
                state.seen_tokens.add(frame[0])
                state.sampler.observe(frame[0])
                is_eos = frame[0] == self.prompts.eos
                if not is_eos:
                    state.pending_frames.append(frame)
                is_done = is_eos or len(state.output_token_ids) >= state.max_tokens
                target = self._chunk_target(state)
                n_pending = len(state.pending_frames)
                raw_margin_s = (
                    (state.first_audio_at + state.emitted_frames * 0.08) - now_cd
                    if (state.emitted_frames > 0 and state.first_audio_at is not None)
                    else None
                )
                rescue_due = self._should_rescue(
                    is_done=is_done,
                    n_pending=n_pending,
                    target=target,
                    raw_margin_s=raw_margin_s,
                )
                if n_pending >= target or (is_done and n_pending) or rescue_due:
                    ctx = len(state.audio_history)
                    n_new = n_pending
                    full = state.audio_history + state.pending_frames
                    advance_idx = n_pending >= target or is_done
                    if is_done:
                        final_jobs.append((idx, state, full, ctx, n_new, True))
                    else:
                        urgency = (
                            (0, raw_margin_s - 0.08)
                            if (rescue_due and raw_margin_s is not None)
                            else state.codec_urgency(now_cd, self.edf_margin_s)
                        )
                        stream_jobs.append((urgency, idx, state, full, ctx, n_new, advance_idx))
                elif (
                    multi_active
                    and state.chunk_index >= 1
                    and n_pending >= max(4, target - (1 if state.chunk_index == 1 else 2))
                ):
                    ctx = len(state.audio_history)
                    full = state.audio_history + state.pending_frames
                    urgency = state.codec_urgency(now_cd, self.edf_margin_s)
                    if len(full) <= 30 and ctx >= 2:
                        near_quad.append((urgency, idx, state, full, ctx, n_pending, True))
                    elif len(full) <= 62 and ctx >= 2:
                        near_pair.append((urgency, idx, state, full, ctx, n_pending, True))
                if is_done and not n_pending and state.emitted_frames == 0:
                    outputs.append({"model_outputs": empty_wave, "sr": sr_tensor})
                else:
                    outputs.append(None)
                sampled.append([frame[0]])
            if multi_active and not final_jobs and len(stream_jobs) == 1:
                urg0, _, st0, full0, _, n_new0, _ = stream_jobs[0]
                target0 = self._chunk_target(st0)
                if st0.chunk_index >= 1 and urg0[0] > 0 and len(full0) < 60:
                    if len(full0) <= 30 and near_quad:
                        near_quad.sort(key=lambda item: item[0])
                        stream_jobs.append(near_quad.pop(0))
                    elif len(full0) > 30 and near_pair:
                        near_pair.sort(key=lambda item: item[0])
                        stream_jobs.append(near_pair.pop(0))
                    elif (
                        urg0[1] >= max(self.edf_margin_s, 0.55)
                        and n_new0 < target0 + 2
                        and (len(full0) < 28 or (len(full0) > 30 and len(full0) < 58))
                    ):
                        stream_jobs.clear()
            if multi_active and (final_jobs or stream_jobs):
                n_small = sum(
                    1 for _, _, f, c, _, _ in final_jobs if len(f) <= 30 and c >= 2
                ) + sum(1 for _, _, _, f, c, _, _ in stream_jobs if len(f) <= 30 and c >= 2)
                n_large = sum(
                    1 for _, _, f, c, _, _ in final_jobs if 30 < len(f) <= 62 and c >= 2
                ) + sum(1 for _, _, _, f, c, _, _ in stream_jobs if 30 < len(f) <= 62 and c >= 2)
                if n_small in (1, 3) and near_quad:
                    near_quad.sort(key=lambda item: item[0])
                    stream_jobs.append(near_quad.pop(0))
                if n_large % 2 == 1 and near_pair:
                    near_pair.sort(key=lambda item: item[0])
                    stream_jobs.append(near_pair.pop(0))
            if self.max_codecs_per_step > 0 and (
                len(final_jobs) + len(stream_jobs) > self.max_codecs_per_step
            ):
                stream_jobs.sort(key=lambda item: item[0])
                budget = max(0, self.max_codecs_per_step - len(final_jobs))
                kept_stream = stream_jobs[:budget]
                # Never defer a playing stream close to stalling.
                for item in stream_jobs[budget:]:
                    if item[0][0] == 0 and item[0][1] < 0.28:
                        kept_stream.append(item)
                stream_jobs = kept_stream
            ready_jobs: list[tuple[int, State, list[list[int]], int, int, bool]] = final_jobs + [
                (idx, state, full, ctx, n_new, adv)
                for _, idx, state, full, ctx, n_new, adv in stream_jobs
            ]
            if ready_jobs:
                t_v0 = time.perf_counter()
                vocoder_weights = self.vocoder_weights
                if vocoder_weights is None:
                    raise RuntimeError("fused_audio requires loaded vocoder weights")
                if len(ready_jobs) >= 2 and hasattr(vocoder, "decode_batch"):
                    waves = vocoder.decode_batch(
                        vocoder_weights,
                        [(full, ctx) for _, _, full, ctx, _, _ in ready_jobs],
                    )
                else:
                    waves = [
                        vocoder.decode(vocoder_weights, full, context=ctx)
                        for _, _, full, ctx, _, _ in ready_jobs
                    ]
                emit_t = time.perf_counter()
                if self._profile:
                    self._prof["voc"] += emit_t - t_v0
                    self._prof["voc_calls"] += len(ready_jobs)
                for (idx, state, full, _, n_new, advance_idx), wave in zip(
                    ready_jobs, waves, strict=True
                ):
                    state.audio_history = full[-self.context_frames :]
                    state.pending_frames.clear()
                    if advance_idx:
                        state.chunk_index += 1
                    if state.first_audio_at is None:
                        state.first_audio_at = emit_t
                    state.emitted_frames += n_new
                    outputs[idx] = {
                        "model_outputs": torch.from_numpy(
                            wave if wave.flags.writeable else wave.copy()
                        ),
                        "sr": sr_tensor,
                    }
        else:
            for req_id in req_ids:
                state, frame = self.requests[req_id], frames.get(req_id)
                if frame is None:
                    sampled.append([])
                    outputs.append(None)
                    continue
                state.output_token_ids.append(frame[0])
                state.seen_tokens.add(frame[0])
                state.sampler.observe(frame[0])
                valid = int(frame[0] != self.prompts.eos)
                rows = {
                    "codes.audio": torch.tensor([frame], dtype=torch.long),
                    "meta.codec_frame_valid": torch.tensor([valid], dtype=torch.int8),
                }
                if state.reference is not None:
                    # The reference's frames lead the payload, which code2wav decodes as context.
                    rows["codes.ref"] = torch.tensor(state.reference, dtype=torch.long)
                    rows["meta.ref_code_len"] = torch.tensor(
                        [len(state.reference)], dtype=torch.long
                    )
                    state.reference = None
                if self._should_accumulate_full_payload_output():
                    self.accumulate_full_payload_output(req_id, rows, state)
                sampled.append([frame[0]])
                outputs.append(rows)
        output = OmniModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: at for at, req_id in enumerate(req_ids)},
            sampled_token_ids=sampled,
            multimodal_outputs=outputs,
            inter_stage_outputs=None if self.fused_audio else outputs,
        )
        if self._has_connector:
            output.omni_connector_output = self.get_omni_connector_output()
        if self._profile:
            self._prof["steps"] += 1
            self._prof["reqs"] += len(req_ids)
            if self._prof["steps"] % 50 == 0:
                p = self._prof
                print(
                    f"[TTS_PROF] steps={int(p['steps'])} reqs={int(p['reqs'])} "
                    f"new={int(p['new_reqs'])} "
                    f"pf_rows={int(p['prefill_rows'])} kv_hits={int(p['kv_prefix_hits'])} "
                    f"voc_calls={int(p['voc_calls'])} | "
                    f"npu_enc={p['npu_enc']:.2f}s (admit={p['admit']:.2f}s) pf={p['prefill']:.2f}s "
                    f"fwd={p['fwd']:.2f}s samp={p['samp']:.2f}s frm={p['frames']:.2f}s "
                    f"frows={p['frows']:.2f}s voc={p['voc']:.2f}s outside={p['outside']:.2f}s",
                    flush=True,
                )
            self._last_exit = time.perf_counter()
        return output

    def _alloc_slot(self, want_key: tuple[Any, ...] | None) -> tuple[int | None, bool]:
        if not (
            self._use_fast_talker and hasattr(self._speaker(), "fast_decode") and self._free_slots
        ):
            return None, False
        staged = getattr(self, "_staged_fast_slots", None)
        active = len(getattr(self, "requests", ()))
        wave_limit = ((active + 8) // 8) * 8
        if want_key is not None and not self.prompts._disable_voice_cache:
            for idx, candidate in enumerate(self._free_slots):
                if candidate >= wave_limit:
                    break
                cached = self._slot_prefixes.get(candidate)
                if cached is not None and cached[0] == want_key:
                    slot = self._free_slots.pop(idx)
                    if staged is not None:
                        staged.discard(slot)
                    return slot, True
        for idx, candidate in enumerate(self._free_slots):
            if candidate >= wave_limit:
                break
            if candidate not in self._slot_prefixes:
                slot = self._free_slots.pop(idx)
                if staged is not None:
                    staged.discard(slot)
                return slot, False
        slot = self._free_slots.pop(0)
        self._slot_prefixes.pop(slot, None)
        if staged is not None:
            staged.discard(slot)
        return slot, False

    def _admit(
        self,
        new: Any,
        info: dict[str, Any] | None = None,
        encoded: tuple[list[list[int]] | None, engine.HbmTensor | None] | None = None,
        *,
        demand: int = 1,
    ) -> State:
        if info is None:
            info = deserialize_additional_information(getattr(new, "additional_information", None))
        want_key = self.prompts.peek_prefix_key(info)
        slot, slot_kv_hit = self._alloc_slot(want_key)
        built = self.prompts.build(info, encoded=encoded, skip_prefix=slot_kv_hit)
        if slot_kv_hit and (built.prefix_key != want_key or built.prefix_len <= 0):
            slot_kv_hit = False
            if slot is not None:
                self._slot_prefixes.pop(slot, None)
            if built.prompt_offset > 0:
                built = self.prompts.build(info, encoded=encoded, skip_prefix=False)
        if slot_kv_hit and self._profile:
            self._prof["kv_prefix_hits"] += 1
        prompt, texts = built.prompt, built.texts
        rows = len(new.prompt_token_ids)
        if built.prompt_len > rows:
            raise ValueError(
                f"{new.req_id}: {built.prompt_len} prompt rows for {rows} placeholders"
            )
        if built.prompt_len < rows:
            prompt = self.prompts.padded(prompt, rows - built.prompt_offset)
        sp = getattr(new, "sampling_params", None)
        max_tokens = int(getattr(sp, "max_tokens", None) or 2048)
        ref_hist = list(built.reference[-self.context_frames :]) if built.reference else []
        eff_ramp = (
            self.busy_chunk_ramp
            if (self.busy_chunk_ramp is not None and demand > self.busy_streams)
            else self.chunk_ramp
        )
        pending_prefix = (
            (built.prefix_key, built.prefix_len)
            if (
                not slot_kv_hit
                and slot is not None
                and built.prefix_key is not None
                and built.prefix_len > 0
                and not self.prompts._disable_voice_cache
            )
            else None
        )
        return State(
            req_id=new.req_id,
            blocks=list(new.block_ids[0]),
            prompt=prompt,
            texts=texts,
            sampler=Sampler.of(sp, self.prompts.eos),
            computed=new.num_computed_tokens,
            reference=None if self.fused_audio else built.reference,
            max_tokens=max_tokens,
            audio_history=ref_hist,
            effective_ramp=eff_ramp,
            slot=slot,
            prompt_offset=built.prompt_offset,
            prompt_len=rows,
            kv_prefix_len=built.prefix_len if slot_kv_hit else 0,
            pending_prefix=pending_prefix,
            prefill_contiguous_end=0,
            target_text_tokens=built.target_text_tokens,
        )

    def _chunk_target(self, state: State) -> int:
        if self.busy_chunk_ramp is not None:
            if state.chunk_index == 0 and len(self.requests) > self.busy_streams:
                state.effective_ramp = self.busy_chunk_ramp
            return state.next_chunk_target()
        base = state.next_chunk_target()
        # Fallback load-adaptive ramp when busy_chunk_ramp is not explicitly configured.
        if len(self.requests) >= 8 and base < 16:
            return 12 if state.chunk_index == 0 else max(base, 25)
        return base

    def _should_rescue(
        self,
        *,
        is_done: bool,
        n_pending: int,
        target: int,
        raw_margin_s: float | None,
    ) -> bool:
        rescue_margin_s = getattr(self, "rescue_margin_s", 0.12)
        return (
            rescue_margin_s > 0.0
            and not is_done
            and n_pending > 0
            and target <= 64
            and raw_margin_s is not None
            and raw_margin_s < rescue_margin_s
        )

    def _positions(self, req_id: str, count: int) -> range:
        state = self.requests[req_id]
        return range(state.computed, state.computed + count)

    def _rows(self, state: State, positions: list[int]) -> engine.HbmTensor:
        """The device rows of a request's `positions`: its prompt's, or the row after its last
        frame."""
        length = state.prompt_len
        if positions[-1] < length:
            lo = positions[0] - state.prompt_offset
            hi = positions[-1] - state.prompt_offset + 1
            return state.prompt[lo:hi]
        if len(positions) != 1 or positions[0] != length + len(state.output_token_ids) - 1:
            raise RuntimeError(f"{state.req_id}: positions {positions} past its prompt")
        if state.next is None:
            raise RuntimeError(f"{state.req_id}: a frame row before its first frame")
        return state.next

    def _ensure_host_next(self, states: list[State]) -> None:
        missing = [s for s in states if s.next is None and s.last_frame is not None]
        if not missing:
            return
        prev_frames = [s.last_frame for s in missing]
        texts = []
        for state in missing:
            step = len(state.output_token_ids) - 1
            texts.append(state.texts[step] if 0 <= step < len(state.texts) else self.prompts.pad)
        rows = self._speaker().frame_rows(prev_frames, texts)  # type: ignore[arg-type]
        for at, state in enumerate(missing):
            state.next = rows[at : at + 1]
            state.on_device_next = False

    def _next(self, states: list[State], frames: list[list[int]]) -> None:
        """Each request's row after its new frame: the frame's rows summed, then its next text
        row, or the text pad's past its text."""
        texts = []
        for state in states:
            step = len(state.output_token_ids)
            texts.append(state.texts[step] if step < len(state.texts) else self.prompts.pad)
        rows = self._speaker().frame_rows(frames, texts)
        for at, state in enumerate(states):
            state.next = rows[at : at + 1]

    def _subtalker(self) -> dict[str, float | int]:
        params = self.subtalker
        if not params.get("do_sample", True):
            return {"temperature": 0.0}
        return {
            "temperature": float(params.get("temperature", 0.9)),
            "top_k": max(int(params.get("top_k", 0)), 0),
            "top_p": float(params.get("top_p", 1.0)),
        }

    def _speaker(self) -> engine.qwen3_tts.Speaker:
        if self.speaker is None:
            raise RuntimeError("load_model must precede the speaker's use")
        return self.speaker


class Prompts:
    """A Base voice clone's talker prompt as vLLM-Omni's prompt builder lays it out, its rows built
    on the device: the role's text rows, then the text pad over the codec's think prefill and over
    the speaker's embedding, the text bos over the codec pad, then the text's rows.

    - Streaming, Base's default: the text's first row over the codec bos ends the prompt, and its
      later rows and the text eos follow one a frame.
    - Non-streaming: the text's rows and eos over the codec pad, then the text pad over the codec
      bos, end the prompt; the text pad follows every frame.
    """

    def __init__(
        self,
        model_config: Any,
        directory: str,
        speaker: engine.qwen3_tts.Speaker,
        device: engine.Device,
    ) -> None:
        config = model_config.hf_config
        if getattr(config, "tts_model_type", "base") != "base":
            raise NotImplementedError(
                "Qwen3-TTS supports only Base; CustomVoice and VoiceDesign are unsupported"
            )
        self.config, self.talker = config, config.talker_config
        self.speaker, self.device = speaker, device
        self.eos = int(self.talker.codec_eos_token_id)
        self.audio = audio(config, directory, device)
        self.tokenizer = tokenizer(directory)
        specials = [config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id]
        projected = speaker.text([int(token) for token in specials])
        self.bos, self.text_eos, self.pad = (projected[at : at + 1] for at in range(3))
        self.voices: OrderedDict[str, engine.HbmTensor] = OrderedDict()
        self.references: OrderedDict[str, list[list[int]]] = OrderedDict()
        self._disable_voice_cache = os.environ.get("FURIOSA_DISABLE_VOICE_CACHE", "0") == "1"
        shared_dir = os.environ.get("FURIOSA_SHARED_VOICE_CACHE_DIR", "").strip()
        self._shared_voice_dir: Path | None = (
            Path(shared_dir) if (shared_dir and not self._disable_voice_cache) else None
        )
        if self._shared_voice_dir is not None:
            self._shared_voice_dir.mkdir(parents=True, exist_ok=True)
        self._max_voices: int = VOICES
        self._max_text_cache: int = TEXT_CACHE
        self._ref_codec_sums: OrderedDict[str, engine.HbmTensor] = OrderedDict()
        self._ref_text_ids: OrderedDict[str, list[int]] = OrderedDict()
        self._voice_prefixes: OrderedDict[tuple[Any, ...], CachedVoicePrefix] = OrderedDict()
        self._text_rows: OrderedDict[int, engine.HbmTensor] = OrderedDict()
        self._text_table_chunk: int = 16384
        self._text_table_vocab: int = 0
        self._text_table_chunks: list[engine.HbmTensor] = []
        if os.environ.get("FURIOSA_PRECOMPUTE_TEXT_TABLE", "1") != "0":
            vocab = int(getattr(self.talker, "text_vocab_size", 0) or 0)
            if vocab > 0:
                self._text_table_chunks = [
                    speaker.text(list(range(lo, min(lo + self._text_table_chunk, vocab))))
                    for lo in range(0, vocab, self._text_table_chunk)
                ]
                self._text_table_vocab = vocab
        self._zero_row: engine.HbmTensor | None = None
        self._raw_clips: OrderedDict[str, Any] = OrderedDict()
        self._pads: dict[int, engine.HbmTensor] = {}
        fixed_codec_ids = [
            PAD,
            int(self.talker.codec_bos_id),
            int(self.talker.codec_think_id),
            int(self.talker.codec_nothink_id),
            int(self.talker.codec_think_bos_id),
            int(self.talker.codec_think_eos_id),
        ] + [int(v) for v in (getattr(self.talker, "codec_language_id", None) or {}).values()]
        unique_codec_ids = list(dict.fromkeys(fixed_codec_ids))
        codec_rows = speaker.codec(unique_codec_ids)
        self._codec_cache: dict[int, engine.HbmTensor] = {
            cid: codec_rows[at : at + 1] for at, cid in enumerate(unique_codec_ids)
        }

    def _evict_voice_key(self, old_key: str) -> None:
        self._ref_codec_sums.pop(old_key, None)
        stale = [k for k in self._voice_prefixes if k[0] == old_key]
        for k in stale:
            self._voice_prefixes.pop(k, None)

    def _shared_voice_paths(self, key: str) -> tuple[Path, Path] | None:
        shared_dir: Path | None = getattr(self, "_shared_voice_dir", None)
        if shared_dir is None or self._disable_voice_cache:
            return None
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).hexdigest()
        return shared_dir / f"{digest}.codes", shared_dir / f"{digest}.emb"

    def _load_shared_voice(
        self, key: str, *, need_codes: bool, need_emb: bool
    ) -> tuple[list[list[int]] | None, engine.HbmTensor | None]:
        paths = self._shared_voice_paths(key)
        if paths is None:
            return None, None
        codes_path, emb_path = paths
        codes: list[list[int]] | None = None
        emb: engine.HbmTensor | None = None
        if need_codes:
            try:
                raw = codes_path.read_bytes()
                if raw and len(raw) % (GROUPS * 4) == 0:
                    codes = np.frombuffer(raw, dtype="<i4").reshape(-1, GROUPS).tolist()
                    for old_key in _lru_put(self.references, key, codes, self._max_voices):
                        self._evict_voice_key(old_key)
            except OSError:
                pass
        if need_emb:
            try:
                raw = emb_path.read_bytes()
                if raw and len(raw) % 2 == 0:
                    tensor = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(1, -1)
                    emb = upload(self.device, tensor)
                    for old_key in _lru_put(self.voices, key, emb, self._max_voices):
                        self._evict_voice_key(old_key)
            except OSError:
                pass
        return codes, emb

    def _store_shared_voice(
        self,
        key: str,
        *,
        codes: list[list[int]] | None = None,
        emb: engine.HbmTensor | None = None,
    ) -> None:
        paths = self._shared_voice_paths(key)
        if paths is None:
            return
        codes_path, emb_path = paths
        suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"
        if codes is not None and not codes_path.exists():
            tmp = Path(f"{codes_path}{suffix}")
            try:
                raw = np.asarray(codes, dtype="<i4").reshape(-1, GROUPS).tobytes()
                tmp.write_bytes(raw)
                os.replace(tmp, codes_path)
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        if emb is not None and not emb_path.exists():
            tmp = Path(f"{emb_path}{suffix}")
            try:
                if hasattr(emb, "to_host"):
                    arr = np.asarray(emb.to_host().numpy(), dtype=np.float32).reshape(-1)
                    raw = (arr.view(np.uint32) >> 16).astype("<u2").tobytes()
                elif isinstance(emb, torch.Tensor):
                    raw = (
                        emb.detach()
                        .cpu()
                        .to(torch.bfloat16)
                        .contiguous()
                        .view(torch.uint16)
                        .numpy()
                        .astype("<u2")
                        .tobytes()
                    )
                else:
                    return
                tmp.write_bytes(raw)
                os.replace(tmp, emb_path)
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _encode_request(self, info: dict[str, Any]) -> tuple[object, str | None, bool, bool] | None:
        key = _first(info.get(REF_AUDIO_CACHE_KEY), None)
        key = key if isinstance(key, str) and key else None
        clips = info.get("ref_audio")
        clip = clips[0] if isinstance(clips, list) and clips else None
        if self._disable_voice_cache and key is not None:
            if clip is not None:
                _lru_put(self._raw_clips, key, clip, self._max_voices)
            else:
                clip = self._raw_clips.get(key)
        if clip is None:
            return None
        prompt = info.get("voice_clone_prompt")
        prompt = _first(prompt, None) if isinstance(prompt, list) else prompt
        in_context = not _true(info.get("x_vector_only_mode"))
        if isinstance(prompt, dict) and isinstance(prompt.get("icl_mode"), bool):
            in_context = prompt["icl_mode"]
        need_codes = (
            in_context
            and _frames(prompt.get("ref_code") if isinstance(prompt, dict) else None) is None
        )
        need_emb = not (
            isinstance(prompt, dict)
            and prompt.get("ref_spk_embedding") is not None
            and len(prompt.get("ref_spk_embedding")) > 0
        )
        if key is not None and not self._disable_voice_cache:
            if need_codes and key in self.references:
                need_codes = False
            if need_emb and key in self.voices:
                need_emb = False
            if need_codes or need_emb:
                shared_codes, shared_emb = self._load_shared_voice(
                    key, need_codes=need_codes, need_emb=need_emb
                )
                if shared_codes is not None:
                    need_codes = False
                if shared_emb is not None:
                    need_emb = False
        if not (need_codes or need_emb):
            return None
        return clip, key, need_codes, need_emb

    def prestage_audio(self, info: dict[str, Any]) -> None:
        """Kick off background WAV decode, resampling, and 128-bin mel STFT ahead of NPU use."""
        spec = self._encode_request(info)
        if spec is None:
            return
        clip, key, _, need_emb = spec
        if key is not None and not self._disable_voice_cache:
            self.audio.prestage(clip, cache_key=key, need_emb=need_emb)

    def submit_encode_batch(
        self, new_infos: dict[str, dict[str, Any]]
    ) -> list[
        tuple[
            list[str], str | None, bool, bool, Future[tuple[np.ndarray, Future[np.ndarray] | None]]
        ]
    ]:
        """Submit host audio decode/resample/mel work for all uncached new requests onto background
        threads before running NPU speech/speaker encoders."""
        plan: list[
            tuple[
                list[str],
                str | None,
                bool,
                bool,
                Future[tuple[np.ndarray, Future[np.ndarray] | None]],
            ]
        ] = []
        by_key: dict[str, int] = {}
        for req_id, info in new_infos.items():
            spec = self._encode_request(info)
            if spec is None:
                continue
            clip, key, need_codes, need_emb = spec
            if key is not None and not self._disable_voice_cache and key in by_key:
                idx = by_key[key]
                rids, k, old_codes, old_emb, fut = plan[idx]
                rids.append(req_id)
                if need_emb and not old_emb:
                    fut = self.audio.submit_prepare(clip, need_emb=True, cache_key=key)
                plan[idx] = (rids, k, old_codes or need_codes, old_emb or need_emb, fut)
                continue
            fut = self.audio.submit_prepare(
                clip,
                need_emb=need_emb,
                cache_key=None if self._disable_voice_cache else key,
            )
            if key is not None and not self._disable_voice_cache:
                by_key[key] = len(plan)
            plan.append(([req_id], key, need_codes, need_emb, fut))
        return plan

    def finish_encode_batch(
        self,
        plan: list[
            tuple[
                list[str],
                str | None,
                bool,
                bool,
                Future[tuple[np.ndarray, Future[np.ndarray] | None]],
            ]
        ],
    ) -> dict[str, tuple[list[list[int]] | None, engine.HbmTensor | None] | None]:
        encoded_map: dict[str, tuple[list[list[int]] | None, engine.HbmTensor | None] | None] = {}
        for req_ids, key, need_codes, need_emb, fut in plan:
            shared_codes: list[list[int]] | None = None
            shared_emb: engine.HbmTensor | None = None
            if key is not None and not self._disable_voice_cache:
                shared_codes, shared_emb = self._load_shared_voice(
                    key, need_codes=need_codes, need_emb=need_emb
                )
            rem_codes = need_codes and shared_codes is None
            rem_emb = need_emb and shared_emb is None
            if rem_codes or rem_emb:
                wave, mel_fut = fut.result()
                enc_codes, enc_emb = self.audio.encode_prepared(
                    wave, mel_fut, need_codes=rem_codes, need_emb=rem_emb
                )
                if key is not None and not self._disable_voice_cache:
                    self._store_shared_voice(key, codes=enc_codes, emb=enc_emb)
            else:
                enc_codes, enc_emb = None, None
            result = (
                enc_codes if enc_codes is not None else shared_codes,
                enc_emb if enc_emb is not None else shared_emb,
            )
            for req_id in req_ids:
                encoded_map[req_id] = result
        return encoded_map

    def encode_npu(
        self, info: dict[str, Any]
    ) -> tuple[list[list[int]] | None, engine.HbmTensor | None] | None:
        """Run on-NPU Mimi+RVQ and ECAPA voice-clone encoding for uncached `ref_audio`."""
        spec = self._encode_request(info)
        if spec is None:
            return None
        clip, key, need_codes, need_emb = spec
        fut = self.audio.submit_prepare(
            clip, need_emb=need_emb, cache_key=None if self._disable_voice_cache else key
        )
        wave, mel_fut = fut.result()
        result = self.audio.encode_prepared(wave, mel_fut, need_codes=need_codes, need_emb=need_emb)
        if key is not None and not self._disable_voice_cache:
            self._store_shared_voice(key, codes=result[0], emb=result[1])
        return result

    def _project_text(self, ids: Sequence[int]) -> list[engine.HbmTensor]:
        if not ids:
            return []
        chunks = self._text_table_chunks
        if chunks:
            vocab = self._text_table_vocab
            if all(0 <= tid < vocab for tid in ids):
                return [chunks[tid >> 14][tid & 16383 : (tid & 16383) + 1] for tid in ids]
        if self._max_text_cache <= 0 or len(ids) > self._max_text_cache:
            projected = self.speaker.text(list(ids))
            return [projected[at : at + 1] for at in range(len(ids))]
        missing = list(dict.fromkeys(tid for tid in ids if tid not in self._text_rows))
        if missing:
            projected = self.speaker.text(missing)
            for at, tid in enumerate(missing):
                _lru_put(self._text_rows, tid, projected[at : at + 1], self._max_text_cache)
        out: list[engine.HbmTensor] = []
        for tid in ids:
            self._text_rows.move_to_end(tid)
            out.append(self._text_rows[tid])
        return out

    def _ref_sums(self, cache_key: str | None, frames: list[list[int]]) -> engine.HbmTensor:
        if (
            cache_key is not None
            and not self._disable_voice_cache
            and cache_key in self._ref_codec_sums
        ):
            self._ref_codec_sums.move_to_end(cache_key)
            return self._ref_codec_sums[cache_key]
        if self._zero_row is None:
            self._zero_row = self.speaker.add([(None, None)])
        zero = self._zero_row
        if len(frames) <= 128:
            sums = self.speaker.frame_rows(frames, [zero] * len(frames))
        else:
            pairs: list[tuple[engine.HbmTensor | None, engine.HbmTensor | None]] = []
            for at in range(0, len(frames), 128):
                chunk = frames[at : at + 128]
                blk = self.speaker.frame_rows(chunk, [zero] * len(chunk))
                pairs.extend((blk[r : r + 1], None) for r in range(blk.shape[0]))
            sums = self.speaker.add(pairs)
        if cache_key is not None and not self._disable_voice_cache:
            _lru_put(self._ref_codec_sums, cache_key, sums, self._max_voices)
        return sums

    def _text_ids(self, info: dict[str, Any]) -> list[int]:
        pre_ids = _first(info.get(PRECOMPUTED_TEXT_IDS_KEY), None)
        if isinstance(pre_ids, (list, tuple)) and len(pre_ids) >= 8:
            return [int(t) for t in pre_ids]
        text = _first(info.get("text"), "")
        return self.tokenizer(build_assistant_text(text))["input_ids"]

    def _heading_ids(self, info: dict[str, Any]) -> list[int]:
        instruct = _first(info.get("instruct"), "")
        if isinstance(instruct, str) and instruct.strip():
            return self.tokenizer(build_instruct_text(instruct))["input_ids"]
        return []

    def _language_id(self, info: dict[str, Any]) -> int | None:
        language = _first(info.get("language"), "Auto")
        if isinstance(language, str) and language.lower() != "auto":
            val = self.talker.codec_language_id.get(language.lower())
            return int(val) if val is not None else None
        return None

    def _ref_ids_for(self, info: dict[str, Any], prompt: dict[str, Any]) -> list[int] | None:
        ids = _ids(info.get("ref_ids")) or _ids(prompt.get("ref_ids") or prompt.get("ref_id"))
        if ids is not None:
            return ids[3:-2]
        said = _first(info.get("ref_text"), None) or _first(prompt.get("ref_text"), None)
        if not isinstance(said, str) or not said.strip():
            return None
        if not self._disable_voice_cache and said in self._ref_text_ids:
            self._ref_text_ids.move_to_end(said)
            return self._ref_text_ids[said]
        ref_ids = self.tokenizer(build_ref_text(said))["input_ids"][3:-2]
        if not self._disable_voice_cache:
            _lru_put(self._ref_text_ids, said, ref_ids, self._max_voices)
        return ref_ids

    def _has_custom_voice_prompt(self, prompt: object) -> bool:
        if not isinstance(prompt, dict):
            return False
        if _frames(prompt.get("ref_code")) is not None:
            return True
        given = prompt.get("ref_spk_embedding")
        return given is not None and len(given) > 0

    def peek_prefix_key(self, info: dict[str, Any]) -> tuple[Any, ...] | None:
        """Return the cached immutable voice prefix key if resident, else None."""
        if self._disable_voice_cache or not _streaming(info):
            return None
        if _first(info.get("task_type"), "Base") != "Base":
            return None
        prompt = info.get("voice_clone_prompt")
        prompt = _first(prompt, None) if isinstance(prompt, list) else prompt
        if self._has_custom_voice_prompt(prompt):
            return None
        in_context = not _true(info.get("x_vector_only_mode"))
        if isinstance(prompt, dict) and isinstance(prompt.get("icl_mode"), bool):
            in_context = prompt["icl_mode"]
        if not in_context:
            return None
        key = _first(info.get(REF_AUDIO_CACHE_KEY), None)
        if not isinstance(key, str) or not key:
            return None
        if key not in self.references or key not in self.voices:
            return None
        said = self._ref_ids_for(info, prompt if isinstance(prompt, dict) else {})
        if said is None:
            return None
        ids = self._text_ids(info)
        heading = self._heading_ids(info)
        language_id = self._language_id(info)
        prefix_key = (
            key,
            language_id,
            tuple(heading),
            tuple(ids[:3]),
            tuple(said),
            True,
            len(self.references[key]),
        )
        return prefix_key if prefix_key in self._voice_prefixes else None

    def build(
        self,
        info: dict[str, Any],
        encoded: tuple[list[list[int]] | None, engine.HbmTensor | None] | None = None,
        *,
        skip_prefix: bool = False,
    ) -> Built:
        """The prompt rows of the request `info` describes, the text rows its frames read, and
        the reference clip's codec frames an in-context clone reads."""
        task = _first(info.get("task_type"), "Base")
        if task != "Base":
            raise NotImplementedError(f"the {task} task's talker is not served; Base is")
        prompt = info.get("voice_clone_prompt")
        prompt = _first(prompt, None) if isinstance(prompt, list) else prompt
        in_context = not _true(info.get("x_vector_only_mode"))
        if isinstance(prompt, dict) and isinstance(prompt.get("icl_mode"), bool):
            in_context = prompt["icl_mode"]
        ids = self._text_ids(info)
        pre_codes, pre_emb = encoded if encoded is not None else (None, None)
        reference = self._reference(info, prompt, pre_codes=pre_codes) if in_context else None
        heading = self._heading_ids(info)
        body = ids[3:-5]
        said = reference.ids if reference is not None else []
        streaming = _streaming(info)

        talker = self.talker
        language_id = self._language_id(info)
        prefill = (
            [talker.codec_nothink_id, talker.codec_think_bos_id, talker.codec_think_eos_id]
            if language_id is None
            else [
                talker.codec_think_id,
                talker.codec_think_bos_id,
                int(language_id),
                talker.codec_think_eos_id,
            ]
        )
        prefill_ids = [int(id) for id in prefill]
        missing = [
            cid
            for cid in prefill_ids + [PAD, int(talker.codec_bos_id)]
            if cid not in self._codec_cache
        ]
        if missing:
            extra_rows = self.speaker.codec(missing)
            for at, cid in enumerate(missing):
                self._codec_cache[cid] = extra_rows[at : at + 1]
        prefill_rows = [self._codec_cache[cid] for cid in prefill_ids]
        codec_pad = self._codec_cache[PAD]
        codec_bos = self._codec_cache[int(talker.codec_bos_id)]
        voice = self._voice(info, prompt, pre_emb=pre_emb)

        key = _first(info.get(REF_AUDIO_CACHE_KEY), None)
        key = key if isinstance(key, str) and key else None
        can_cache_prefix = (
            reference is not None
            and streaming
            and key is not None
            and not self._disable_voice_cache
            and not self._has_custom_voice_prompt(prompt)
        )
        if can_cache_prefix:
            assert reference is not None
            assert key is not None
            ref_sums = self._ref_sums(key, reference.frames)
            prefix_key = (
                key,
                language_id,
                tuple(heading),
                tuple(ids[:3]),
                tuple(said),
                True,
                len(reference.frames),
            )
            cached_prefix = self._voice_prefixes.get(prefix_key)
            if cached_prefix is not None:
                self._voice_prefixes.move_to_end(prefix_key)
            else:
                prefix_text_rows = self._project_text(heading + ids[:3] + said)
                h_len = len(heading)
                heading_rows = prefix_text_rows[:h_len]
                role_rows = prefix_text_rows[h_len : h_len + 3]
                said_rows = prefix_text_rows[h_len + 3 :]
                prefix_pairs: list[tuple[engine.HbmTensor | None, engine.HbmTensor | None]] = [
                    (t, None) for t in heading_rows + role_rows
                ]
                prefix_pairs += [(self.pad, row) for row in prefill_rows]
                prefix_pairs += [(self.pad, voice), (self.bos, codec_pad)]
                if said_rows:
                    prefix_pairs.append((said_rows[0], codec_bos))
                    n_folded = min(len(said_rows) - 1, len(reference.frames))
                    for i in range(n_folded):
                        prefix_pairs.append((said_rows[1 + i], ref_sums[i : i + 1]))
                    used_bos = True
                else:
                    n_folded = 0
                    used_bos = False
                cached_prefix = CachedVoicePrefix(
                    rows=self.speaker.add(prefix_pairs),
                    prefix_len=len(prefix_pairs),
                    ref_frames_consumed=n_folded,
                    used_bos=used_bos,
                )
                _lru_put(self._voice_prefixes, prefix_key, cached_prefix, self._max_voices)

            count = len(reference.frames) + 1
            consumed = (1 + cached_prefix.ref_frames_consumed) if cached_prefix.used_bos else 0
            rem_count = count - consumed
            leftover_said = self._project_text(said[consumed:]) if len(said) > consumed else []
            body_rows = self._project_text(body)
            rem_texts = leftover_said + body_rows + [self.text_eos]
            rem_over = rem_texts[:rem_count] + [self.pad] * max(0, rem_count - len(rem_texts))
            trailing = rem_texts[rem_count:]
            tail_pairs: list[tuple[engine.HbmTensor | None, engine.HbmTensor | None]] = []
            if not cached_prefix.used_bos:
                tail_pairs.append((rem_over[0], codec_bos))
                for i in range(len(reference.frames)):
                    tail_pairs.append((rem_over[1 + i], ref_sums[i : i + 1]))
            else:
                base_frame = cached_prefix.ref_frames_consumed
                for i in range(rem_count):
                    tail_pairs.append((rem_over[i], ref_sums[base_frame + i : base_frame + i + 1]))

            total_len = cached_prefix.prefix_len + len(tail_pairs)
            kv_prefix_len = min(cached_prefix.prefix_len, total_len - 1)
            if not tail_pairs:
                return Built(
                    prompt=cached_prefix.rows,
                    texts=trailing,
                    reference=reference.frames,
                    target_text_tokens=len(body),
                    prefix_key=prefix_key,
                    prefix_len=kv_prefix_len,
                    prompt_offset=0,
                    prompt_len=total_len,
                )
            if skip_prefix:
                return Built(
                    prompt=self.speaker.add(tail_pairs),
                    texts=trailing,
                    reference=reference.frames,
                    target_text_tokens=len(body),
                    prefix_key=prefix_key,
                    prefix_len=kv_prefix_len,
                    prompt_offset=cached_prefix.prefix_len,
                    prompt_len=total_len,
                )
            if hasattr(self.speaker, "add_with_prefix"):
                prompt_rows = self.speaker.add_with_prefix(cached_prefix.rows, tail_pairs)
            else:
                full_pairs: list[tuple[engine.HbmTensor | None, engine.HbmTensor | None]] = [
                    (cached_prefix.rows[i : i + 1], None) for i in range(cached_prefix.prefix_len)
                ] + tail_pairs
                prompt_rows = self.speaker.add(full_pairs)
            return Built(
                prompt=prompt_rows,
                texts=trailing,
                reference=reference.frames,
                target_text_tokens=len(body),
                prefix_key=prefix_key,
                prefix_len=kv_prefix_len,
                prompt_offset=0,
                prompt_len=total_len,
            )

        projected = self.speaker.text(heading + ids[:3] + said + body)
        row = lambda at: projected[at : at + 1]  # noqa: E731
        heading_rows = [row(at) for at in range(len(heading))]
        role = [row(len(heading) + at) for at in range(3)]
        start = len(heading) + 3
        texts = [row(start + at) for at in range(len(said) + len(body))] + [self.text_eos]

        pairs: list[tuple[engine.HbmTensor | None, engine.HbmTensor | None]] = [
            (text_row, None) for text_row in heading_rows + role
        ]
        pairs += [(self.pad, row_c) for row_c in prefill_rows]
        pairs += [(self.pad, voice), (self.bos, codec_pad)]
        if reference is not None:
            in_ctx_pairs, texts = self._in_context(
                reference.frames, texts, (codec_pad, codec_bos), streaming
            )
            pairs += in_ctx_pairs
        elif streaming:
            pairs.append((texts.pop(0), codec_bos))
        else:
            pairs += [(text_row, codec_pad) for text_row in texts]
            pairs.append((self.pad, codec_bos))
            texts = []
        frames = reference.frames if reference is not None else None
        prompt_tensor = self.speaker.add(pairs)
        return Built(
            prompt=prompt_tensor,
            texts=texts,
            reference=frames,
            target_text_tokens=len(body),
            prefix_key=None,
            prefix_len=0,
            prompt_offset=0,
            prompt_len=int(prompt_tensor.shape[0]),
        )

    def _in_context(
        self,
        frames: list[list[int]],
        texts: list[engine.HbmTensor],
        codecs: tuple[engine.HbmTensor, engine.HbmTensor],
        streaming: bool,
    ) -> tuple[
        list[tuple[engine.HbmTensor | None, engine.HbmTensor | None]], list[engine.HbmTensor]
    ]:
        """The in-context pairs of the reference's codec frames and the reference's and the
        request's text rows, and the text rows the frames read after them, as vLLM-Omni's
        `_generate_icl_prompt` lays them out: the codec bos, then each frame's sixteen rows summed,
        over the text rows or the text pad. Returning pairs directly folds the heading/first row
        into `build`'s single `speaker.add(pairs)` launch."""
        codec_pad, codec_bos = codecs
        count = len(frames) + 1
        if not streaming:
            rows = self._summed(frames, [self.pad] * len(frames))
            heading: list[tuple[engine.HbmTensor | None, engine.HbmTensor | None]] = [
                (text, codec_pad) for text in texts
            ] + [(self.pad, codec_bos)]
            return heading + [(row, None) for row in rows], []
        over = texts[:count] + [self.pad] * (count - len(texts))
        summed = self._summed(frames, over[1:])
        return [(over[0], codec_bos)] + [(row, None) for row in summed], texts[count:]

    def _summed(
        self, frames: list[list[int]], texts: list[engine.HbmTensor]
    ) -> list[engine.HbmTensor]:
        """Each frame's sixteen codebook rows summed, over its text row; a block of frames a
        call."""
        rows: list[engine.HbmTensor] = []
        for at in range(0, len(frames), FRAME_BLOCK):
            block = self.speaker.frame_rows(
                frames[at : at + FRAME_BLOCK], texts[at : at + FRAME_BLOCK]
            )
            rows += [block[row : row + 1] for row in range(block.shape[0])]
        return rows

    def padded(self, prompt: engine.HbmTensor, rows: int) -> engine.HbmTensor:
        """`prompt` and text pad rows after it, `rows` in all."""
        pairs = [(prompt[at : at + 1], None) for at in range(prompt.shape[0])]
        pairs += [(self.pad, None)] * (rows - prompt.shape[0])
        return self.speaker.add(pairs)

    def pads(self, count: int) -> engine.HbmTensor:
        """`count` codec pad tokens, which the rows' overrides replace (cached by length)."""
        cached = self._pads.get(count)
        if cached is None:
            cached = upload(self.device, torch.full((count,), PAD, dtype=torch.int32))
            self._pads[count] = cached
        return cached

    def _reference(
        self,
        info: dict[str, Any],
        prompt: object,
        pre_codes: list[list[int]] | None = None,
    ) -> Reference | None:
        """An in-context clone's reference text and codec frames: the prompt's own frames, else
        those of a clip sent before under the same artifact key, else the clip's, which the
        engine's speech encoder computes; none without a reference text, as vLLM-Omni's builder
        falls back to the speaker embedding alone."""
        prompt_dict = prompt if isinstance(prompt, dict) else {}
        ref_ids = self._ref_ids_for(info, prompt_dict)
        if ref_ids is None:
            return None
        frames = _frames(prompt_dict.get("ref_code"))
        key = _first(info.get(REF_AUDIO_CACHE_KEY), None)
        key = key if isinstance(key, str) and key else None
        if frames is None:
            if pre_codes is not None:
                frames = pre_codes
            elif key is not None and not self._disable_voice_cache and key in self.references:
                self.references.move_to_end(key)
                frames = self.references[key]
            else:
                shared_codes = (
                    self._load_shared_voice(key, need_codes=True, need_emb=False)[0]
                    if (key is not None and not self._disable_voice_cache)
                    else None
                )
                if shared_codes is not None:
                    frames = shared_codes
                else:
                    clips = info.get("ref_audio")
                    if isinstance(clips, list) and clips:
                        frames = self.audio.codes(clips[0])
                        if key is not None and not self._disable_voice_cache:
                            self._store_shared_voice(key, codes=frames)
                    else:
                        raise ValueError("an in-context clone requires `ref_audio` or `ref_code`")
            if key is not None and not self._disable_voice_cache:
                for old_key in _lru_put(self.references, key, frames, self._max_voices):
                    self._evict_voice_key(old_key)
        return Reference(ref_ids, frames)

    def _voice(
        self,
        info: dict[str, Any],
        prompt: object,
        pre_emb: engine.HbmTensor | None = None,
    ) -> engine.HbmTensor:
        """The speaker embedding row of the request: the prompt's own, else the reference clip's,
        or the row of a clip an earlier request sent under the same artifact key."""
        given = prompt.get("ref_spk_embedding") if isinstance(prompt, dict) else None
        if given is not None and len(given) > 0:
            embedding = torch.as_tensor(given, dtype=torch.float32).reshape(-1)
            return upload(self.device, embedding.to(torch.bfloat16).reshape(1, -1))
        key = _first(info.get(REF_AUDIO_CACHE_KEY), None)
        key = key if isinstance(key, str) and key else None
        if pre_emb is not None:
            if key is not None and not self._disable_voice_cache:
                for old_key in _lru_put(self.voices, key, pre_emb, self._max_voices):
                    self._evict_voice_key(old_key)
            return pre_emb
        if key is not None and not self._disable_voice_cache and key in self.voices:
            self.voices.move_to_end(key)
            return self.voices[key]
        if key is not None and not self._disable_voice_cache:
            shared_emb = self._load_shared_voice(key, need_codes=False, need_emb=True)[1]
            if shared_emb is not None:
                return shared_emb
        clips = info.get("ref_audio")
        if isinstance(clips, list) and clips:
            voice = self.audio.embedding(clips[0])
            if key is not None and not self._disable_voice_cache:
                self._store_shared_voice(key, emb=voice)
                for old_key in _lru_put(self.voices, key, voice, self._max_voices):
                    self._evict_voice_key(old_key)
            return voice
        raise ValueError("Base requires `ref_audio`, or the artifact key of a clip sent before")


class Audio:
    """Reference clip voice encoding strictly on the RNGD NPU: on-device Mimi + 16-codebook RVQ
    (`SpeechEncoder.encode`) and on-device ECAPA-TDNN (`SpeakerEncoder.embed`). Host CPU runs only
    WAV decoding, resampling (when sr != 24 kHz), and the 128-bin log-mel STFT on background
    threads overlapped with NPU execution."""

    def __init__(
        self,
        rate: int,
        device: engine.Device,
        directory: str,
        config: Any,
    ) -> None:
        del config
        self.rate, self.device = rate, device
        self.resamplers: dict[int, AudioResampler] = {}
        self._resample_lock = threading.Lock()
        self.last: tuple[object, np.ndarray] | None = None
        self._prep_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts-audio-prep")
        self._mel_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts-mel")
        self._staged_lock = threading.Lock()
        self._staged: OrderedDict[
            str, tuple[bool, Future[tuple[np.ndarray, Future[np.ndarray] | None]]]
        ] = OrderedDict()
        ckpt = engine.Checkpoint(directory)
        self.speech = engine.qwen3_tts.SpeechEncoder(ckpt, device)
        self.speaker = engine.qwen3_tts.SpeakerEncoder(ckpt, device)
        warm_samples = (
            (1920, 130_000, 200_000) if os.environ.get("FURIOSA_PE_RANGE") else (1920, 250_000)
        )
        for n_samples in warm_samples:
            self.speech.encode(np.zeros(n_samples, dtype=np.float32))
        warm_mels = (300, 600, 900) if os.environ.get("FURIOSA_PE_RANGE") else (300, 900)
        last_emb = None
        for n_frames in warm_mels:
            last_emb = self.speaker.embed(np.zeros((n_frames, 128), dtype=np.float32))
        if last_emb is not None:
            _ = last_emb.to_host()

    def _decode_resample(self, clip: object) -> np.ndarray:
        wave, rate = _clip(clip)
        if rate != self.rate:
            with self._resample_lock:
                resampler = self.resamplers.get(rate)
                if resampler is None:
                    resampler = AudioResampler(target_sr=self.rate)
                    self.resamplers[rate] = resampler
                wave = resampler.resample(wave, orig_sr=rate)
        return np.ascontiguousarray(wave, dtype=np.float32)

    def _mel_np(self, wave: np.ndarray) -> np.ndarray:
        m = mel_spectrogram(
            torch.from_numpy(wave).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=self.rate,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2)[0]
        return np.ascontiguousarray(m.numpy(), dtype=np.float32)

    def _prepare_clip(
        self, clip: object, need_emb: bool
    ) -> tuple[np.ndarray, Future[np.ndarray] | None]:
        wave = self._decode_resample(clip)
        mel_fut = self._mel_pool.submit(self._mel_np, wave) if need_emb else None
        return wave, mel_fut

    def prestage(self, clip: object, *, cache_key: str, need_emb: bool = True) -> None:
        with self._staged_lock:
            existing = self._staged.get(cache_key)
            if existing is not None and (existing[0] or not need_emb):
                self._staged.move_to_end(cache_key)
                return
            fut = self._prep_pool.submit(self._prepare_clip, clip, need_emb)
            _lru_put(self._staged, cache_key, (need_emb, fut), 64)

    def submit_prepare(
        self, clip: object, *, need_emb: bool, cache_key: str | None = None
    ) -> Future[tuple[np.ndarray, Future[np.ndarray] | None]]:
        if cache_key is not None:
            with self._staged_lock:
                staged = self._staged.pop(cache_key, None)
            if staged is not None and (staged[0] or not need_emb):
                return staged[1]
        return self._prep_pool.submit(self._prepare_clip, clip, need_emb)

    def encode_prepared(
        self,
        wave: np.ndarray,
        mel_fut: Future[np.ndarray] | None,
        *,
        need_codes: bool,
        need_emb: bool,
    ) -> tuple[list[list[int]] | None, engine.HbmTensor | None]:
        codes: list[list[int]] | None = None
        if need_codes:
            codes = self.speech.encode(wave).tolist()
        emb: engine.HbmTensor | None = None
        if need_emb:
            mel = mel_fut.result() if mel_fut is not None else self._mel_np(wave)
            emb = self.speaker.embed(mel)
        return codes, emb

    def encode_both(
        self, clip: object, *, need_codes: bool, need_emb: bool
    ) -> tuple[list[list[int]] | None, engine.HbmTensor | None]:
        wave, mel_fut = self._prepare_clip(clip, need_emb=need_emb)
        return self.encode_prepared(wave, mel_fut, need_codes=need_codes, need_emb=need_emb)

    def wave(self, clip: object) -> np.ndarray:
        """The samples of `clip` at the encoders' rate, decoded and resampled once for the clip
        both encoders read."""
        if self.last is not None and self.last[0] is clip:
            return self.last[1]
        wave = self._decode_resample(clip)
        self.last = (clip, wave)
        return wave

    def codes(self, clip: object) -> list[list[int]]:
        """The codec frames of `clip`, sixteen codes each, computed strictly on the RNGD NPU."""
        return self.speech.encode(self.wave(clip)).tolist()

    def embedding(self, clip: object) -> engine.HbmTensor:
        """The speaker embedding row of `clip`, `[1, 2048]` BF16 directly on the RNGD NPU."""
        return self.speaker.embed(self._mel_np(self.wave(clip)))


def audio(config: Any, directory: str, device: engine.Device) -> Audio:
    """The checkpoint's on-device NPU speaker encoder and speech tokenizer encoder."""
    rate = int(getattr(config.speaker_encoder_config, "sample_rate", 24000))
    return Audio(rate, device, directory, config)


def tokenizer(directory: str) -> Any:
    """The text tokenizer of the checkpoint, as vLLM-Omni's prompt builder loads it."""
    import transformers

    options: dict[str, Any] = {"trust_remote_code": True, "use_fast": True}
    if transformers.__version__ < "5":
        options["fix_mistral_regex"] = True
    loaded = AutoTokenizer.from_pretrained(directory, **options)
    loaded.padding_side = "left"
    return loaded


def _clip(value: object) -> tuple[np.ndarray, int]:
    """A reference clip's mono samples and their rate: a path, URL or base64 string decoded as
    vLLM-Omni decodes it, or the `[samples, rate]` pair its API server resolves a clip into, alone
    or in a list of one."""
    match value:
        case str():
            samples, rate = load_audio_to_np(value)
        case {"array": samples, "sampling_rate": rate} | {"wav": samples, "sr": rate}:
            pass
        case [samples, rate] | (samples, rate) if _rate(rate):
            pass
        case [inner] | (inner,):
            return _clip(inner)
        case _:
            raise ValueError("a reference clip is a path, URL or base64 string, or [samples, rate]")
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    wave = np.asarray(samples, dtype=np.float32)
    if wave.ndim == 2:
        # Channels, whichever axis holds them, averaged.
        wave = wave.mean(axis=int(np.argmin(wave.shape)))
    if wave.ndim != 1 or not wave.size:
        raise ValueError("a reference clip holds one channel's samples, or a few channels'")
    return wave, int(rate)


def _rate(value: object) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and value > 0


def _streaming(info: dict[str, Any]) -> bool:
    """Whether a Base request's text follows its prompt one row a frame, Base's default, or ends its
    prompt, as vLLM-Omni's builder reads `non_streaming_mode`."""
    value = _first(info.get("non_streaming_mode"), None)
    return not value if isinstance(value, bool) else True


def upload(device: engine.Device, tensor: torch.Tensor) -> engine.HbmTensor:
    return engine.HostTensor.from_dlpack(tensor.contiguous()).to_hbm(device)


def _first(value: object, default: Any) -> Any:
    match value:
        case list() | tuple():
            return value[0] if value else default
        case None:
            return default
        case _:
            return value


def _ids(value: object) -> list[int] | None:
    """Token IDs a request passes: a list, an array or a tensor, one row or a batch of one."""
    match value:
        case None:
            return None
        case torch.Tensor() | np.ndarray():
            return [int(token) for token in np.asarray(value).reshape(-1)] or None
        case list() | tuple() if value and isinstance(value[0], (list, tuple, np.ndarray)):
            return _ids(value[0])
        case list() | tuple():
            return [int(token) for token in value] or None
        case _:
            return None


def _frames(value: object) -> list[list[int]] | None:
    """Codec frames a request passes, `[frames, 16]`, or none."""
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], torch.Tensor):
        value = value[0]
    if value is None:
        return None
    frames = np.asarray(value.cpu() if isinstance(value, torch.Tensor) else value)
    if frames.ndim == 3:
        frames = frames[0]
    if frames.ndim != 2 or frames.shape[1] != GROUPS or not len(frames):
        return None
    return frames.astype(np.int64).tolist()


def _true(value: object) -> bool:
    match value:
        case list() | tuple():
            return bool(value) and _true(value[0])
        case _:
            return bool(value)


class Worker(stage.Worker):
    model_runner_cls: ClassVar[type[stage.Runner]] = Runner  # type: ignore[assignment]
