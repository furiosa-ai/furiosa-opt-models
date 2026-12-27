"""8-PE fused Qwen3-ASR serving path (`FastAsr`) and zero-GIL `RustMelExtractor` frontend hook."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING, Final, Protocol, final

import numpy as np
import numpy.typing as npt
import torch
from vllm import envs
from vllm.platforms import current_platform
from vllm.v1.outputs import ModelRunnerOutput

import furiosa_opt_engine as engine
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.decoder import PES

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

ASR_ARCHITECTURE: Final = "Qwen3ASRForConditionalGeneration"
FAST_ASR_MAX_BATCH: Final = 64
FAST_ASR_MAX_MODEL_LEN: Final = 1024
SINK_POS: Final = 1023
EOS_TOKEN_ID: Final = 151645
FAST_ASR_NUM_LAYERS: Final = 28
FAST_ASR_NUM_KV_HEADS: Final = 8
FAST_ASR_HEAD_SIZE: Final = 128
MAX_EMBEDDED_BYTES: Final = 512 * 1024 * 1024
_PREFILL_ALIGN: Final = 64
_MEL_BINS: Final = 128
_MEL_N_FFT: Final = 400
_MEL_HOP_LENGTH: Final = 160
_MEL_SAMPLE_RATE: Final = 16000
_MEL_CACHE_LIMIT: Final = 8

_MEL_EXTRACTORS: OrderedDict[int, tuple[object, engine.qwen3_asr.RustMelExtractor]] = OrderedDict()
_rust_mel_hooked: bool = False


class _AsrRunner(Protocol):
    requests: dict[str, CachedRequestState]

    def extend(self, request: CachedRequestState, tokens: Sequence[int]) -> None: ...


def _eligible_base(vllm_config: VllmConfig) -> bool:
    if os.environ.get("FURIOSA_FAST_ASR", "1") == "0":
        return False
    model_config = vllm_config.model_config
    if not model_config:
        return False
    architectures = model_config.architectures or ()
    if ASR_ARCHITECTURE not in architectures:
        return False
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        return False
    if vllm_config.is_mm_encoder_only:
        return False
    if vllm_config.lora_config is not None:
        return False
    if vllm_config.speculative_config is not None:
        return False
    if vllm_config.kv_transfer_config is not None:
        return False
    if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16"):
        return False
    if envs.VLLM_BATCH_INVARIANT:
        return False
    if model_config.enable_sleep_mode or bool(
        getattr(vllm_config.cache_config, "enable_sleep_mode", False)
    ):
        return False
    if model_config.runner_type != "generate" or bool(
        getattr(model_config, "is_pooling_model", False)
    ):
        return False
    if getattr(model_config, "quantization", None) is not None:
        return False
    return True


def eligible(vllm_config: VllmConfig) -> bool:
    """Whether `vllm_config` should run on the 8-PE fused `FastAsr` engine instead of the paged
    generic decoder."""
    if not _eligible_base(vllm_config):
        return False
    return vllm_config.model_config.max_model_len <= FAST_ASR_MAX_MODEL_LEN


def configure(vllm_config: VllmConfig) -> bool:
    """Apply `FastAsr` platform defaults when `vllm_config` is eligible.

    If the caller omitted `--max-model-len`, `Qwen/Qwen3-ASR-1.7B-hf` inherits its 65,536-token
    text-backbone `max_position_embeddings`; clamp that default to 1,024 so plain
    `vllm serve Qwen/Qwen3-ASR-1.7B-hf` uses `FastAsr`, while an explicit `--max-model-len > 1024`
    or `FURIOSA_FAST_ASR=0` preserves the paged decoder fallback.
    """
    if _eligible_base(vllm_config):
        model_config = vllm_config.model_config
        if (
            getattr(model_config, "original_max_model_len", None) is None
            and model_config.max_model_len > FAST_ASR_MAX_MODEL_LEN
        ):
            model_config.max_model_len = FAST_ASR_MAX_MODEL_LEN
    if not eligible(vllm_config):
        return False
    vllm_config.scheduler_config.async_scheduling = False
    vllm_config.cache_config.enable_prefix_caching = False
    vllm_config.scheduler_config.max_num_seqs = min(
        vllm_config.scheduler_config.max_num_seqs, FAST_ASR_MAX_BATCH
    )
    install_rust_mel_hook()
    return True


@final
@dataclass(slots=True)
class _SlotState:
    slot: int
    prompt_len: int
    prompt_token_ids: list[int]
    device_computed: int
    vllm_computed: int
    has_audio: bool
    mm_ids: list[str]
    last_token_id: int | None = None
    decoding: bool = False


@final
@dataclass(slots=True)
class _AdmittedAudio:
    slot: int
    mm_ids: list[str]
    needs_rebind: bool


@final
@dataclass(slots=True)
class FastAsrModel:
    """Loaded 8-PE fused `FastAsr` engine with wave-aware slot allocation and bounded on-device
    `EncodedAudio` LRU cache."""

    engine_asr: engine.qwen3_asr.FastAsr
    device: engine.Device
    max_batch: int = FAST_ASR_MAX_BATCH
    free_slots: set[int] = field(init=False)
    active: dict[str, _SlotState] = field(default_factory=dict, init=False)
    audio_cache: OrderedDict[str, engine.qwen3_asr.EncodedAudio] = field(
        default_factory=OrderedDict, init=False
    )
    audio_cache_bytes: int = field(default=0, init=False)
    audio_refs: dict[str, int] = field(default_factory=dict, init=False)
    audio_pending_free: set[str] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self.free_slots = set(range(self.max_batch))

    @classmethod
    def load(cls, config: VllmConfig) -> FastAsrModel:
        """Load `FastAsr` from `config`'s checkpoint onto rank 0's physical RNGD chip."""
        located = checkpoint.located(config.model_config, config.load_config.download_dir)
        chip = current_platform.device_id_to_physical_device_id(0)
        device = engine.Device(engine.Placement([chip], PES))
        engine_asr = engine.qwen3_asr.FastAsr(located.directory, device)
        return cls(engine_asr=engine_asr, device=device, max_batch=engine_asr.max_batch)

    def alloc_slot(self, prompt_len: int, projected_total: int) -> int:
        """Allocate a wave-aware slot in `0..max_batch - 1`: pack short clips into early 8-slot
        waves and long clips into later waves to reduce wave straggler padding."""
        if not self.free_slots:
            raise RuntimeError(f"FastAsr has no free slots (max_batch={self.max_batch})")
        if self.max_batch > 32 and projected_total > 32:
            if prompt_len > 210:
                cands = [s for s in self.free_slots if s >= 48]
                slot = max(cands) if cands else max(self.free_slots)
                self.free_slots.remove(slot)
                return slot
            if prompt_len > 100:
                cands = [s for s in self.free_slots if 24 <= s < 56]
                if cands:
                    slot = min(cands)
                    self.free_slots.remove(slot)
                    return slot
        elif prompt_len > 180 and projected_total > 8:
            cap = min(self.max_batch - 1, 15 if projected_total <= 16 else 31)
            cands = [s for s in self.free_slots if s <= cap]
            if cands:
                slot = max(cands)
                self.free_slots.remove(slot)
                return slot
        slot = min(self.free_slots)
        self.free_slots.remove(slot)
        return slot

    def drop_audio(self, identifier: str) -> None:
        if (entry := self.audio_cache.pop(identifier, None)) is not None:
            self.audio_cache_bytes -= entry.nbytes
        self.audio_pending_free.discard(identifier)

    def evict_audio(self) -> None:
        for identifier in tuple(self.audio_cache):
            if self.audio_cache_bytes <= MAX_EMBEDDED_BYTES:
                break
            if self.audio_refs.get(identifier, 0) == 0:
                self.drop_audio(identifier)

    def cache_audio(self, identifier: str, audio: engine.qwen3_asr.EncodedAudio) -> None:
        if (existing := self.audio_cache.get(identifier)) is not None:
            self.audio_cache_bytes -= existing.nbytes
        self.audio_cache[identifier] = audio
        self.audio_cache.move_to_end(identifier)
        self.audio_cache_bytes += audio.nbytes

    def pin_audio(self, identifier: str) -> None:
        self.audio_pending_free.discard(identifier)
        self.audio_refs[identifier] = self.audio_refs.get(identifier, 0) + 1

    def unpin_audio(self, identifiers: Iterable[str]) -> None:
        for identifier in identifiers:
            refs = self.audio_refs.get(identifier, 0)
            if refs <= 1:
                _ = self.audio_refs.pop(identifier, None)
                if identifier in self.audio_pending_free:
                    self.drop_audio(identifier)
            else:
                self.audio_refs[identifier] = refs - 1
        self.evict_audio()

    def free_mm_hashes(self, identifiers: Iterable[str]) -> None:
        for identifier in identifiers:
            if self.audio_refs.get(identifier, 0) > 0:
                self.audio_pending_free.add(identifier)
            else:
                self.drop_audio(identifier)
        self.evict_audio()

    def clear_audio_cache(self) -> None:
        for identifier in tuple(self.audio_cache):
            if self.audio_refs.get(identifier, 0) > 0:
                self.audio_pending_free.add(identifier)
            else:
                self.drop_audio(identifier)


def _prepare_mel(feature: MultiModalFeatureSpec) -> engine.qwen3_asr.PreparedMel:
    if feature.modality != "audio":
        raise NotImplementedError(f"FastAsr supports only audio features, got {feature.modality}")
    if feature.data is None:
        raise ValueError(f"audio item {feature.identifier} has no inputs to encode")
    data = feature.data.get_data()

    def tensor(key: str) -> torch.Tensor:
        value = data[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"the processor's {key} is no tensor")
        return value

    if "input_audio_features" in data:
        features = tensor("input_audio_features")
        if "audio_feature_lengths" in data:
            feat_len = int(tensor("audio_feature_lengths").sum().item())
        else:
            feat_len = int(features.shape[-1])
        frames = features.reshape(features.shape[-2], -1)[:, :feat_len]
        if frames.shape[0] != _MEL_BINS:
            raise ValueError(f"FastAsr expects {_MEL_BINS} mel bins, got {frames.shape[0]}")
        frames = frames.detach().contiguous()
        if frames.dtype == torch.bfloat16:
            return engine.qwen3_asr.PreparedMel.from_bf16_u16_ct(
                frames.view(torch.uint16).numpy(), feat_len
            )
        return engine.qwen3_asr.PreparedMel.from_f32_ct(frames.to(torch.float32).numpy(), feat_len)

    if "input_features_padded" in data and "input_features_mask" in data:
        padded, mask = tensor("input_features_padded"), tensor("input_features_mask")
        feat_len = int(mask.sum().item())
        if not bool(mask[:feat_len].all()):
            raise ValueError("a clip's valid frames precede its padding")
        valid = padded[:feat_len].detach().contiguous()
        return engine.qwen3_asr.PreparedMel.from_u16_array(
            valid.to(torch.bfloat16).view(torch.uint16).numpy(), feat_len
        )

    raise ValueError(f"unsupported audio feature keys: {sorted(data)}")


def step(
    runner: _AsrRunner,
    model: FastAsrModel,
    scheduler_output: SchedulerOutput,
) -> ModelRunnerOutput:
    """Execute one vLLM V1 scheduler step on `FastAsr`."""
    freed_slots: list[int] = []
    deferred_unpins: list[str] = []

    for req_id in scheduler_output.finished_req_ids:
        if (old := model.active.pop(req_id, None)) is not None:
            freed_slots.append(old.slot)
            model.free_slots.add(old.slot)
            deferred_unpins.extend(old.mm_ids)

    new_req_ids = [new.req_id for new in scheduler_output.scheduled_new_reqs]
    new_req_set = set(new_req_ids)
    resumed_cached_ids = [
        req_id
        for req_id in scheduler_output.scheduled_cached_reqs.req_ids
        if req_id in scheduler_output.scheduled_cached_reqs.resumed_req_ids
        and req_id not in new_req_set
    ]
    admit_ids = new_req_ids + resumed_cached_ids

    for req_id in admit_ids:
        if (old := model.active.pop(req_id, None)) is not None:
            freed_slots.append(old.slot)
            model.free_slots.add(old.slot)
            deferred_unpins.extend(old.mm_ids)

    if freed_slots:
        model.engine_asr.free_slots(freed_slots)

    projected_total = len(model.active) + len(admit_ids)
    encode_slots_arg: list[int] = []
    encode_mels_arg: list[engine.qwen3_asr.PreparedMel] = []
    slot_encoded_ids: dict[int, list[str]] = {}
    pending_miss_ids: set[str] = set()
    admitted_audio: list[_AdmittedAudio] = []

    for req_id in admit_ids:
        req_state = runner.requests[req_id]
        if req_state.prompt_token_ids is None:
            raise ValueError(f"FastAsr requires prompt_token_ids for request {req_id}")
        if req_state.num_computed_tokens != 0:
            raise ValueError(
                "FastAsr requires num_computed_tokens=0 on admission, got "
                + f"{req_state.num_computed_tokens} for {req_id}"
            )
        all_tokens = list(req_state.prompt_token_ids)
        if req_state.output_token_ids:
            all_tokens.extend(req_state.output_token_ids)
        prompt_len = len(all_tokens)
        if prompt_len == 0:
            raise ValueError(f"FastAsr requires a non-empty prompt for request {req_id}")
        if prompt_len > SINK_POS:
            raise ValueError(
                f"FastAsr supports prompts up to {SINK_POS} tokens, got {prompt_len} for {req_id}"
            )

        slot = model.alloc_slot(prompt_len, projected_total)
        audio_features = sorted(
            (f for f in req_state.mm_features if f.modality == "audio"),
            key=lambda f: f.mm_position.offset,
        )
        for feature in req_state.mm_features:
            if feature.modality != "audio":
                raise NotImplementedError(
                    f"FastAsr supports only audio modality, got {feature.modality}"
                )

        mm_ids: list[str] = []
        needs_rebind = False
        for feature in audio_features:
            ident = feature.identifier
            mm_ids.append(ident)
            if ident in model.audio_cache:
                model.audio_cache.move_to_end(ident)
                needs_rebind = True
            elif ident in pending_miss_ids:
                needs_rebind = True
            else:
                if feature.data is None:
                    raise ValueError(
                        f"audio item {ident} arrived without inputs after its cached "
                        + "embeddings were freed"
                    )
                mel = _prepare_mel(feature)
                encode_slots_arg.append(slot)
                encode_mels_arg.append(mel)
                slot_encoded_ids.setdefault(slot, []).append(ident)
                pending_miss_ids.add(ident)

        model.active[req_id] = _SlotState(
            slot=slot,
            prompt_len=prompt_len,
            prompt_token_ids=all_tokens,
            device_computed=0,
            vllm_computed=0,
            has_audio=bool(mm_ids),
            mm_ids=mm_ids,
        )
        if mm_ids:
            admitted_audio.append(
                _AdmittedAudio(slot=slot, mm_ids=mm_ids, needs_rebind=needs_rebind)
            )

    if encode_slots_arg:
        _ = model.engine_asr.encode_slots(encode_slots_arg, encode_mels_arg)
        for slot, idents in slot_encoded_ids.items():
            encoded = model.engine_asr.get_slot_audio(slot)
            if len(encoded) != len(idents):
                raise RuntimeError(
                    f"slot {slot} returned {len(encoded)} encoded clips for {len(idents)} misses"
                )
            for ident, audio in zip(idents, encoded, strict=True):
                model.cache_audio(ident, audio)

    for item in admitted_audio:
        for ident in item.mm_ids:
            model.pin_audio(ident)
        if item.needs_rebind:
            _ = model.engine_asr.set_slot_audio(
                item.slot, [model.audio_cache[i] for i in item.mm_ids]
            )

    if deferred_unpins:
        model.unpin_audio(deferred_unpins)

    scheduled = scheduler_output.num_scheduled_tokens
    prefill_chunks: list[tuple[int, int, Sequence[int], bool, bool]] = []
    slot_to_prefill_emit_req: dict[int, str] = {}
    dec_req_ids: list[str] = []
    dec_slots: list[int] = []
    dec_token_ids: list[int] = []
    dec_positions: list[int] = []
    direct_emits: dict[str, int] = {}

    for req_id, n_sched in scheduled.items():
        if n_sched <= 0:
            continue
        state = model.active[req_id]
        if state.vllm_computed < state.prompt_len:
            next_vllm = state.vllm_computed + n_sched
            if next_vllm > state.prompt_len:
                raise ValueError(
                    f"scheduled {n_sched} prefill tokens for {req_id} exceeds prompt_len "
                    + f"{state.prompt_len} from {state.vllm_computed}"
                )
            state.vllm_computed = next_vllm
            if state.vllm_computed == state.prompt_len:
                tokens = state.prompt_token_ids[state.device_computed : state.prompt_len]
                prefill_chunks.append(
                    (state.slot, state.device_computed, tokens, state.has_audio, True)
                )
                slot_to_prefill_emit_req[state.slot] = req_id
                state.device_computed = state.prompt_len
                state.decoding = True
            else:
                aligned_end = (state.vllm_computed // _PREFILL_ALIGN) * _PREFILL_ALIGN
                if aligned_end > state.device_computed:
                    tokens = state.prompt_token_ids[state.device_computed : aligned_end]
                    prefill_chunks.append(
                        (state.slot, state.device_computed, tokens, state.has_audio, False)
                    )
                    state.device_computed = aligned_end
        else:
            if n_sched != 1:
                raise ValueError(
                    f"FastAsr decodes 1 token per step, got {n_sched} for request {req_id}"
                )
            req_state = runner.requests[req_id]
            pos = state.vllm_computed
            if req_state.output_token_ids:
                last_tok = req_state.output_token_ids[-1]
            elif state.last_token_id is not None:
                last_tok = state.last_token_id
            else:
                raise RuntimeError(f"decode request {req_id} has no previous token")
            state.vllm_computed = pos + 1
            if pos >= SINK_POS:
                direct_emits[req_id] = EOS_TOKEN_ID
            else:
                dec_req_ids.append(req_id)
                dec_slots.append(state.slot)
                dec_token_ids.append(int(last_tok))
                dec_positions.append(pos)

    if prefill_chunks or dec_slots:
        dec_next_tokens, prefill_emits = model.engine_asr.vllm_step(
            prefill_chunks, dec_slots, dec_token_ids, dec_positions
        )
    else:
        dec_next_tokens, prefill_emits = [], []

    emitted: dict[str, list[int]] = {}
    for req_id, tok in zip(dec_req_ids, dec_next_tokens, strict=True):
        tok_int = int(tok)
        emitted[req_id] = [tok_int]
        model.active[req_id].last_token_id = tok_int
    for slot, tok in prefill_emits:
        req_id = slot_to_prefill_emit_req[slot]
        tok_int = int(tok)
        emitted[req_id] = [tok_int]
        model.active[req_id].last_token_id = tok_int
    for req_id, tok_int in direct_emits.items():
        emitted[req_id] = [tok_int]
        model.active[req_id].last_token_id = tok_int

    ordered_sampled = {req_id: emitted.get(req_id, []) for req_id in scheduled}
    for req_id, tokens in ordered_sampled.items():
        if (req_state := runner.requests.get(req_id)) is not None:
            runner.extend(req_state, tokens)

    output = ModelRunnerOutput(
        req_ids=list(ordered_sampled),
        req_id_to_index={req_id: index for index, req_id in enumerate(ordered_sampled)},
        sampled_token_ids=list(ordered_sampled.values()),
        logprobs=None,
        prompt_logprobs_dict={},
        prompt_token_id_logprobs_dict={},
        sampling_masks=None,
    )

    if scheduler_output.free_encoder_mm_hashes:
        model.free_mm_hashes(scheduler_output.free_encoder_mm_hashes)

    return output


def _get_rust_mel_extractor(
    mel_filters: npt.NDArray[np.floating],
) -> engine.qwen3_asr.RustMelExtractor:
    key = id(mel_filters)
    cached = _MEL_EXTRACTORS.get(key)
    if cached is not None and cached[0] is mel_filters:
        _MEL_EXTRACTORS.move_to_end(key)
        return cached[1]
    filters_t = np.ascontiguousarray(mel_filters.T, dtype=np.float32)
    extractor = engine.qwen3_asr.RustMelExtractor(filters_t)
    _MEL_EXTRACTORS[key] = (mel_filters, extractor)
    while len(_MEL_EXTRACTORS) > _MEL_CACHE_LIMIT:
        _ = _MEL_EXTRACTORS.popitem(last=False)
    return extractor


def _u16_bf16_to_f32(arr_u16: npt.NDArray[np.uint16]) -> npt.NDArray[np.float32]:
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _try_rust_extract(fe: object, waveform: object, device: str) -> npt.NDArray[np.float32] | None:
    if os.environ.get("FURIOSA_FAST_ASR", "1") == "0":
        return None
    if (
        device != "cpu"
        or getattr(fe, "feature_size", None) != _MEL_BINS
        or getattr(fe, "n_fft", None) != _MEL_N_FFT
        or getattr(fe, "hop_length", None) != _MEL_HOP_LENGTH
        or getattr(fe, "sampling_rate", None) != _MEL_SAMPLE_RATE
        or getattr(fe, "dither", 0.0) != 0.0
    ):
        return None
    mel_filters: object = getattr(fe, "mel_filters", None)
    if not isinstance(mel_filters, np.ndarray) or mel_filters.shape != (
        _MEL_N_FFT // 2 + 1,
        _MEL_BINS,
    ):
        return None
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] < _MEL_HOP_LENGTH:
            return None
        extractor = _get_rust_mel_extractor(mel_filters)
        u16, _ = extractor.extract_f32_ct_u16(np.ascontiguousarray(arr))
        return _u16_bf16_to_f32(u16)
    if arr.ndim == 2:
        rows = int(arr.shape[0])
        cols = int(arr.shape[1])
        if rows == 0 or cols < _MEL_HOP_LENGTH:
            return None
        extractor = _get_rust_mel_extractor(mel_filters)
        batch_u16 = [
            extractor.extract_f32_ct_u16(np.ascontiguousarray(arr[i], dtype=np.float32))[0]
            for i in range(rows)
        ]
        return _u16_bf16_to_f32(np.stack(batch_u16, axis=0))
    return None


def install_rust_mel_hook() -> None:
    """Idempotently hook HuggingFace `WhisperFeatureExtractor` so 128-mel 16 kHz CPU feature
    extraction runs in zero-GIL pure Rust (`RustMelExtractor`)."""
    global _rust_mel_hooked
    if _rust_mel_hooked:
        return
    from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor

    orig_torch = WhisperFeatureExtractor._torch_extract_fbank_features  # pyright: ignore[reportPrivateUsage]
    orig_np = WhisperFeatureExtractor._np_extract_fbank_features  # pyright: ignore[reportPrivateUsage]

    @wraps(orig_torch)
    def torch_hook(
        self: WhisperFeatureExtractor,
        waveform: npt.NDArray[np.floating],
        device: str = "cpu",
    ) -> npt.NDArray[np.floating]:
        result = _try_rust_extract(self, waveform, device)
        if result is not None:
            return result
        return orig_torch(self, waveform, device)

    @wraps(orig_np)
    def np_hook(
        self: WhisperFeatureExtractor,
        waveform_batch: npt.NDArray[np.floating],
        device: str,
    ) -> npt.NDArray[np.floating]:
        result = _try_rust_extract(self, waveform_batch, device)
        if result is not None:
            return result
        return orig_np(self, waveform_batch, device)

    WhisperFeatureExtractor._torch_extract_fbank_features = torch_hook  # pyright: ignore[reportPrivateUsage]
    WhisperFeatureExtractor._np_extract_fbank_features = np_hook  # pyright: ignore[reportPrivateUsage]
    _rust_mel_hooked = True
