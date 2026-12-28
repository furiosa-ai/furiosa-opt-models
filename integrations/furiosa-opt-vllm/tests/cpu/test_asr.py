from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple, cast, final

import numpy as np
import numpy.typing as npt
import pytest
import torch
import yaml
from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor
from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.sample.sampler import Sampler
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.worker.gpu_input_batch import InputBatch

import furiosa_opt_engine as engine
from furiosa_opt_vllm import fast_asr, paging, request
from furiosa_opt_vllm.fast_asr import (
    ASR_ARCHITECTURE,
    EOS_TOKEN_ID,
    FAST_ASR_MAX_BATCH,
    FAST_ASR_MAX_MODEL_LEN,
    FAST_ASR_NUM_LAYERS,
    SINK_POS,
    FastAsrModel,
)
from furiosa_opt_vllm.omni.asr_router import AsrRouterApp
from furiosa_opt_vllm.runner import Runner
from furiosa_opt_vllm.selection import Sampling

_DEPLOY_DIR = Path(__file__).resolve().parents[2] / "furiosa_opt_vllm" / "omni" / "deploy"


def _make_config(
    *,
    architectures: Sequence[str] = (ASR_ARCHITECTURE,),
    max_model_len: int = 1024,
    original_max_model_len: int | None = 1024,
    tensor_parallel_size: int = 1,
    is_mm_encoder_only: bool = False,
    lora_config: object = None,
    speculative_config: object = None,
    kv_transfer_config: object = None,
    cache_dtype: str = "auto",
    enable_sleep_mode: bool = False,
    runner_type: str = "generate",
    quantization: str | None = None,
    max_num_seqs: int = 128,
    max_num_batched_tokens: int = 704,
    block_size: int = 16,
    async_scheduling: bool = True,
    enable_prefix_caching: bool = True,
) -> VllmConfig:
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=list(architectures),
            max_model_len=max_model_len,
            original_max_model_len=original_max_model_len,
            enable_sleep_mode=enable_sleep_mode,
            runner_type=runner_type,
            is_pooling_model=(runner_type == "pooling"),
            quantization=quantization,
            logits_processors=None,
            get_vocab_size=lambda: 151936,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tensor_parallel_size),
        is_mm_encoder_only=is_mm_encoder_only,
        lora_config=lora_config,
        speculative_config=speculative_config,
        kv_transfer_config=kv_transfer_config,
        cache_config=SimpleNamespace(
            cache_dtype=cache_dtype,
            block_size=block_size,
            enable_prefix_caching=enable_prefix_caching,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=async_scheduling,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        reasoning_config=None,
        num_speculative_tokens=0,
        additional_config={},
    )
    return cast(VllmConfig, cast(object, cfg))


@dataclass(frozen=True, slots=True)
class _FakeEncodedAudio:
    num_rows: int
    nbytes: int
    tag: str


class _PrefillChunk(NamedTuple):
    slot: int
    start_pos: int
    token_ids: tuple[int, ...]
    has_audio: bool
    emit_token: bool


@final
class _FakeFastAsrEngine:
    def __init__(self, max_batch: int = FAST_ASR_MAX_BATCH, audio_nbytes: int = 64 * 1024) -> None:
        self.max_batch = max_batch
        self.audio_nbytes = audio_nbytes
        self.slot_audio: dict[int, list[_FakeEncodedAudio]] = {}
        self.encode_calls: list[tuple[list[int], list[int]]] = []
        self.set_audio_calls: list[tuple[int, list[str]]] = []
        self.free_calls: list[list[int]] = []
        self.step_calls: list[
            tuple[
                list[_PrefillChunk],
                list[int],
                list[int],
                list[int],
            ]
        ] = []
        self._clip_seq = 0
        self._next_tok = 500

    def encode_slots(
        self, slots: Sequence[int], mels: Sequence[engine.qwen3_asr.PreparedMel]
    ) -> list[int]:
        assert len(slots) == len(mels)
        self.encode_calls.append((list(slots), [m.feat_len for m in mels]))
        for slot in slots:
            self.slot_audio[slot] = []
        rows: list[int] = []
        for slot, mel in zip(slots, mels, strict=True):
            self._clip_seq += 1
            num_rows = max(1, (mel.feat_len + 7) // 8)
            self.slot_audio[slot].append(
                _FakeEncodedAudio(
                    num_rows=num_rows,
                    nbytes=self.audio_nbytes,
                    tag=f"clip-{self._clip_seq}",
                )
            )
            rows.append(num_rows)
        return rows

    def get_slot_audio(self, slot: int) -> list[_FakeEncodedAudio]:
        return list(self.slot_audio.get(slot, ()))

    def set_slot_audio(self, slot: int, audios: Sequence[_FakeEncodedAudio]) -> int:
        self.slot_audio[slot] = list(audios)
        self.set_audio_calls.append((slot, [a.tag for a in audios]))
        return sum(a.num_rows for a in audios)

    def free_slots(self, slots: Sequence[int]) -> None:
        self.free_calls.append(list(slots))
        for slot in slots:
            _ = self.slot_audio.pop(slot, None)

    def vllm_step(
        self,
        prefill_chunks: Sequence[tuple[int, int, Sequence[int], bool, bool]],
        dec_slots: Sequence[int],
        dec_token_ids: Sequence[int],
        dec_positions: Sequence[int],
    ) -> tuple[list[int], list[tuple[int, int]]]:
        materialized = [
            _PrefillChunk(slot, start_pos, tuple(toks), has_audio, emit)
            for slot, start_pos, toks, has_audio, emit in prefill_chunks
        ]
        for chunk in materialized:
            assert 0 <= chunk.slot < self.max_batch
            assert chunk.start_pos % 64 == 0, f"non-64-aligned start_pos={chunk.start_pos}"
            assert chunk.start_pos + len(chunk.token_ids) <= SINK_POS
            if chunk.emit_token:
                assert len(chunk.token_ids) > 0
            if chunk.has_audio:
                assert self.slot_audio.get(chunk.slot), f"slot {chunk.slot} missing bound audio"
        for slot, pos in zip(dec_slots, dec_positions, strict=True):
            assert 0 <= slot < self.max_batch
            assert pos < SINK_POS, f"decode pos {pos} >= SINK_POS ({SINK_POS})"

        self.step_calls.append(
            (materialized, list(dec_slots), list(dec_token_ids), list(dec_positions))
        )
        dec_out: list[int] = []
        for _ in dec_slots:
            self._next_tok += 1
            dec_out.append(self._next_tok)
        pf_emits: list[tuple[int, int]] = []
        for chunk in materialized:
            if chunk.emit_token:
                self._next_tok += 1
                pf_emits.append((chunk.slot, self._next_tok))
        return dec_out, pf_emits


def _make_audio_feature(
    identifier: str,
    feat_len: int = 100,
    *,
    dtype: torch.dtype = torch.bfloat16,
    has_data: bool = True,
    offset: int = 4,
    num_embeds: int = 13,
) -> MultiModalFeatureSpec:
    item: MultiModalKwargsItem | None
    if has_data:
        mel = torch.linspace(-1.0, 1.0, 128 * feat_len, dtype=torch.float32).reshape(128, feat_len)
        mel = mel.to(dtype)
        fc = MultiModalFieldConfig.flat_from_sizes("audio", torch.tensor([feat_len]), dim=1)
        elems = fc.build_elems("input_audio_features", mel)
        len_fc = MultiModalFieldConfig.batched("audio", keep_on_cpu=True)
        len_elems = len_fc.build_elems("audio_feature_lengths", torch.tensor([feat_len]))
        item = MultiModalKwargsItem(
            {"input_audio_features": elems[0], "audio_feature_lengths": len_elems[0]}
        )
    else:
        item = None
    return MultiModalFeatureSpec(
        data=item,
        modality="audio",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=num_embeds),
    )


def _make_runner(
    fake_engine: _FakeFastAsrEngine,
    *,
    max_num_seqs: int = 16,
    max_model_len: int = 1024,
) -> tuple[Runner, FastAsrModel]:
    cfg = _make_config(max_num_seqs=max_num_seqs, max_model_len=max_model_len)
    runner = Runner(cfg)
    model = FastAsrModel(
        engine_asr=cast(engine.qwen3_asr.FastAsr, cast(object, fake_engine)),
        device=cast(engine.Device, object()),
        max_batch=fake_engine.max_batch,
    )
    runner.model = model
    runner.selection = Sampling(Sampler())
    runner.input_batch = InputBatch(
        max_num_reqs=max_num_seqs,
        max_model_len=max_model_len,
        max_num_batched_tokens=704,
        device=torch.device("cpu"),
        vocab_size=151936,
        block_sizes=[16],
        kernel_block_sizes=[16],
        max_num_blocks_per_req=[(max_model_len + 15) // 16],
    )
    return runner, model


def _schedule(
    *,
    new: Mapping[str, tuple[list[int], list[MultiModalFeatureSpec]]] | None = None,
    cached: Mapping[str, tuple[int, int]] | None = None,
    resumed: Sequence[str] = (),
    num_scheduled: Mapping[str, int] | None = None,
    finished: Sequence[str] = (),
    free_mm_hashes: Sequence[str] = (),
) -> SchedulerOutput:
    new = new or {}
    cached = cached or {}
    num_scheduled = num_scheduled or {}
    return SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt,
                mm_features=features,
                sampling_params=SamplingParams(temperature=0),
                pooling_params=None,
                block_ids=([0],),
                num_computed_tokens=0,
                lora_request=None,
            )
            for req_id, (prompt, features) in new.items()
        ],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=list(cached),
            resumed_req_ids=set(resumed),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[([0],) if rid in resumed else None for rid in cached],
            num_computed_tokens=[comp for comp, _out in cached.values()],
            num_output_tokens=[out for _comp, out in cached.values()],
        ),
        num_scheduled_tokens=dict(num_scheduled),
        total_num_scheduled_tokens=sum(num_scheduled.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0],
        finished_req_ids=set(finished),
        free_encoder_mm_hashes=list(free_mm_hashes),
    )


def _run_step(runner: Runner, model: FastAsrModel, sched: SchedulerOutput):
    request.update(runner, sched)
    return fast_asr.step(runner, model, sched)


def test_eligible_default_and_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FURIOSA_FAST_ASR", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)

    assert fast_asr.eligible(_make_config(max_model_len=1024, cache_dtype="auto"))
    assert fast_asr.eligible(_make_config(max_model_len=512, cache_dtype="bfloat16"))

    monkeypatch.setenv("FURIOSA_FAST_ASR", "0")
    assert not fast_asr.eligible(_make_config())
    monkeypatch.setenv("FURIOSA_FAST_ASR", "1")

    assert not fast_asr.eligible(_make_config(architectures=("Qwen3ForCausalLM",)))
    assert not fast_asr.eligible(_make_config(max_model_len=2048))
    assert not fast_asr.eligible(_make_config(tensor_parallel_size=2))
    assert not fast_asr.eligible(_make_config(is_mm_encoder_only=True))
    assert not fast_asr.eligible(_make_config(lora_config=object()))
    assert not fast_asr.eligible(_make_config(speculative_config=object()))
    assert not fast_asr.eligible(_make_config(kv_transfer_config=object()))
    assert not fast_asr.eligible(_make_config(cache_dtype="fp8"))
    assert not fast_asr.eligible(_make_config(enable_sleep_mode=True))
    assert not fast_asr.eligible(_make_config(runner_type="pooling"))
    assert not fast_asr.eligible(_make_config(quantization="fp8"))

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert not fast_asr.eligible(_make_config())


def test_configure_clamps_default_max_model_len_and_respects_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FURIOSA_FAST_ASR", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)

    default_cfg = _make_config(
        max_model_len=65536,
        original_max_model_len=None,
        max_num_seqs=128,
        async_scheduling=True,
        enable_prefix_caching=True,
    )
    assert fast_asr.configure(default_cfg) is True
    assert default_cfg.model_config.max_model_len == FAST_ASR_MAX_MODEL_LEN
    assert default_cfg.scheduler_config.async_scheduling is False
    assert default_cfg.cache_config.enable_prefix_caching is False
    assert default_cfg.scheduler_config.max_num_seqs == FAST_ASR_MAX_BATCH

    explicit_long = _make_config(
        max_model_len=2048,
        original_max_model_len=2048,
        max_num_seqs=128,
        async_scheduling=True,
        enable_prefix_caching=True,
    )
    assert fast_asr.configure(explicit_long) is False
    assert explicit_long.model_config.max_model_len == 2048
    assert explicit_long.scheduler_config.async_scheduling is True
    assert explicit_long.cache_config.enable_prefix_caching is True


def test_paging_describe_available_initialize() -> None:
    fake = _FakeFastAsrEngine()
    runner, _model = _make_runner(fake, max_num_seqs=16, max_model_len=1024)

    spec = paging.describe(runner)
    assert len(spec) == FAST_ASR_NUM_LAYERS
    layer0 = spec["layers.0"]
    assert isinstance(layer0, FullAttentionSpec)
    assert (layer0.block_size, layer0.num_kv_heads, layer0.head_size, layer0.dtype) == (
        16,
        8,
        128,
        torch.bfloat16,
    )

    block_bytes = sum(layer.page_size_bytes for layer in spec.values())
    expected_blocks = 16 * (1024 // 16) + 1
    assert paging.available(runner) == expected_blocks * block_bytes

    kv_cfg = KVCacheConfig(
        num_blocks=expected_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(list(spec), layer0)],
    )
    paging.initialize(runner, kv_cfg)
    assert runner.cache is None
    assert runner.input_batch.max_num_reqs == 16


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_single_step_audio_prefill_decode_retire_and_slot_reuse(dtype: torch.dtype) -> None:
    fake = _FakeFastAsrEngine()
    runner, model = _make_runner(fake)

    prompt = [1, 2, 3] + [151676] * 13 + [4, 5]
    feat = _make_audio_feature("clip-a", feat_len=100, dtype=dtype)

    out1 = _run_step(
        runner,
        model,
        _schedule(new={"r1": (prompt, [feat])}, num_scheduled={"r1": len(prompt)}),
    )
    assert out1.req_ids == ["r1"]
    assert len(out1.sampled_token_ids) == 1 and len(out1.sampled_token_ids[0]) == 1
    tok0 = out1.sampled_token_ids[0][0]
    slot1 = model.active["r1"].slot
    assert len(fake.encode_calls) == 1
    assert fake.encode_calls[0] == ([slot1], [100])
    assert runner.requests["r1"].output_token_ids == [tok0]

    out2 = _run_step(
        runner,
        model,
        _schedule(cached={"r1": (len(prompt), 1)}, num_scheduled={"r1": 1}),
    )
    tok1 = out2.sampled_token_ids[0][0]
    _, dec_slots, dec_toks, dec_pos = fake.step_calls[-1]
    assert (dec_slots, dec_toks, dec_pos) == ([slot1], [tok0], [len(prompt)])
    assert runner.requests["r1"].output_token_ids == [tok0, tok1]

    out3 = _run_step(
        runner,
        model,
        _schedule(
            new={"r2": (prompt, [_make_audio_feature("clip-b", feat_len=80, dtype=dtype)])},
            num_scheduled={"r2": len(prompt)},
            finished=("r1",),
        ),
    )
    assert fake.free_calls == [[slot1]]
    assert "r1" not in model.active
    assert model.active["r2"].slot == slot1
    assert len(out3.sampled_token_ids[0]) == 1


def test_chunked_prefill_enforces_64_token_alignment() -> None:
    fake = _FakeFastAsrEngine()
    runner, model = _make_runner(fake)

    prompt = [10 + i for i in range(230)]
    feat = _make_audio_feature("clip-chunked", feat_len=200)

    out1 = _run_step(
        runner,
        model,
        _schedule(new={"r1": (prompt, [feat])}, num_scheduled={"r1": 100}),
    )
    assert out1.sampled_token_ids == [[]]
    pf1, dec1, _, _ = fake.step_calls[-1]
    assert dec1 == []
    assert len(pf1) == 1
    assert pf1[0].start_pos == 0 and len(pf1[0].token_ids) == 64 and pf1[0].emit_token is False

    steps_before = len(fake.step_calls)
    out2 = _run_step(
        runner,
        model,
        _schedule(cached={"r1": (100, 0)}, num_scheduled={"r1": 20}),
    )
    assert out2.sampled_token_ids == [[]]
    assert len(fake.step_calls) == steps_before

    out3 = _run_step(
        runner,
        model,
        _schedule(cached={"r1": (120, 0)}, num_scheduled={"r1": 60}),
    )
    assert out3.sampled_token_ids == [[]]
    pf3, _, _, _ = fake.step_calls[-1]
    assert len(pf3) == 1
    assert pf3[0].start_pos == 64 and len(pf3[0].token_ids) == 64 and pf3[0].emit_token is False

    out4 = _run_step(
        runner,
        model,
        _schedule(cached={"r1": (180, 0)}, num_scheduled={"r1": 50}),
    )
    assert len(out4.sampled_token_ids) == 1 and len(out4.sampled_token_ids[0]) == 1
    pf4, _, _, _ = fake.step_calls[-1]
    assert len(pf4) == 1
    assert (
        pf4[0].start_pos == 128
        and pf4[0].token_ids == tuple(prompt[128:230])
        and pf4[0].emit_token is True
    )


def test_cached_mm_feature_reuse_pinning_and_free_hash_eviction() -> None:
    fake = _FakeFastAsrEngine()
    runner, model = _make_runner(fake)

    prompt = [1, 2, 151676, 151676, 3]
    _ = _run_step(
        runner,
        model,
        _schedule(
            new={"r1": (prompt, [_make_audio_feature("shared-hash", feat_len=64)])},
            num_scheduled={"r1": len(prompt)},
        ),
    )
    assert len(fake.encode_calls) == 1
    assert "shared-hash" in model.audio_cache
    assert model.audio_refs["shared-hash"] == 1

    _ = _run_step(
        runner,
        model,
        _schedule(
            new={"r2": (prompt, [_make_audio_feature("shared-hash", has_data=False)])},
            cached={"r1": (len(prompt), 1)},
            num_scheduled={"r1": 1, "r2": len(prompt)},
        ),
    )
    assert len(fake.encode_calls) == 1
    assert len(fake.set_audio_calls) == 1
    assert model.audio_refs["shared-hash"] == 2

    _ = _run_step(
        runner,
        model,
        _schedule(
            cached={"r1": (len(prompt) + 1, 2), "r2": (len(prompt), 1)},
            num_scheduled={"r1": 1, "r2": 1},
            free_mm_hashes=["shared-hash"],
        ),
    )
    assert "shared-hash" in model.audio_cache
    assert "shared-hash" in model.audio_pending_free

    _ = _run_step(
        runner,
        model,
        _schedule(
            cached={"r2": (len(prompt) + 1, 2)},
            num_scheduled={"r2": 1},
            finished=("r1",),
        ),
    )
    assert "shared-hash" in model.audio_cache

    _ = _run_step(runner, model, _schedule(finished=("r2",)))
    assert "shared-hash" not in model.audio_cache
    assert model.audio_cache_bytes == 0


def test_text_only_prompt_has_audio_false() -> None:
    fake = _FakeFastAsrEngine()
    runner, model = _make_runner(fake)

    prompt = [10, 20, 30, 40]
    out = _run_step(
        runner,
        model,
        _schedule(new={"txt": (prompt, [])}, num_scheduled={"txt": len(prompt)}),
    )
    assert len(out.sampled_token_ids[0]) == 1
    assert fake.encode_calls == []
    pf, _, _, _ = fake.step_calls[-1]
    assert pf[0].has_audio is False


def test_mixed_hit_and_miss_multi_audio_preserves_order() -> None:
    fake = _FakeFastAsrEngine()
    runner, model = _make_runner(fake)

    p1 = [1, 151676, 2]
    _ = _run_step(
        runner,
        model,
        _schedule(
            new={"r1": (p1, [_make_audio_feature("h1", feat_len=40, offset=1, num_embeds=1)])},
            num_scheduled={"r1": len(p1)},
        ),
    )
    p2 = [1, 151676, 2, 151676, 3]
    _ = _run_step(
        runner,
        model,
        _schedule(
            new={
                "r2": (
                    p2,
                    [
                        _make_audio_feature("h1", has_data=False, offset=1, num_embeds=1),
                        _make_audio_feature("h2", feat_len=80, offset=3, num_embeds=1),
                    ],
                )
            },
            num_scheduled={"r2": len(p2)},
            finished=("r1",),
        ),
    )
    r2_slot = model.active["r2"].slot
    assert [a.tag for a in fake.slot_audio[r2_slot]] == ["clip-1", "clip-2"]


def test_decode_sink_pos_guard_emits_eos_without_device_call() -> None:
    fake = _FakeFastAsrEngine()
    runner, model = _make_runner(fake)

    prompt = [7] * 1022
    out1 = _run_step(
        runner,
        model,
        _schedule(new={"long": (prompt, [])}, num_scheduled={"long": len(prompt)}),
    )
    assert len(out1.sampled_token_ids[0]) == 1

    out2 = _run_step(
        runner,
        model,
        _schedule(cached={"long": (1022, 1)}, num_scheduled={"long": 1}),
    )
    assert len(out2.sampled_token_ids[0]) == 1
    assert fake.step_calls[-1][3] == [1022]

    calls_before = len(fake.step_calls)
    out3 = _run_step(
        runner,
        model,
        _schedule(cached={"long": (1023, 2)}, num_scheduled={"long": 1}),
    )
    assert len(fake.step_calls) == calls_before
    assert out3.sampled_token_ids == [[EOS_TOKEN_ID]]


def test_preemption_resume_reuses_cached_audio_and_recomputes_from_zero() -> None:
    fake = _FakeFastAsrEngine()
    runner, model = _make_runner(fake)

    prompt = [1, 151676, 2, 3]
    out1 = _run_step(
        runner,
        model,
        _schedule(
            new={"r1": (prompt, [_make_audio_feature("h-preempt", feat_len=48, offset=1)])},
            num_scheduled={"r1": len(prompt)},
        ),
    )
    tok0 = out1.sampled_token_ids[0][0]
    old_slot = model.active["r1"].slot

    out2 = _run_step(
        runner,
        model,
        _schedule(
            cached={"r1": (0, 1)},
            resumed=("r1",),
            num_scheduled={"r1": len(prompt) + 1},
        ),
    )
    assert fake.free_calls == [[old_slot]]
    assert len(fake.encode_calls) == 1
    pf, _, _, _ = fake.step_calls[-1]
    assert pf[0].start_pos == 0 and pf[0].token_ids == (*prompt, tok0) and pf[0].emit_token is True
    assert len(out2.sampled_token_ids[0]) == 1


def test_rust_mel_hook_matches_hf_bit_exact_bf16_and_roundtrips_vllm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FURIOSA_FAST_ASR", raising=False)
    fe_128 = WhisperFeatureExtractor(
        feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400, chunk_length=30
    )
    rng = np.random.default_rng(1234)
    wav1 = (rng.standard_normal(16000 * 2) * 0.25).astype(np.float32)
    wav2 = (rng.standard_normal(16000 * 2) * 0.15).astype(np.float32)

    monkeypatch.setenv("FURIOSA_FAST_ASR", "0")
    hf_1d = cast(
        npt.NDArray[np.float32],
        fe_128(
            wav1,
            sampling_rate=16000,
            padding="longest",
            truncation=False,
            return_tensors="np",
        )["input_features"],
    )[0]
    hf_2d = cast(
        npt.NDArray[np.float32],
        fe_128(
            [wav1, wav2],
            sampling_rate=16000,
            padding="longest",
            truncation=False,
            return_tensors="np",
        )["input_features"],
    )

    fast_asr.install_rust_mel_hook()
    fast_asr.install_rust_mel_hook()
    monkeypatch.setenv("FURIOSA_FAST_ASR", "1")

    rust_1d = cast(
        npt.NDArray[np.float32],
        fe_128(
            wav1,
            sampling_rate=16000,
            padding="longest",
            truncation=False,
            return_tensors="np",
        )["input_features"],
    )[0]
    rust_2d = cast(
        npt.NDArray[np.float32],
        fe_128(
            [wav1, wav2],
            sampling_rate=16000,
            padding="longest",
            truncation=False,
            return_tensors="np",
        )["input_features"],
    )

    assert isinstance(rust_1d, np.ndarray) and rust_1d.dtype == np.float32
    assert rust_1d.shape == hf_1d.shape == (128, 200)
    assert rust_2d.shape == hf_2d.shape == (2, 128, 200)

    for rust_arr, hf_arr in ((rust_1d, hf_1d), (rust_2d, hf_2d)):
        rust_bf16 = torch.from_numpy(rust_arr).to(torch.bfloat16)
        hf_bf16 = torch.from_numpy(hf_arr).to(torch.bfloat16)
        bf16_diff = (rust_bf16.float() - hf_bf16.float()).abs()
        assert float(bf16_diff.max().item()) < 1e-4
        assert int((rust_bf16 != hf_bf16).sum().item()) / rust_bf16.numel() < 1e-3
        assert float(np.abs(rust_arr - hf_arr).max()) < 5e-3

    direct = engine.qwen3_asr.RustMelExtractor(
        np.ascontiguousarray(fe_128.mel_filters.T, dtype=np.float32)
    )
    direct_u16, _ = direct.extract_f32_ct_u16(wav1)
    assert torch.equal(
        torch.from_numpy(rust_1d).to(torch.bfloat16).view(torch.uint16),
        torch.from_numpy(direct_u16),
    )

    out_pt = fe_128(
        [wav1],
        sampling_rate=16000,
        padding="longest",
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    bf16_ct = out_pt["input_features"][0].to(torch.bfloat16)
    mm_hash = MultiModalHasher.hash_kwargs("blake3", input_audio_features=bf16_ct)
    fc = MultiModalFieldConfig.flat_from_sizes("audio", torch.tensor([bf16_ct.shape[1]]), dim=1)
    spec = MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {"input_audio_features": fc.build_elems("input_audio_features", bf16_ct)[0]}
        ),
        modality="audio",
        identifier=mm_hash,
        mm_position=PlaceholderRange(offset=4, length=26),
    )
    raw = MsgpackEncoder().encode(spec)
    decoded = MsgpackDecoder(MultiModalFeatureSpec).decode(raw)
    assert decoded.data is not None
    roundtripped = decoded.data.get_data()["input_audio_features"]
    assert roundtripped.dtype == torch.bfloat16
    assert torch.equal(roundtripped, bf16_ct)

    fe_80 = WhisperFeatureExtractor(
        feature_size=80, sampling_rate=16000, hop_length=160, n_fft=400, chunk_length=30
    )
    out_80 = cast(
        npt.NDArray[np.float32],
        fe_80(
            wav1,
            sampling_rate=16000,
            padding="longest",
            truncation=False,
            return_tensors="np",
        )["input_features"],
    )[0]
    assert out_80.shape == (80, 200)


def test_deploy_profiles_match_vllm_serve_contract() -> None:
    streaming = yaml.safe_load((_DEPLOY_DIR / "qwen3_asr_streaming.yaml").read_text())
    throughput = yaml.safe_load((_DEPLOY_DIR / "qwen3_asr_throughput.yaml").read_text())

    assert streaming["mode"] == "streaming"
    assert streaming["max_model_len"] == 1024
    assert streaming["max_num_seqs"] == 16
    assert streaming["max_num_batched_tokens"] == 384
    assert streaming["enable_prefix_caching"] is False

    assert throughput["mode"] == "max_throughput"
    assert throughput["max_model_len"] == 1024
    assert throughput["max_num_seqs"] == 64
    assert throughput["max_num_batched_tokens"] == 704
    assert throughput["enable_prefix_caching"] is False


def test_router_least_in_flight_and_metrics() -> None:
    router = AsrRouterApp(["http://127.0.0.1:8201", "http://127.0.0.1:8202"])
    w1 = router.pick_worker()
    w2 = router.pick_worker()
    assert w1.url != w2.url
    assert w1.in_flight == 1 and w2.in_flight == 1
    w1.in_flight -= 1
    w3 = router.pick_worker()
    assert w3.url == w1.url
    assert w1.total_routed == 2 and w2.total_routed == 1

    sent: list[Mapping[str, object]] = []

    async def receive() -> Mapping[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg: Mapping[str, object]) -> None:
        sent.append(msg)

    asyncio.run(router({"type": "http", "method": "GET", "path": "/metrics"}, receive, send))
    assert sent[0]["status"] == 200
    payload = json.loads(cast(bytes, sent[1]["body"]).decode("utf-8"))
    assert len(payload["workers"]) == 2
    assert payload["workers"][0]["total_routed"] == 2
