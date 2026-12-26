"""Lean raw-ASGI dual-mode event-driven Qwen3-ASR serving worker for 8-PE RNGD FastAsr.

Supports two zero-cache BF16 production deployment profiles matching vLLM-Omni GPU YAMLs:
  - `--mode streaming`      (max_batch=16/chip = 32 across 2x RNGD, prefill_row_budget=192,
                             bounded chunked prefill fused with active decode for ultra-low ITL p99)
  - `--mode max_throughput` (max_batch=64/chip = 128 across 2x RNGD, prefill_row_budget=704,
                             fused mixed prefill+decode with adaptive low-load ITL protection)

Serves OpenAI-compatible:
  - GET  /health
  - GET  /v1/models
  - POST /v1/audio/transcriptions  (stream=true SSE and stream=false JSON)
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures
import hashlib
import json
import os
import queue
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
import uvicorn

from .asr_mel import (
    ASR_TEXT_TAG,
    EOS_TOKEN_IDS,
    WhisperMelExtractor,
    audio_rows_for_frames,
    decode_audio_16k,
)

_DEFAULT_SNAPSHOT = (
    "/root/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B-hf/"
    "snapshots/bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
)


@dataclass(frozen=True)
class AsrDeployProfile:
    """Dual-mode deployment profile mirroring vLLM-Omni GPU streaming / max_throughput YAMLs."""

    name: str
    max_batch_per_chip: int
    prefill_row_budget: int
    low_load_prefill_row_budget: int
    max_admit_windows: int
    low_load_admit_windows: int
    max_admit_reqs: int
    coalesce_defer_steps: int


DEPLOY_PROFILES: dict[str, AsrDeployProfile] = {
    "streaming": AsrDeployProfile(
        name="streaming",
        max_batch_per_chip=16,  # 32 total across 2x RNGD (matches max_num_seqs=32)
        prefill_row_budget=320,  # R<=384 mixed (11.3 ms) -> ITL p99 ~16-18 ms
        low_load_prefill_row_budget=192,  # R<=256 mixed at low load (<=8 active)
        max_admit_windows=3,  # W<=3 encoder (<=4.5 ms); longer clips chunk cleanly
        low_load_admit_windows=2,
        max_admit_reqs=4,
        coalesce_defer_steps=1,  # 1-step trickle coalescing at full streaming load
    ),
    "max_throughput": AsrDeployProfile(
        name="max_throughput",
        max_batch_per_chip=64,  # 128 total across 2x RNGD (matches max_num_seqs=128)
        prefill_row_budget=704,  # R<=768 mixed launch (11 pf blocks + 64 decode)
        low_load_prefill_row_budget=448,  # R<=512 mixed at c=8..32 -> >1040 RTFx & ITL p99 <= 20 ms
        max_admit_windows=8,  # full W=8 encoder saturation (0.93 ms/win)
        low_load_admit_windows=4,  # W<=4 encoder at c=8..32 (<=4.56 ms)
        max_admit_reqs=16,
        coalesce_defer_steps=4,
    ),
}


class AsrEngineProtocol(Protocol):
    """Minimal Rust/mock FastAsr engine interface for one 8-PE RNGD chip."""

    max_batch: int

    def encode_and_prefill(
        self,
        slots: list[int],
        mels_u16: list[np.ndarray],
        feat_lens: list[int],
        prefix_ids: list[list[int]],
        suffix_ids: list[list[int]],
    ) -> list[int]: ...

    def decode_step(
        self,
        slots: list[int],
        token_ids: list[int],
        positions: list[int],
    ) -> list[int]: ...


def parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], bytes]:
    """Fast zero-temp-file multipart/form-data parser extracting form fields and `file` bytes."""
    boundary: bytes | None = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            bval = part[9:].strip().strip('"')
            boundary = b"--" + bval.encode("latin-1")
            break
    if boundary is None:
        raise ValueError(f"missing multipart boundary in {content_type!r}")

    fields: dict[str, str] = {}
    file_bytes = b""
    sections = body.split(boundary)
    for sec in sections[1:]:
        if sec.startswith(b"--"):
            break
        if sec.startswith(b"\r\n"):
            sec = sec[2:]
        if sec.endswith(b"\r\n"):
            sec = sec[:-2]
        sep = sec.find(b"\r\n\r\n")
        if sep < 0:
            continue
        hdr_bytes = sec[:sep]
        val_bytes = sec[sep + 4 :]
        name: str | None = None
        is_file = False
        for line in hdr_bytes.split(b"\r\n"):
            if line.lower().startswith(b"content-disposition:"):
                disp = line.decode("latin-1")
                for seg in disp.split(";"):
                    seg = seg.strip()
                    if seg.startswith("name="):
                        name = seg[5:].strip('"')
                    elif seg.startswith("filename="):
                        is_file = True
        if name is None:
            continue
        if is_file or name == "file":
            file_bytes = val_bytes
        else:
            fields[name] = val_bytes.decode("utf-8", errors="replace")
    return fields, file_bytes


@dataclass
class _PreparedReq:
    req_id: str
    model: str
    mel_obj: Any
    feat_len: int
    audio_rows: int
    windows: int
    prefix_ids: list[int]
    suffix_ids: list[int]
    prompt_len: int
    aligned_rows: int
    max_tokens: int
    language_forced: bool
    audio_duration_s: float
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue[tuple[int, bool, int, int] | None]
    cache_key: str | None = None
    enqueued_t: float = field(default_factory=time.perf_counter)


@dataclass
class _ActiveStream:
    req: _PreparedReq
    slot: int
    pos: int
    last_token: int
    token_ids: list[int] = field(default_factory=list)


class ContinuousAsrScheduler:
    """Single-NPU continuous-batching scheduler with fused mixed prefill+decode."""

    def __init__(
        self,
        engine: Any,
        mel_extractor: WhisperMelExtractor,
        *,
        chip_label: str = "0",
        profile_cfg: AsrDeployProfile = DEPLOY_PROFILES["max_throughput"],
        max_batch: int | None = None,
        max_admit_windows: int | None = None,
        max_admit_reqs: int | None = None,
        prefill_row_budget: int | None = None,
        use_mixed: bool = True,
        enable_cache: bool = False,
        profile: bool = False,
    ) -> None:
        self.engine = engine
        self.mel = mel_extractor
        self.tokenizer = mel_extractor.tokenizer
        self.chip_label = chip_label
        self.profile_cfg = profile_cfg
        self.in_flight = 0
        eff_batch = max_batch if max_batch is not None else profile_cfg.max_batch_per_chip
        self.max_batch = min(eff_batch, getattr(engine, "max_batch", eff_batch))
        self.max_admit_windows = (
            max_admit_windows if max_admit_windows is not None else profile_cfg.max_admit_windows
        )
        self.max_admit_reqs = (
            max_admit_reqs if max_admit_reqs is not None else profile_cfg.max_admit_reqs
        )
        self.prefill_row_budget = (
            prefill_row_budget if prefill_row_budget is not None else profile_cfg.prefill_row_budget
        )
        self.use_mixed = use_mixed and hasattr(engine, "mixed_step")
        self.enable_cache = enable_cache
        self.profile = profile
        self._cache: dict[str, tuple[list[int], int]] = {}
        self._cache_lock = threading.Lock()

        self._ready: queue.SimpleQueue[_PreparedReq | None] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"asr-npu-{chip_label}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._ready.put(None)
        self._thread.join(timeout=5.0)

    def submit(self, req: _PreparedReq) -> None:
        if self.enable_cache and req.cache_key is not None:
            with self._cache_lock:
                hit = self._cache.get(req.cache_key)
            if hit is not None:
                cached_ids, prompt_len = hit
                n = len(cached_ids)
                for idx, tok in enumerate(cached_ids):
                    req.loop.call_soon_threadsafe(
                        req.out_q.put_nowait, (tok, idx == n - 1, prompt_len, idx + 1)
                    )
                if n == 0:
                    req.loop.call_soon_threadsafe(req.out_q.put_nowait, (-1, True, prompt_len, 0))
                return
        self._ready.put(req)

    def _emit_token(self, stream: _ActiveStream, tok: int, *, finished: bool) -> None:
        req = stream.req
        is_eos = tok in EOS_TOKEN_IDS
        if not (finished and is_eos):
            stream.token_ids.append(tok)

        if finished and self.enable_cache and req.cache_key is not None:
            with self._cache_lock:
                if len(self._cache) < 4096:
                    self._cache[req.cache_key] = (list(stream.token_ids), req.prompt_len)

        req.loop.call_soon_threadsafe(
            req.out_q.put_nowait,
            (-1 if (finished and is_eos) else tok, finished, req.prompt_len, len(stream.token_ids)),
        )

    def _run_loop(self) -> None:
        free_slots: set[int] = set(range(self.max_batch))
        active: list[_ActiveStream] = []
        pending: collections.deque[_PreparedReq] = collections.deque()
        inflight_prefill: dict[int, _PreparedReq] = {}
        has_more_prefill = False
        deferred_steps = 0

        is_streaming = self.profile_cfg.name == "streaming"

        def _alloc_slot(prompt_len: int, projected_total: int) -> int:
            if self.max_batch > 32 and projected_total > 32:
                if prompt_len > 210:
                    cands = [s for s in free_slots if s >= 48]
                    sl = max(cands) if cands else max(free_slots)
                    free_slots.remove(sl)
                    return sl
                if prompt_len > 100:
                    cands = [s for s in free_slots if 24 <= s < 56]
                    if cands:
                        sl = min(cands)
                        free_slots.remove(sl)
                        return sl
            elif prompt_len > 180 and projected_total > 8:
                cap = min(self.max_batch - 1, 15 if projected_total <= 16 else 31)
                cands = [s for s in free_slots if s <= cap]
                if cands:
                    sl = max(cands)
                    free_slots.remove(sl)
                    return sl
            sl = min(free_slots)
            free_slots.remove(sl)
            return sl

        prof_steps = 0
        win_steps = 0
        win_mix_steps = 0
        win_mix_ms = 0.0
        win_dec_ms = 0.0
        win_pf_reqs = 0
        win_dec_toks = 0

        while not self._stop.is_set():
            if not active and not pending and not has_more_prefill:
                item = self._ready.get()
                if item is None:
                    break
                pending.append(item)
                while True:
                    try:
                        nxt = self._ready.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        return
                    pending.append(nxt)
            else:
                while True:
                    try:
                        nxt = self._ready.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        return
                    pending.append(nxt)

            if self.use_mixed:
                n_active = len(active)
                n_pending = len(pending)

                if is_streaming:
                    if n_active <= 8 and n_pending <= 2:
                        step_row_budget = min(
                            self.prefill_row_budget, self.profile_cfg.low_load_prefill_row_budget
                        )
                        step_win_budget = min(
                            self.max_admit_windows, self.profile_cfg.low_load_admit_windows
                        )
                    else:
                        step_row_budget = self.prefill_row_budget
                        step_win_budget = self.max_admit_windows
                elif n_active == 0:
                    step_row_budget = 768
                    step_win_budget = self.max_admit_windows
                elif n_active <= 16 and n_pending <= 6:
                    step_row_budget = min(
                        self.prefill_row_budget, self.profile_cfg.low_load_prefill_row_budget
                    )
                    step_win_budget = min(
                        self.max_admit_windows, self.profile_cfg.low_load_admit_windows
                    )
                else:
                    step_row_budget = self.prefill_row_budget
                    step_win_budget = self.max_admit_windows

                admit: list[_PreparedReq] = []
                admit_slots: list[int] = []

                if not has_more_prefill and pending and free_slots:
                    n_can = min(len(pending), len(free_slots))
                    should_admit = False
                    if is_streaming:
                        if (
                            n_active < 10
                            or n_can >= 2
                            or deferred_steps >= self.profile_cfg.coalesce_defer_steps
                        ):
                            should_admit = True
                        else:
                            pend_rows = sum(r.aligned_rows for r in pending)
                            if pend_rows >= 256:
                                should_admit = True
                            else:
                                deferred_steps += 1
                    elif n_active < 8:
                        should_admit = True
                    elif n_active <= 16 and n_pending <= 6:
                        if n_can >= 3 or deferred_steps >= 3:
                            should_admit = True
                        else:
                            pend_rows = sum(r.aligned_rows for r in pending)
                            pend_wins = sum(r.windows for r in pending)
                            if pend_rows >= 320 or pend_wins >= 4:
                                should_admit = True
                            else:
                                deferred_steps += 1
                    elif n_active < 48:
                        if n_can >= 5 or deferred_steps >= 1:
                            should_admit = True
                        else:
                            pend_rows = sum(r.aligned_rows for r in pending)
                            pend_wins = sum(r.windows for r in pending)
                            if pend_rows >= 512 or pend_wins >= 6:
                                should_admit = True
                            else:
                                deferred_steps += 1
                    else:
                        if n_can >= 5 or deferred_steps >= self.profile_cfg.coalesce_defer_steps:
                            should_admit = True
                        else:
                            pend_rows = sum(r.aligned_rows for r in pending)
                            pend_wins = sum(r.windows for r in pending)
                            if (pend_rows >= 512 or pend_wins >= 7) and len(free_slots) >= 4:
                                should_admit = True
                            else:
                                deferred_steps += 1

                    if should_admit:
                        deferred_steps = 0
                        first = pending.popleft()
                        admit.append(first)
                        admit_wins = first.windows
                        admit_aligned = first.aligned_rows

                        if (
                            pending
                            and len(free_slots) > len(admit)
                            and admit_aligned < step_row_budget
                            and admit_wins < step_win_budget
                        ):
                            scan_limit = min(len(pending), 32)
                            kept: list[_PreparedReq] = []
                            for _ in range(scan_limit):
                                cand = pending.popleft()
                                if (
                                    len(admit) < self.max_admit_reqs
                                    and len(admit) < len(free_slots)
                                    and admit_wins + cand.windows <= step_win_budget
                                    and admit_aligned + cand.aligned_rows <= step_row_budget
                                ):
                                    admit.append(cand)
                                    admit_wins += cand.windows
                                    admit_aligned += cand.aligned_rows
                                else:
                                    kept.append(cand)
                            for item in reversed(kept):
                                pending.appendleft(item)

                        proj_total = n_active + len(inflight_prefill) + len(admit)
                        admit_slots = [_alloc_slot(r.prompt_len, proj_total) for r in admit]
                        for r, sl in zip(admit, admit_slots, strict=True):
                            inflight_prefill[sl] = r

                dec_slots = [st.slot for st in active]
                dec_toks = [st.last_token for st in active]
                dec_pos = [st.pos for st in active]

                t0 = time.perf_counter()
                if admit or has_more_prefill:
                    dec_next, completed_pf, has_more_prefill = self.engine.mixed_step(
                        new_slots=admit_slots,
                        new_mels=[r.mel_obj for r in admit],
                        new_prefix_ids=[r.prefix_ids for r in admit],
                        new_suffix_ids=[r.suffix_ids for r in admit],
                        dec_slots=dec_slots,
                        dec_token_ids=dec_toks,
                        dec_positions=dec_pos,
                        prefill_row_budget=step_row_budget,
                    )
                    if self.profile:
                        dt = (time.perf_counter() - t0) * 1000.0
                        win_mix_steps += 1
                        win_mix_ms += dt
                        win_pf_reqs += len(admit)
                else:
                    dec_next = self.engine.decode_step(dec_slots, dec_toks, dec_pos)
                    completed_pf = []
                    if self.profile:
                        dt = (time.perf_counter() - t0) * 1000.0
                        win_dec_ms += dt

                if self.profile:
                    prof_steps += 1
                    win_steps += 1
                    win_dec_toks += len(active)
                    if win_steps >= 200:
                        pure_dec = max(1, win_steps - win_mix_steps)
                        print(
                            f"[ASR_PROF chip={self.chip_label} mode={self.profile_cfg.name}] "
                            f"steps={prof_steps} mix={win_mix_steps} "
                            f"({win_mix_ms / max(1, win_mix_steps):.2f}ms/mix, "
                            f"pf_reqs={win_pf_reqs}) dec={win_dec_ms / pure_dec:.2f}ms/step "
                            f"avg_B={win_dec_toks / win_steps:.1f}",
                            flush=True,
                        )
                        win_steps = 0
                        win_mix_steps = 0
                        win_mix_ms = 0.0
                        win_dec_ms = 0.0
                        win_pf_reqs = 0
                        win_dec_toks = 0

                if active:
                    still_active: list[_ActiveStream] = []
                    for st, tok in zip(active, dec_next, strict=True):
                        tok_i = int(tok)
                        st.pos += 1
                        st.last_token = tok_i
                        gen_count = len(st.token_ids) + (0 if tok_i in EOS_TOKEN_IDS else 1)
                        done = (
                            (tok_i in EOS_TOKEN_IDS)
                            or (gen_count >= st.req.max_tokens)
                            or (st.pos >= 1023)
                        )
                        self._emit_token(st, tok_i, finished=done)
                        if done:
                            free_slots.add(st.slot)
                        else:
                            still_active.append(st)
                    active = still_active

                for sl, tok in completed_pf:
                    tok_i = int(tok)
                    r = inflight_prefill.pop(sl)
                    st = _ActiveStream(req=r, slot=sl, pos=r.prompt_len, last_token=tok_i)
                    done = (tok_i in EOS_TOKEN_IDS) or (1 >= r.max_tokens)
                    self._emit_token(st, tok_i, finished=done)
                    if done:
                        free_slots.add(sl)
                    else:
                        active.append(st)
                continue

            # Legacy fallback (--no-mixed)
            admit_rounds = 0
            while pending and free_slots:
                max_rounds = 12 if (len(active) < 52 and len(pending) >= 4) else 1
                if admit_rounds >= max_rounds:
                    break
                n_active = len(active)
                n_can = min(len(pending), len(free_slots))
                should_admit = n_active < 8 or n_can >= 4 or deferred_steps >= 3
                if not should_admit:
                    deferred_steps += 1
                    break
                deferred_steps = 0
                first = pending.popleft()
                admit = [first]
                admit_wins = first.windows
                admit_rows = first.prompt_len
                if pending and len(free_slots) > 1:
                    scan_limit = min(len(pending), 32)
                    kept = []
                    for _ in range(scan_limit):
                        cand = pending.popleft()
                        if (
                            len(admit) < self.max_admit_reqs
                            and len(admit) < len(free_slots)
                            and admit_wins + cand.windows <= self.max_admit_windows
                            and admit_rows + cand.prompt_len <= 896
                        ):
                            admit.append(cand)
                            admit_wins += cand.windows
                            admit_rows += cand.prompt_len
                        else:
                            kept.append(cand)
                    for item in reversed(kept):
                        pending.appendleft(item)
                slots = [_alloc_slot(r.prompt_len, len(active) + len(admit)) for r in admit]
                first_tokens = self.engine.encode_and_prefill(
                    slots=slots,
                    mels_u16=[r.mel_obj for r in admit],
                    feat_lens=[r.feat_len for r in admit],
                    prefix_ids=[r.prefix_ids for r in admit],
                    suffix_ids=[r.suffix_ids for r in admit],
                )
                for r, sl, tok in zip(admit, slots, first_tokens, strict=True):
                    st = _ActiveStream(req=r, slot=sl, pos=r.prompt_len, last_token=int(tok))
                    done = (tok in EOS_TOKEN_IDS) or (1 >= r.max_tokens)
                    self._emit_token(st, int(tok), finished=done)
                    if done:
                        free_slots.add(sl)
                    else:
                        active.append(st)
                admit_rounds += 1

            if active:
                slots = [st.slot for st in active]
                toks_in = [st.last_token for st in active]
                positions = [st.pos for st in active]
                next_tokens = self.engine.decode_step(slots, toks_in, positions)
                still_active = []
                for st, tok in zip(active, next_tokens, strict=True):
                    tok_i = int(tok)
                    st.pos += 1
                    st.last_token = tok_i
                    gen_count = len(st.token_ids) + (0 if tok_i in EOS_TOKEN_IDS else 1)
                    done = (
                        (tok_i in EOS_TOKEN_IDS)
                        or (gen_count >= st.req.max_tokens)
                        or (st.pos >= 1023)
                    )
                    self._emit_token(st, tok_i, finished=done)
                    if done:
                        free_slots.add(st.slot)
                    else:
                        still_active.append(st)
                active = still_active


class AsrWorkerApp:
    """Raw ASGI OpenAI `/v1/audio/transcriptions` server over 1..N `ContinuousAsrScheduler`s."""

    def __init__(
        self,
        scheduler: ContinuousAsrScheduler | list[ContinuousAsrScheduler],
        mel: WhisperMelExtractor,
        *,
        rust_mel: Any | None = None,
        prepared_mel_cls: Any | None = None,
        served_model_name: str = "Qwen/Qwen3-ASR-1.7B-hf",
        default_max_tokens: int = 448,
        mel_threads: int = 16,
    ) -> None:
        self.schedulers: list[ContinuousAsrScheduler] = (
            scheduler if isinstance(scheduler, list) else [scheduler]
        )
        self.scheduler = self.schedulers[0]
        self._rr = 0
        self.mel = mel
        self.rust_mel = rust_mel
        self.prepared_mel_cls = prepared_mel_cls
        self.use_prepared_mel = self.scheduler.use_mixed and (prepared_mel_cls is not None)
        self.served_model_name = served_model_name
        self.default_max_tokens = default_max_tokens
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=mel_threads, thread_name_prefix="asr-mel"
        )
        tok = mel.tokenizer
        special = set(tok.all_special_ids)
        fast_tok: dict[int, str] = {}
        for tid in range(len(tok)):
            if tid in special:
                fast_tok[tid] = ""
            else:
                s = tok.decode([tid], skip_special_tokens=True)
                if "\ufffd" not in s:
                    fast_tok[tid] = s
        self._fast_tok = fast_tok
        tag_ids = tok.encode(ASR_TEXT_TAG, add_special_tokens=False)
        self._asr_text_tok_id: int = int(tag_ids[0]) if len(tag_ids) == 1 else -1

    def _pick_scheduler(self) -> ContinuousAsrScheduler:
        n = len(self.schedulers)
        if n == 1:
            s = self.schedulers[0]
            s.in_flight += 1
            return s
        start = self._rr % n
        best = self.schedulers[start]
        for off in range(1, n):
            cand = self.schedulers[(start + off) % n]
            if cand.in_flight < best.in_flight:
                best = cand
        self._rr = (self.schedulers.index(best) + 1) % n
        best.in_flight += 1
        return best

    def _preprocess(
        self,
        raw_audio: bytes,
        language: str | None,
        request_prompt: str | None,
    ) -> tuple[Any, int, int, int, list[int], list[int], float, str | None]:
        if self.use_prepared_mel and self.rust_mel is not None:
            got = self.rust_mel.extract_wav(raw_audio)
            if got is not None:
                mel_obj, feat_len, dur = got
            else:
                wav, dur = decode_audio_16k(raw_audio)
                mel_obj, feat_len = self.rust_mel.extract_f32(wav)
        else:
            wav, dur = decode_audio_16k(raw_audio)
            mel_u16, feat_len = self.mel.extract_bf16_u16(wav)
            if self.use_prepared_mel and self.prepared_mel_cls is not None:
                mel_obj = self.prepared_mel_cls.from_u16_array(mel_u16, feat_len)
            else:
                mel_obj = mel_u16

        arows = audio_rows_for_frames(feat_len)
        wins = max(1, (arows + 103) // 104)
        prefix_ids, suffix_ids = self.mel.prompt_parts(
            language=language, request_prompt=request_prompt
        )
        cache_key: str | None = None
        if self.scheduler.enable_cache:
            h = hashlib.blake2b(digest_size=16)
            h.update(raw_audio)
            h.update((language or "").encode())
            h.update((request_prompt or "").encode())
            cache_key = h.hexdigest()
        return mel_obj, feat_len, arows, wins, prefix_ids, suffix_ids, dur, cache_key

    async def _send_json(self, send, status: int, payload: object) -> None:
        body = json.dumps(payload).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def _handle_transcription(self, scope, receive, send) -> None:
        chunks: list[bytes] = []
        while True:
            msg = await receive()
            b = msg.get("body", b"")
            if b:
                chunks.append(b)
            if not msg.get("more_body", False):
                break
        body = b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")

        content_type = ""
        for k, v in scope.get("headers", ()):
            if k.lower() == b"content-type":
                content_type = v.decode("latin-1")
                break

        try:
            fields, file_bytes = parse_multipart_form(content_type, body)
        except Exception as exc:
            await self._send_json(send, 400, {"error": f"invalid multipart request: {exc}"})
            return

        if not file_bytes:
            await self._send_json(send, 400, {"error": "missing audio file"})
            return

        model_name = fields.get("model") or self.served_model_name
        language = fields.get("language")
        if language == "":
            language = None
        req_prompt = fields.get("prompt")
        stream_flag = fields.get("stream", "false").lower() in ("true", "1", "yes")
        include_usage = fields.get("stream_include_usage", "false").lower() in ("true", "1", "yes")
        cont_usage = fields.get("stream_continuous_usage_stats", "false").lower() in (
            "true",
            "1",
            "yes",
        )
        max_tok_raw = fields.get("max_completion_tokens") or fields.get("max_tokens")
        max_tokens = int(max_tok_raw) if max_tok_raw else self.default_max_tokens
        if max_tokens <= 0:
            max_tokens = self.default_max_tokens

        loop = asyncio.get_running_loop()
        (
            mel_obj,
            feat_len,
            arows,
            wins,
            prefix_ids,
            suffix_ids,
            dur,
            cache_key,
        ) = await loop.run_in_executor(
            self._pool, self._preprocess, file_bytes, language, req_prompt
        )
        prompt_len = len(prefix_ids) + arows + len(suffix_ids)
        aligned_rows = ((prompt_len + 63) // 64) * 64
        req_id = f"transcribe-{uuid.uuid4().hex[:16]}"
        out_q: asyncio.Queue[tuple[int, bool, int, int] | None] = asyncio.Queue()

        prep = _PreparedReq(
            req_id=req_id,
            model=model_name,
            mel_obj=mel_obj,
            feat_len=feat_len,
            audio_rows=arows,
            windows=wins,
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            prompt_len=prompt_len,
            aligned_rows=aligned_rows,
            max_tokens=max_tokens,
            language_forced=bool(language),
            audio_duration_s=dur,
            loop=loop,
            out_q=out_q,
            cache_key=cache_key,
        )
        sched = self._pick_scheduler()
        try:
            sched.submit(prep)

            tok_dec = self.mel.tokenizer
            fast_tok = self._fast_tok
            tag_id = self._asr_text_tok_id
            lang_forced = bool(language)

            if not stream_flag:
                tok_ids: list[int] = []
                while True:
                    item = await out_q.get()
                    if item is None:
                        break
                    tok, finished, _, _ = item
                    if tok >= 0:
                        tok_ids.append(tok)
                    if finished:
                        break
                text = self.mel.decode_tokens(tok_ids)
                await self._send_json(send, 200, {"text": text})
                return

            created = int(time.time())
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"text/event-stream; charset=utf-8"),
                        (b"cache-control", b"no-cache"),
                        (b"x-accel-buffering", b"no"),
                    ],
                }
            )
            final_prompt_tokens = prompt_len
            final_comp_tokens = 0
            tok_ids_s: list[int] = []
            emitted_text = ""
            saw_asr_tag = lang_forced
            sse_head = (
                f'data: {{"id":{json.dumps(req_id)},"object":"transcription.chunk",'
                f'"created":{created},"model":{json.dumps(model_name)},'
                f'"choices":[{{"delta":{{"content":'
            )
            while True:
                item = await out_q.get()
                if item is None:
                    break
                tok, finished, p_toks, c_toks = item
                final_prompt_tokens = p_toks
                final_comp_tokens = c_toks
                if tok >= 0:
                    tok_ids_s.append(tok)
                if not saw_asr_tag:
                    if tok >= 0 and tok == tag_id:
                        saw_asr_tag = True
                        delta = ""
                    elif finished:
                        full = tok_dec.decode(tok_ids_s, skip_special_tokens=True)
                        if ASR_TEXT_TAG in full:
                            _, clean = full.rsplit(ASR_TEXT_TAG, 1)
                        else:
                            clean = full
                        delta = clean[len(emitted_text) :] if clean.startswith(emitted_text) else ""
                        emitted_text = clean
                    else:
                        delta = ""
                elif tok >= 0 and tok in fast_tok:
                    delta = fast_tok[tok]
                    emitted_text += delta
                elif tok < 0:
                    delta = ""
                else:
                    full = tok_dec.decode(tok_ids_s, skip_special_tokens=True)
                    if not lang_forced and ASR_TEXT_TAG in full:
                        _, clean = full.rsplit(ASR_TEXT_TAG, 1)
                    else:
                        clean = full
                    if clean.startswith(emitted_text):
                        delta = clean[len(emitted_text) :]
                        emitted_text = clean
                    else:
                        delta = ""
                if not delta and not finished:
                    continue
                if not finished and not (include_usage and cont_usage):
                    sse = (sse_head + json.dumps(delta) + "}}]}\n\n").encode()
                else:
                    choice: dict[str, Any] = {"delta": {"content": delta}}
                    if finished:
                        choice["finish_reason"] = "stop"
                    chunk_obj: dict[str, Any] = {
                        "id": req_id,
                        "object": "transcription.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [choice],
                    }
                    if include_usage and (cont_usage or finished):
                        chunk_obj["usage"] = {
                            "prompt_tokens": final_prompt_tokens,
                            "completion_tokens": final_comp_tokens,
                            "total_tokens": final_prompt_tokens + final_comp_tokens,
                        }
                    sse = f"data: {json.dumps(chunk_obj, separators=(',', ':'))}\n\n".encode()
                await send({"type": "http.response.body", "body": sse, "more_body": True})
                if finished:
                    break

            await send(
                {"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False}
            )
        finally:
            sched.in_flight -= 1

    async def __call__(self, scope, receive, send) -> None:
        stype = scope["type"]
        if stype == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    for s in self.schedulers:
                        s.stop()
                    self._pool.shutdown(wait=False)
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if stype != "http":
            return

        path = scope["path"]
        method = scope["method"]
        if path == "/health" and method == "GET":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return
        if path == "/v1/models" and method == "GET":
            await self._send_json(
                send,
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.served_model_name,
                            "object": "model",
                            "owned_by": "furiosa",
                        }
                    ],
                },
            )
            return
        if path == "/v1/audio/transcriptions" and method == "POST":
            await self._handle_transcription(scope, receive, send)
            return
        await self._send_json(send, 404, {"error": f"unknown endpoint {method} {path}"})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="8-PE RNGD Dual-Mode FastAsr OpenAI transcription server."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B-hf")
    parser.add_argument("--model-path", default=_DEFAULT_SNAPSHOT)
    parser.add_argument("--mode", choices=["streaming", "max_throughput"], default="max_throughput")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8201)
    parser.add_argument(
        "--chips",
        default=None,
        help="Comma-separated physical chip IDs to serve in-process (e.g. 2,3).",
    )
    parser.add_argument(
        "--max-batch", type=int, default=None, help="Override per-chip max_batch from profile."
    )
    parser.add_argument(
        "--max-admit-windows", type=int, default=None, help="Override max encoder windows per step."
    )
    parser.add_argument(
        "--max-admit-reqs", type=int, default=None, help="Override max admitted reqs per step."
    )
    parser.add_argument(
        "--prefill-row-budget", type=int, default=None, help="Override aligned prefill row budget."
    )
    parser.add_argument("--mel-threads", type=int, default=16)
    parser.add_argument(
        "--no-mixed",
        action="store_true",
        help="Disable fused FastAsrMixedLaunch (diagnostic fallback).",
    )
    parser.add_argument(
        "--no-rust-mel", action="store_true", help="Disable zero-GIL Rust mel extractor."
    )
    parser.add_argument("--enable-cache", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)

    import furiosa_opt_engine as engine_mod

    t0 = time.perf_counter()
    prof_cfg = DEPLOY_PROFILES[args.mode]
    mel = WhisperMelExtractor(args.model_path)
    rust_mel = None
    prepared_mel_cls = getattr(engine_mod.qwen3_asr, "PreparedMel", None)
    if not args.no_rust_mel and hasattr(engine_mod.qwen3_asr, "RustMelExtractor"):
        mel_np = np.ascontiguousarray(mel.mel_filters_t.numpy(), dtype=np.float32)
        rust_mel = engine_mod.qwen3_asr.RustMelExtractor(mel_np)

    profile_flag = args.profile or os.environ.get("FURIOSA_ASR_PROFILE", "") == "1"
    use_mixed = not args.no_mixed

    schedulers: list[ContinuousAsrScheduler] = []
    if args.chips:
        chip_ids = [int(x.strip()) for x in args.chips.split(",") if x.strip()]
        devices = [engine_mod.Device(engine_mod.Placement([cid], range(8))) for cid in chip_ids]
        loaded: list[Any] = [None] * len(chip_ids)

        def _load_idx(i: int) -> None:
            loaded[i] = engine_mod.qwen3_asr.FastAsr(args.model_path, devices[i])

        threads = [threading.Thread(target=_load_idx, args=(i,)) for i in range(len(chip_ids))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        for cid, fast_asr in zip(chip_ids, loaded, strict=True):
            schedulers.append(
                ContinuousAsrScheduler(
                    fast_asr,
                    mel,
                    chip_label=str(cid),
                    profile_cfg=prof_cfg,
                    max_batch=args.max_batch,
                    max_admit_windows=args.max_admit_windows,
                    max_admit_reqs=args.max_admit_reqs,
                    prefill_row_budget=args.prefill_row_budget,
                    use_mixed=use_mixed,
                    enable_cache=args.enable_cache,
                    profile=profile_flag,
                )
            )
        print(
            f"[asr_server] loaded {len(chip_ids)}x FastAsr mode={prof_cfg.name} chips={chip_ids} "
            f"in {time.perf_counter() - t0:.2f}s (max_batch={schedulers[0].max_batch}/chip, "
            f"row_budget={schedulers[0].prefill_row_budget}, mixed={use_mixed}, "
            f"rust_mel={rust_mel is not None}, cache={args.enable_cache})",
            flush=True,
        )
    else:
        placement = engine_mod.Placement.visible([0], range(8))
        device = engine_mod.Device(placement)
        fast_asr = engine_mod.qwen3_asr.FastAsr(args.model_path, device)
        chip_lbl = os.environ.get("FURIOSA_VISIBLE_CHIPS", "0")
        schedulers.append(
            ContinuousAsrScheduler(
                fast_asr,
                mel,
                chip_label=chip_lbl,
                profile_cfg=prof_cfg,
                max_batch=args.max_batch,
                max_admit_windows=args.max_admit_windows,
                max_admit_reqs=args.max_admit_reqs,
                prefill_row_budget=args.prefill_row_budget,
                use_mixed=use_mixed,
                enable_cache=args.enable_cache,
                profile=profile_flag,
            )
        )
        print(
            f"[asr_server] loaded FastAsr mode={prof_cfg.name} chip={chip_lbl} "
            f"in {time.perf_counter() - t0:.2f}s (max_batch={schedulers[0].max_batch}, "
            f"row_budget={schedulers[0].prefill_row_budget}, mixed={use_mixed}, "
            f"rust_mel={rust_mel is not None}, cache={args.enable_cache})",
            flush=True,
        )

    app = AsrWorkerApp(
        schedulers,
        mel,
        rust_mel=rust_mel,
        prepared_mel_cls=prepared_mel_cls,
        served_model_name=args.model,
        mel_threads=args.mel_threads,
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.bind((args.host, args.port))
    sock.listen(2048)

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        access_log=False,
        backlog=2048,
    )
    uvicorn.Server(config).run(sockets=[sock])


if __name__ == "__main__":
    main()
