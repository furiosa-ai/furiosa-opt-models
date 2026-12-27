"""Run one Qwen3-TTS frame for each scheduled SGLang request."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult

import furiosa_opt_engine as engine
from furiosa_opt_sglang.generation import Schedule

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    from furiosa_opt_sglang.runner import Runner
    from furiosa_opt_sglang.tts import RequestState, Speech


def issue(runner: Runner, batch: ScheduleBatch) -> GenerationBatchResult:
    """Advance each TTS request by one codec frame, emitting audio with its terminal token."""
    speech = runner.speech
    pool = runner.req_to_token_pool
    model = runner.model.loaded
    if speech is None or pool is None or model.cache is None or model.cache.storage is None:
        raise RuntimeError("Qwen3-TTS runner and cache must be initialized before generation")
    speaker = speech.speaker
    storage = model.cache.storage
    decoder = model.core
    if decoder.model is None or decoder.pool is None:
        raise RuntimeError("Qwen3-TTS decoder cache was released")
    schedule = Schedule.parse(batch)
    slots = cast("list[int]", batch.req_pool_indices.tolist())
    token_ids = [0] * len(batch.reqs)
    audio: list[dict[str, object] | None] = [None] * len(batch.reqs)

    pending: list[_Pending] = []
    for index, (request, slot, tokens, cached) in enumerate(
        zip(batch.reqs, slots, schedule.inputs.tokens, schedule.inputs.cached, strict=True)
    ):
        state = runner.speech_requests.get(slot)
        if state is None:
            params = cast("dict[str, object]", request.sampling_params.custom_params or {})
            info = params.get("furiosa_tts")
            if not isinstance(info, dict):
                raise ValueError("Qwen3-TTS requires furiosa_tts request parameters")
            sampling = request.sampling_params
            state = speech.state(
                cast("dict[str, object]", info),
                len(request.origin_input_ids),
                temperature=float(sampling.temperature),
                top_k=int(sampling.top_k),
                top_p=float(sampling.top_p),
                repetition_penalty=float(sampling.repetition_penalty),
                max_frames=int(sampling.max_new_tokens or 512),
                seed=cast("int | None", sampling.sampling_seed),
            )
            runner.speech_requests[slot] = state

        if batch.forward_mode.is_extend():
            if not tokens:
                raise ValueError("Qwen3-TTS prompt extension must schedule at least one row")
            if cached != state.computed:
                raise ValueError(
                    f"Qwen3-TTS prompt cache starts at {cached}, expected {state.computed}"
                )
            stop = cached + len(tokens)
            if stop > state.rows.shape[0]:
                raise ValueError("SGLang scheduled rows beyond the Qwen3-TTS prompt")
            pending.append(_Pending(index, slot, state, cached, stop, False))
        else:
            if state.computed != state.rows.shape[0] or state.next_row is None:
                raise ValueError("Qwen3-TTS decode started before its prompt completed")
            if len(tokens) != 1:
                raise ValueError("Qwen3-TTS decode requires one scheduled row")
            pending.append(_Pending(index, slot, state, cached, cached + 1, True))

    # A call has one chunk per request, in request order. Revisit longer prompt extensions in
    # later calls so their own previous chunks are already in KV cache; compatible requests share
    # each call instead of launching one speaker forward apiece.
    cursor: int | None = None
    while pending:
        selected, cursor = _select_round(pending, decoder.rows, cursor)
        block_tables = _block_tables(pool.req_to_token, selected, decoder.pool.block)
        requests: list[engine.decoder.Request] = []
        completed: list[tuple[_Pending, int, bool]] = []
        for (work, count), blocks in zip(selected, block_tables, strict=True):
            rows = (
                work.state.next_row
                if work.decode
                else work.state.rows[work.position : work.position + count]
            )
            if rows is None:
                raise RuntimeError("Qwen3-TTS decode row was released before execution")
            position = work.position
            last = work.decode or work.position + count == work.state.rows.shape[0]
            requests.append(
                engine.decoder.Request(
                    [blocks],
                    position,
                    speech.pads(count),
                    engine.decoder.Keep.LAST if last else engine.decoder.Keep.NONE,
                    overrides=[(0, rows)],
                )
            )
            completed.append((work, count, last))

        scores, prepared = speaker.forward(requests, storage)
        completing = [work for work, _, last in completed if last]
        for work, count, _ in completed:
            work.position += count
            if not work.decode:
                work.state.computed = work.position
        pending = [work for work in pending if work.position < work.stop]
        if not completing:
            continue

        host_scores = scores.to_host().numpy()
        firsts = _first_codes(speech, completing, host_scores)
        engine_firsts = [
            0 if first == speech.eos and len(work.state.frames) >= 2 else first
            for work, first in zip(completing, firsts, strict=True)
        ]
        seeds = [speech.seed(work.state) for work in completing]
        frames = speaker.frames(
            prepared,
            engine_firsts,
            seeds,
            temperature=speech.subtalker_temperature,
            top_k=speech.subtalker_top_k,
            top_p=speech.subtalker_top_p,
        ).tolist()
        _publish_frames(speech, completing, firsts, frames, token_ids, audio)

    return GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None,
            customized_info={"furiosa_audio": audio},
        ),
        next_token_ids=torch.tensor(token_ids, dtype=torch.int64),
        can_run_cuda_graph=False,
    )


@dataclass(slots=True)
class _Pending:
    index: int
    slot: int
    state: RequestState
    position: int
    stop: int
    decode: bool


def _select_round(
    pending: list[_Pending], capacity: int, cursor: int | None
) -> tuple[list[tuple[_Pending, int]], int | None]:
    """Take one chunk per slot in round-robin order within the compiled row budget."""
    active = [work for work in pending if work.position < work.stop]
    if len({work.slot for work in active}) != len(active):
        raise ValueError("SGLang scheduled a Qwen3-TTS slot more than once")
    if cursor is not None:
        previous = next((at for at, work in enumerate(active) if work.slot == cursor), None)
        if previous is not None:
            start = (previous + 1) % len(active)
            active = active[start:] + active[:start]
    selected: list[tuple[_Pending, int]] = []
    for at, work in enumerate(active):
        if capacity == 0:
            break
        count = min(work.stop - work.position, max(1, capacity // (len(active) - at)))
        selected.append((work, count))
        capacity -= count
    if active and not selected:
        raise RuntimeError("Qwen3-TTS could not schedule a pending request")
    return selected, selected[-1][0].slot if selected else cursor


def _next_token(speech: Speech, state: RequestState) -> int:
    """Return the framework's stop token after completion, including a max-frame boundary."""
    return _stop_token(speech) if state.finished else 0


def _first_codes(speech: Speech, works: list[_Pending], rows: Any) -> list[int]:
    """Sample each returned score row against the request that kept it."""
    if len(rows) != len(works):
        raise RuntimeError("Qwen3-TTS score rows do not match their kept requests")
    return [speech.first_row(rows[at], work.state) for at, work in enumerate(works)]


def _block_tables(
    req_to_token: torch.Tensor, selected: list[tuple[_Pending, int]], block: int
) -> list[list[int]]:
    """Read one round's paged block tables with one host transfer, preserving row lengths."""
    if not selected:
        return []
    if block < 1:
        raise ValueError("Qwen3-TTS cache block size must be positive")
    ends = [work.position + count for work, count in selected]
    slots = [work.slot for work, _ in selected]
    tables = (req_to_token[slots, : max(ends) : block] // block).tolist()
    return [table[: (end + block - 1) // block] for table, end in zip(tables, ends, strict=True)]


def _publish_frames(
    speech: Speech,
    works: list[_Pending],
    firsts: list[int],
    frames: list[list[int]],
    token_ids: list[int],
    audio: list[dict[str, object] | None],
) -> None:
    """Publish each sampled frame and optional waveform at its original batch index."""
    if len(works) != len(firsts) or len(works) != len(frames):
        raise RuntimeError("Qwen3-TTS frame rows do not match their kept requests")
    for work, first, frame in zip(works, firsts, frames, strict=True):
        if first == speech.eos and len(work.state.frames) >= 2:
            work.state.finished = True
            token_ids[work.index] = _stop_token(speech)
        else:
            speech.accept_frame(work.state, first, frame)
            token_ids[work.index] = _next_token(speech, work.state)
        if work.state.finished:
            if work.state.exhausted:
                audio[work.index] = {
                    "error": (
                        "Qwen3-TTS exhausted its codec budget without EOS; increase max_new_tokens"
                    )
                }
                continue
            audio[work.index] = {
                "samples": (
                    speech.audio(work.state.frames, reference=work.state.reference)
                    if work.state.reference
                    else speech.audio(work.state.frames)
                ),
                "rate": speech.rate,
            }


def _stop_token(speech: Speech) -> int:
    token = speech.tokenizer.eos_token_id
    if not isinstance(token, int):
        raise ValueError("Qwen3-TTS tokenizer must define an EOS token")
    return token
