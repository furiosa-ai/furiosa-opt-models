"""Run one Qwen3-TTS frame for each scheduled SGLang request."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult

import furiosa_opt_engine as engine
from furiosa_opt_sglang.generation import Schedule

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from furiosa_opt_sglang.runner import Runner
    from furiosa_opt_sglang.tts import Speech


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
    schedule = Schedule.parse(batch)
    slots = cast("list[int]", batch.req_pool_indices.tolist())
    token_ids = [0] * len(batch.reqs)
    audio: list[dict[str, object] | None] = [None] * len(batch.reqs)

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
            final = stop == state.rows.shape[0]
            for position in range(cached, stop, decoder.rows):
                chunk_stop = min(position + decoder.rows, stop)
                rows = state.rows[position:chunk_stop]
                last = final and chunk_stop == stop
                scores = _forward(
                    runner,
                    speaker,
                    storage,
                    slot,
                    position,
                    chunk_stop - position,
                    rows,
                    speech,
                    keep=engine.decoder.Keep.LAST if last else engine.decoder.Keep.NONE,
                )
            state.computed = stop
            if not final:
                continue
        else:
            if state.computed != state.rows.shape[0] or state.next_row is None:
                raise ValueError("Qwen3-TTS decode started before its prompt completed")
            if len(tokens) != 1:
                raise ValueError("Qwen3-TTS decode requires one scheduled row")
            scores = _forward(
                runner,
                speaker,
                storage,
                slot,
                cached,
                1,
                state.next_row,
                speech,
                keep=engine.decoder.Keep.LAST,
            )

        frame = speech.frame(scores, state)
        if state.finished:
            token_ids[index] = _stop_token(speech)
            audio[index] = {"samples": speech.audio(state.frames), "rate": speech.rate}
        else:
            token_ids[index] = 0 if frame is not None else _stop_token(speech)

    return GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None,
            customized_info={"furiosa_audio": audio},
        ),
        next_token_ids=torch.tensor(token_ids, dtype=torch.int64),
        can_run_cuda_graph=False,
    )


def _forward(
    runner: Runner,
    speaker: engine.qwen3_tts.Speaker,
    cache: engine.decoder.Cache,
    slot: int,
    position: int,
    count: int,
    rows: engine.HbmTensor,
    speech: Speech,
    *,
    keep: engine.decoder.Keep,
) -> engine.HbmTensor:
    pool = runner.req_to_token_pool
    decoder = runner.model.loaded.core
    if pool is None or decoder.model is None:
        raise RuntimeError("Qwen3-TTS cache or speaker was released")
    block = decoder.pool.block
    table = pool.req_to_token[slot, : position + count : block] // block
    request = engine.decoder.Request(
        [cast("list[int]", table.tolist())],
        position,
        speech.pads(count),
        keep,
        overrides=[(0, rows)],
    )
    result = speaker.forward([request], cache)
    return result


def _stop_token(speech: Speech) -> int:
    token = speech.tokenizer.eos_token_id
    if not isinstance(token, int):
        raise ValueError("Qwen3-TTS tokenizer must define an EOS token")
    return token
