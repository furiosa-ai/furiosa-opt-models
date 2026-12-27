"""vLLM's sleep mode on the engine: freeing device memory is dropping what holds it, and waking
loads or allocates it again.

- Sleep mode needs `enable_sleep_mode`, under which a load keeps the copy of the checkpoint's
  tensors in host memory that it loaded. Level 1 keeps that copy and waking loads it again;
  level 2 and `release` drop it, and waking reads the checkpoint's files into a new copy.
- A released KV cache keeps its spec and block count, from which waking allocates it at once.
- Waking restores one tag after another, each awake once restored, so a retry after a failure
  restores only what still sleeps.
- `reload` loads the awake weights again from the checkpoint's files, into the device memory the
  served ones free first.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final, assert_never

import furiosa_opt_engine as engine
from furiosa_opt_vllm.admission import Refused
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.drafting import Drafter, Drafting
from furiosa_opt_vllm.encoder import Encoder
from furiosa_opt_vllm.fast_asr import FastAsrModel
from furiosa_opt_vllm.runner import Storage, Weights
from furiosa_opt_vllm.selection import Speculation

if TYPE_CHECKING:
    from collections.abc import Collection

    from furiosa_opt_vllm.runner import Runner, Tag

# The memory sleep mode moves, in the order waking restores it; releasing goes the other way, so a
# cache that was never allocated is refused before the weights leave.
TAGS: Final[tuple[Tag, ...]] = ("weights", "kv_cache")


def decoder(runner: Runner) -> Decoder:
    """The loaded decoder, whose weights and cache storage sleep mode moves."""
    match runner.model:
        case Decoder():
            return runner.model
        case None:
            raise RuntimeError("load_model must precede sleep mode")
        case Encoder() | FastAsrModel():
            raise NotImplementedError("sleep mode moves the memory of a decoder only")
        case _:
            assert_never(runner.model)


def drafter(runner: Runner) -> Drafter | None:
    """The draft model beside the decoder, whose weights and cache move with the target's."""
    match runner.selection:
        case Speculation(proposer=(Drafter() as drafter) | Drafting(drafter=drafter)):
            return drafter
        case _:
            return None


def synchronize(runner: Runner) -> None:
    """Wait for the calls of the target and its draft model to end."""
    decoder(runner).device.synchronize()
    if (draft := drafter(runner)) is not None:
        draft.decoder.device.synchronize()


def sleep(runner: Runner, level: int) -> None:
    """Release the weights and the KV cache; level 1 keeps the weights' copy."""
    release(runner, TAGS, decoder(runner).copy if level == 1 else None)


def release(runner: Runner, tags: Collection[str], copy: engine.Checkpoint | None = None) -> None:
    """Release the memory of the awake `tags`; released weights keep `copy`, and a draft model's
    its own copy along with it."""
    if not runner.vllm_config.model_config.enable_sleep_mode:
        raise Refused(
            "enable_sleep_mode",
            "sleeps only with enable_sleep_mode, whose loads keep the weights' copy for level 1",
        )
    served = decoder(runner)
    draft = drafter(runner)
    synchronize(runner)
    for tag in reversed(TAGS):
        if tag not in tags or tag in runner.asleep:
            continue
        match tag:
            case "weights":
                if draft is not None:
                    kept = draft.decoder.copy if copy is not None else None
                    draft.decoder = replace(draft.decoder, weights=None, copy=kept)
                runner.model = replace(served, weights=None, media_weights=None, copy=None)
                runner.asleep[tag] = Weights(copy)
            case "kv_cache":
                if runner.cache is None:
                    raise RuntimeError("initialize_kv_cache must precede sleep mode")
                runner.asleep[tag] = Storage(runner.cache.spec, runner.cache.blocks)
                if isinstance(runner.selection, Speculation) and isinstance(
                    proposer := runner.selection.proposer, Drafting
                ):
                    proposer.release_cache()
                runner.cache = None


def wake_up(runner: Runner, tags: Collection[str] | None) -> None:
    """Restore the memory of `tags`, or of every tag."""
    for tag in TAGS:
        if tags is not None and tag not in tags:
            continue
        match runner.asleep.get(tag):
            case Weights(copy):
                released = decoder(runner)
                copy = released.checkpoint.mapped().read() if copy is None else copy
                weights = released.model.load(copy, released.device)
                media_weights = (
                    released.media.load(copy, released.device)
                    if released.media is not None
                    else None
                )
                restored = replace(
                    released, weights=weights, media_weights=media_weights, copy=copy
                )
                if (draft := drafter(runner)) is not None:
                    source = draft.decoder.copy
                    source = draft.decoder.checkpoint.mapped().read() if source is None else source
                    draft.decoder = replace(draft.decoder, copy=source)
                    draft.loaded(restored, source)
                runner.model = restored
            case Storage(spec, blocks):
                runner.cache = engine.decoder.Cache(spec, decoder(runner).device, blocks)
                if isinstance(runner.selection, Speculation) and isinstance(
                    proposer := runner.selection.proposer, Drafting
                ):
                    try:
                        proposer.restore_cache()
                    except Exception:
                        runner.cache = None
                        raise
            case None:
                continue
        del runner.asleep[tag]
    synchronize(runner)


def reload(runner: Runner) -> None:
    """Load the awake weights, a draft model's with the target's, again from the checkpoints'
    files into the device memory the served ones free first; under sleep mode from new copies,
    which replace the decoders' once they load. The files are read before the served weights leave
    the device, so files that cannot be read keep them serving; a failed load leaves no weights on
    the device and the decoders their copies. The draft cache's held prefixes were computed by the
    replaced weights, so drafting starts over from each request's first token."""
    if "weights" in runner.asleep:
        raise RuntimeError("reload_weights requires awake weights; wake them up first")
    served, draft = decoder(runner), drafter(runner)
    target_source, target_copy = read(runner, served)
    draft_source, draft_copy = (None, None) if draft is None else read(runner, draft.decoder)
    # The load takes the served weights' memory: their calls end (vLLM does not pause its steps
    # for reload_weights), then their last reference drops.
    synchronize(runner)
    runner.model = released = replace(served, weights=None)
    del served
    if draft is not None:
        draft.decoder = replace(draft.decoder, weights=None)
    if isinstance(runner.selection, Speculation) and isinstance(
        proposer := runner.selection.proposer, Drafting
    ):
        if proposer.session is not None:
            proposer.session.reset()
    weights = released.model.load(target_source, released.device)
    loaded = replace(released, weights=weights, copy=target_copy)
    if draft is not None and draft_source is not None:
        try:
            draft.loaded(loaded, draft_source)
        except BaseException:
            # The target's new weights leave with the draft's: the runner keeps the released
            # decoder and the draft its previous copy.
            del loaded, weights
            raise
        draft.decoder = replace(draft.decoder, copy=draft_copy)
    runner.model = loaded


def read(runner: Runner, served: Decoder) -> tuple[engine.Checkpoint, engine.Checkpoint | None]:
    """The checkpoint files `served` loads again from, and under sleep mode their copy, which the
    load reads instead."""
    mapped = served.checkpoint.mapped()
    if not runner.vllm_config.model_config.enable_sleep_mode:
        return mapped, None
    copy = mapped.read()
    return copy, copy
