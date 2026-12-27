"""SGLang's memory saver on the engine: releasing memory by tag drops what holds it, and resuming
loads or allocates it again.

- Only `--enable-memory-saver` releases memory, as with SGLang's own allocator.
- With `--enable-weights-cpu-backup`, released weights keep the copy of the checkpoint's tensors in
  host memory that the server loaded, and resuming loads it again. Without it, resuming reads the
  checkpoint's files as they are then, so releasing the weights also flushes the cache SGLang
  keeps of them, as its own weight updates do.
- A released KV cache keeps its spec and block count, from which resuming allocates it.
- Resuming restores one tag after another, each awake once restored; `cuda_graph` names no memory
  of the engine.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Final, assert_never, cast

from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from typing_extensions import override

import furiosa_opt_models as engine
from furiosa_opt_sglang.cache import Cache
from furiosa_opt_sglang.decoder import Decoder
from furiosa_opt_sglang.generation.model import Model
from furiosa_opt_sglang.runner import Storage, Weights

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from furiosa_opt_sglang.runner import Module, Tag

# The memory the memory saver moves, in the order resuming restores it, as SGLang resumes it.
TAGS: Final[tuple[Tag, ...]] = ("weights", "kv_cache")


class Adapter(TorchMemorySaverAdapter):
    """SGLang controls admission and tag order; this adapter moves engine storage."""

    def __init__(self) -> None:
        self.binding: tuple[Module, Callable[[], bool]] | None = None

    def bind(self, module: Module, flush: Callable[[], bool]) -> None:
        self.binding = module, flush

    @override
    def pause(self, tag: str) -> None:
        assert self.binding is not None, "the scheduler binds memory before releasing it"
        module, flush = self.binding
        release(module, (tag,), flush)

    @override
    def resume(self, tag: str) -> None:
        assert self.binding is not None, "the scheduler binds memory before restoring it"
        module, _ = self.binding
        resume(module, (tag,))

    @property
    @override
    def enabled(self) -> bool:
        return True

    @override
    def configure_subprocess(self) -> AbstractContextManager[None]:
        return nullcontext()

    @override
    def region(self, tag: str, enable_cpu_backup: bool = False) -> AbstractContextManager[None]:
        return nullcontext()

    @override
    def cuda_graph(self, **kwargs: None) -> AbstractContextManager[None]:
        return nullcontext()

    @override
    def disable(self) -> AbstractContextManager[None]:
        return nullcontext()


def served(module: Module) -> tuple[Model, Decoder, Cache]:
    """The model `module` serves, the decoder that holds its weights and the token pool that holds
    its cache storage."""
    match module.loaded:
        case Model(core=Decoder() as decoder, cache=Cache() as cache) as model:
            return model, decoder, cache
        case _:
            raise NotImplementedError("the memory saver moves the memory of a decoder only")


def reload(module: Module) -> None:
    """Load the checkpoint again, keeping the old host copy until the new weights load."""
    if "weights" in module.asleep:
        raise RuntimeError("resume the weights first")
    model, decoder, _ = served(module)
    mapped = decoder.checkpoint.mapped()
    copy = mapped.read() if decoder.copy is not None else None
    source = type(decoder.model).from_checkpoint(
        mapped if copy is None else copy, **decoder.options
    )
    decoder.device.synchronize()
    released = replace(decoder, loaded=None)
    module.loaded = replace(model, core=released)
    del model, decoder
    loaded = source.to_device(released.device)
    module.loaded = replace(module.loaded, core=replace(released, loaded=loaded, copy=copy))


def release(module: Module, tags: Collection[str] | None, flush: Callable[[], bool]) -> None:
    """Release the memory of the awake `tags`, or of every tag when none are named, as SGLang
    names them; `flush` drops SGLang's cache."""
    from sglang.srt.runtime_context import get_exec

    # SGLang's configuration bags leave their fields untyped.
    if not cast("bool", get_exec().features.enable_memory_saver):
        return
    model, decoder, cache = served(module)
    for tag in reversed(TAGS):
        if (tags and tag not in tags) or tag in module.asleep:
            continue
        match tag:
            case "kv_cache":
                assert cache.storage is not None, "an awake KV cache holds its storage"
                module.asleep[tag] = Storage(cache.storage.spec, cache.storage.blocks)
                cache.storage = None
            case "weights":
                module.loaded = replace(model, core=replace(decoder, loaded=None, copy=None))
                module.asleep[tag] = Weights(decoder.copy)
                # Resumed from the files, the weights may no longer be those the cached rows hold.
                if decoder.copy is None and "kv_cache" not in module.asleep and not flush():
                    raise RuntimeError("SGLang kept requests while releasing the weights")
            case _:
                assert_never(tag)


def resume(module: Module, tags: Collection[str] | None) -> None:
    """Restore the memory of `tags`, or of every tag when none are named."""
    for tag in TAGS:
        if tags and tag not in tags:
            continue
        model, decoder, cache = served(module)
        released = module.asleep.get(tag)
        match released:
            case Weights(copy):
                checkpoint = decoder.checkpoint.mapped() if copy is None else copy
                source = type(decoder.model).from_checkpoint(checkpoint, **decoder.options)
                loaded = source.to_device(decoder.device)
                module.loaded = replace(model, core=replace(decoder, loaded=loaded, copy=copy))
            case Storage(spec, blocks):
                cache.storage = engine.decoder.Cache(spec, decoder.device, blocks)
            case None:
                continue
            case _:
                assert_never(released)
        del module.asleep[tag]
