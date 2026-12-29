"""A decoder's weights, in every memory that holds them while the server sleeps, wakes and reloads.

- `Decoder` holds an engine root in each memory its weights are in: `host.Storage` always, to reopen
  and to read limits from; `host.Dram` under `--enable-weights-cpu-backup`, from which the decoder
  wakes whatever later happens to the files; and `device.Dram` while awake.
- A served decoder caches every layer in one paged group of full-history attention, which SGLang's
  token pool pages as one pool.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from furiosa_opt_sglang.checkpoint import Location
    from furiosa_opt_sglang.decoder.options import Options

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]

RELEASED: Final = (
    "the device memory this call reads is released: resume it, or reload the weights after a "
    "failed reload"
)


@dataclass(frozen=True, slots=True)
class Decoder:
    """An engine root in each memory that holds its weights, the options and checkpoint it opens
    from, the device it runs on, the vocabulary its token IDs index, and the spec of its one paged
    cache."""

    model: Root[engine.host.Storage]
    # None while the memory saver, or a reload that failed, left the weights off the device.
    loaded: Root[engine.device.Dram] | None
    # The weights last loaded, when the server keeps them in host memory; None otherwise.
    staged: Root[engine.host.Dram] | None
    options: Options
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    cache: engine.decoder.cache.Spec.Paged

    @classmethod
    def load(
        cls,
        model: Root[engine.host.Storage],
        checkpoint: Location,
        device: engine.Device,
        vocabulary: int,
        *,
        options: Options,
        staged: bool = False,
    ) -> Decoder:
        """`checkpoint` loaded for `model` onto `device`, whose token IDs lie below `vocabulary`;
        by way of host memory that keeps the weights if `staged`. `options` are those `model` was
        opened with, which waking and a reload open it again with. Refuses caches other than one
        paged full-history one."""
        match model.spec.cache:
            case [
                engine.decoder.cache.Spec.Paged(window=engine.decoder.cache.Window.Full()) as cache
            ]:
                pass
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention cache")
        released = cls(model, None, None, options, checkpoint, device, vocabulary, cache)
        return released.placed(model, staged=staged)

    def reopened(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.mapped(), **self.options)

    def placed(self, source: Root[engine.host.Storage], *, staged: bool) -> Decoder:
        """This decoder awake with the weights of `source`, by way of host memory that keeps them
        if `staged`."""
        if not staged:
            return replace(self, loaded=source.to_device(self.device), staged=None)
        host = source.to_host()
        return replace(self, loaded=host.to_device(self.device), staged=host)

    def released(self) -> Decoder:
        """This decoder without weights on the device; its staged ones stay."""
        return replace(self, loaded=None)

    def woken(self) -> Decoder:
        """This decoder awake with its staged weights, or its files' when it keeps none."""
        if self.staged is None:
            return self.placed(self.reopened(), staged=False)
        return replace(self, loaded=self.staged.to_device(self.device))

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.spec.rows

    @property
    def num_labels(self) -> int | None:
        """The labels a sequence classifier scores each kept row on, or None for another root."""
        return self.model.spec.num_labels if isinstance(self.model, engine.Classifier) else None

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        specs = [decoder.cache for decoder in (self, *others)]
        fits = memory // sum(spec.total_entry_bytes for spec in specs)
        return min(fits, *(spec.capacity for spec in specs))
