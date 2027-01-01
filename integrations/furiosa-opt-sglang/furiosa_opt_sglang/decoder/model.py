"""A decoder over one paged group of full-history attention, which SGLang's token pool pages as one
pool. Its weights are `placed` on the device, or asleep: `staged` in host memory under
`--enable-weights-cpu-backup` and in the checkpoint's files alone otherwise."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeAlias, TypeVar

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.cache import RELEASED

if TYPE_CHECKING:
    from furiosa_opt_sglang.checkpoint import Source
    from furiosa_opt_sglang.decoder.config import Options

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]


@dataclass(frozen=True, slots=True)
class Decoder:
    """The engine root on a checkpoint's files, the options and source it opens from, the
    device it runs on, the vocabulary its token IDs index, the specs of its one paged cache and of
    the recurrent ones after it, and its weights off the files."""

    model: Root[engine.host.Storage]
    options: Options
    source: Source
    device: engine.Device
    vocabulary: int
    cache: engine.decoder.cache.Spec.Paged
    recurrent: tuple[engine.decoder.cache.Spec.Recurrent, ...] = ()
    # The weights host memory keeps, whatever later happens to the files.
    staged: Root[engine.host.Dram] | None = None
    placed: Root[engine.device.Dram] | None = None

    @classmethod
    def load(
        cls,
        model: Root[engine.host.Storage],
        source: Source,
        device: engine.Device,
        vocabulary: int,
        *,
        options: Options,
        staged: bool = False,
    ) -> Decoder:
        """`source` loaded for `model` onto `device`, whose token IDs lie below `vocabulary`;
        by way of host memory that keeps the weights if `staged`. `options` are those `model` was
        opened with, which waking and a reload open it again with. Refuses caches other than one
        paged full-history one, then recurrent ones."""
        match model.spec.cache:
            case [
                engine.decoder.cache.Spec.Paged(window=engine.decoder.cache.Window.Full()) as cache,
                *others,
            ] if all(isinstance(spec, engine.decoder.cache.Spec.Recurrent) for spec in others):
                host = model.to_host() if staged else None
                decoder = cls(
                    model, options, source, device, vocabulary, cache, tuple(others), host
                )
                return decoder.wake() if staged else decoder.reload(model)
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention cache")

    @property
    def active(self) -> Root[engine.device.Dram]:
        """The root on the device, which a decoder without weights there refuses."""
        if self.placed is None:
            raise RuntimeError(RELEASED)
        return self.placed

    def sleep(self) -> Decoder:
        """This decoder without weights on the device; those host memory keeps stay."""
        return replace(self, placed=None)

    def wake(self) -> Decoder:
        """This decoder with the weights host memory keeps, else its files', on the device."""
        if self.placed is not None:
            return self
        if self.staged is None:
            return self.reload(self.reopen())
        return replace(self, placed=self.staged.to_device(self.device))

    def reload(self, source: Root[engine.host.Storage]) -> Decoder:
        """This decoder with the weights of `source` on the device, by way of host memory where it
        keeps weights there. The caller drops an active one first, whose memory the load takes."""
        staged = None if self.staged is None else source.to_host()
        return replace(self, staged=staged, placed=(staged or source).to_device(self.device))

    def reopen(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.source.open(), **self.options)

    @property
    def state_bytes(self) -> int:
        """Bytes per chip that one entry of every recurrent cache takes together."""
        return sum(spec.total_entry_bytes for spec in self.recurrent)

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        specs = [decoder.cache for decoder in (self, *others)]
        fits = memory // sum(spec.total_entry_bytes for spec in specs)
        return min(fits, *(spec.capacity for spec in specs))

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.spec.rows

    @property
    def num_labels(self) -> int | None:
        """The labels a sequence classifier scores each kept row on, or None for another root."""
        return self.model.spec.num_labels
