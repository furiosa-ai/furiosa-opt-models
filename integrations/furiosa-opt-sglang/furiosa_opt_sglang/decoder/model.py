"""A decoder over one paged group of full-history attention, which SGLang's token pool pages as one
pool. Its weights are `Active` on the device, or asleep: `Staged` in host memory under
`--enable-weights-cpu-backup` and `Stored` in the checkpoint's files otherwise."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeAlias, TypeVar

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.cache import RELEASED

if TYPE_CHECKING:
    from furiosa_opt_sglang.checkpoint import Location
    from furiosa_opt_sglang.decoder.config import Options

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]


@dataclass(frozen=True, slots=True)
class Stored:
    """Weights in the checkpoint's files alone."""


@dataclass(frozen=True, slots=True)
class Staged:
    """Weights that host memory keeps, whatever later happens to the files."""

    model: Root[engine.host.Dram]


@dataclass(frozen=True, slots=True)
class Active:
    """Weights on the device, and the state that sleeping leaves them in."""

    model: Root[engine.device.Dram]
    beneath: Stored | Staged


@dataclass(frozen=True, slots=True)
class Decoder:
    """The engine root on a checkpoint's files, where its weights are, the options and checkpoint
    it opens from, the device it runs on, the vocabulary its token IDs index, and the spec of its
    one paged cache."""

    model: Root[engine.host.Storage]
    weights: Stored | Staged | Active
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
                weights = Staged(model.to_host()) if staged else Stored()
                decoder = cls(model, weights, options, checkpoint, device, vocabulary, cache)
                return decoder.wake() if staged else decoder.reload(model)
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention cache")

    def reopen(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.open(), **self.options)

    @property
    def beneath(self) -> Stored | Staged:
        """Where the weights are once they leave the device."""
        return self.weights.beneath if isinstance(self.weights, Active) else self.weights

    def sleep(self) -> Decoder:
        """This decoder without weights on the device; those host memory keeps stay."""
        return replace(self, weights=self.beneath)

    def wake(self) -> Decoder:
        """This decoder with the weights host memory keeps, else its files', on the device."""
        match self.weights:
            case Stored():
                return self.reload(self.reopen())
            case Staged(model) as staged:
                return replace(self, weights=Active(model.to_device(self.device), staged))
            case Active():
                return self

    def reload(self, source: Root[engine.host.Storage]) -> Decoder:
        """This decoder with the weights of `source` on the device, by way of host memory where it
        keeps weights there. The caller drops an active one first, whose memory the load takes."""
        match self.beneath:
            case Staged():
                return replace(self, weights=Staged(source.to_host())).wake()
            case Stored() as stored:
                return replace(self, weights=Active(source.to_device(self.device), stored))

    @property
    def active(self) -> Root[engine.device.Dram]:
        """The root on the device, which a decoder without weights there refuses."""
        if not isinstance(self.weights, Active):
            raise RuntimeError(RELEASED)
        return self.weights.model

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.spec.rows

    @property
    def num_labels(self) -> int | None:
        """The labels a sequence classifier scores each kept row on, or None for another root."""
        return self.model.spec.num_labels

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        specs = [decoder.cache for decoder in (self, *others)]
        fits = memory // sum(spec.total_entry_bytes for spec in specs)
        return min(fits, *(spec.capacity for spec in specs))
