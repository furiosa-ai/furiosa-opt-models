"""A decoder the engine loaded onto a physical placement, and the rows and blocks its calls take.

- `Decoder.load` loads a `Storage` `engine.Decoder` into `Hbm`, whose calls return each kept row's
  greedy token for a causal model, hidden values for a base model or label scores for a sequence
  classifier.
- A served decoder caches every layer in one paged group of full-history attention, which SGLang's
  token pool pages as one pool.
- A decoder keeps its `Storage` `model`, its load `options` and where its checkpoint is
  (`Location`): SGLang's memory saver drops `loaded` to free device memory while keeping `model`,
  and resuming or reloading opens a `Storage` decoder on the source checkpoint and loads it with
  `to_hbm`. With a backup, the decoder loads a copy of the checkpoint's tensors in host memory and
  keeps it, so the weights come back as the server loaded them whatever happens to the files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import furiosa_opt_engine as engine
from furiosa_opt_engine.placement import PE_COUNT
from furiosa_opt_engine.speculative import cache_blocks_for_memory

if TYPE_CHECKING:
    from pydantic import JsonValue

    from furiosa_opt_sglang.load import Options

# Every PE of an RNGD chip.
PES: Final = range(PE_COUNT)

RELEASED: Final = "SGLang's memory saver released the device memory this call reads: resume it"


@dataclass(frozen=True, slots=True)
class Location:
    """A checkpoint's local directory and the config it loads under, which every map of it keeps,
    as SGLang keeps the config it resolved at startup; None is the directory's own."""

    directory: str
    config: dict[str, JsonValue] | None

    def mapped(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now."""
        return engine.Checkpoint(self.directory, config=self.config)


@dataclass(frozen=True, slots=True)
class Decoder:
    """A `Storage` decoder, its `Hbm` decoder while loaded, its load options, where its checkpoint
    is, the device it runs on, the vocabulary its token IDs index, and the block format and layers
    of its paged cache group."""

    model: engine.Decoder[engine.Storage]
    # None while SGLang's memory saver released the weights.
    loaded: engine.Decoder[engine.Hbm] | None
    options: Options
    # With a backup, the checkpoint read into host memory that the weights last loaded from; None
    # without one, and while the released weights hold it.
    copy: engine.Checkpoint | None
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    pool: engine.decoder.Pool
    layers: range

    @classmethod
    def load(
        cls,
        model: engine.Decoder[engine.Storage],
        checkpoint: Location,
        device: engine.Device,
        vocabulary: int,
        *,
        options: Options | None = None,
        backup: bool = False,
    ) -> Decoder:
        """`checkpoint` loaded for `model` onto `device`, whose token IDs lie below `vocabulary`;
        with `backup`, loaded from a copy of its tensors in host memory, which the decoder keeps.
        Refuses an unsupported output or a cache that is not one paged full-history group."""
        match model:
            case engine.Decoder(
                output=engine.decoder.Output.TOKENS
                | engine.decoder.Output.HIDDEN
                | engine.decoder.Output.SCORES
            ):
                pass
            case _:
                raise NotImplementedError(f"{model.architecture} is no served decoder")
        match model.cache.groups:
            case [engine.decoder.Group(kind=engine.decoder.Kind.Paged(), window=None) as group]:
                pool = model.cache.pools[group.pool]
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention group")
        resolved: Options = {} if options is None else options
        copy = checkpoint.mapped().read() if backup else None
        source = model if copy is None else engine.Decoder.open(copy, **resolved)
        loaded = source.to_hbm(device)
        return cls(
            model, loaded, resolved, copy, checkpoint, device, vocabulary, pool, group.layers
        )

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.rows

    @property
    def num_labels(self) -> int | None:
        """The score labels of the loaded weights' sequence score head, or None without one."""
        if self.loaded is None:
            raise RuntimeError(RELEASED)
        return self.loaded.num_labels

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        return cache_blocks_for_memory(
            memory, *(decoder.model.cache for decoder in (self, *others))
        )
