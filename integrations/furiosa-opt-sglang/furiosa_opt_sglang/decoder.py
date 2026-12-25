"""A decoder the engine loaded onto a physical placement, and the rows and blocks its calls take.

- `Decoder.load` loads a checkpoint's weights for a stateless `engine.Decoder`, whose calls return
  each kept row's greedy token for a causal model, hidden values for a base model or label scores
  for a sequence classifier.
- A served decoder caches every layer in one paged group of full-history attention, which SGLang's
  token pool pages as one pool.
- A decoder keeps its stateless `model` and where its checkpoint is (`Location`): SGLang's memory
  saver drops `weights` to free device memory while keeping `model`, and `loaded` brings the
  weights back via `model.load`. With a backup, the decoder loads a copy of the checkpoint's
  tensors in host memory and keeps it, so the weights come back as the server loaded them whatever
  happens to the files.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

import furiosa_opt_engine as engine
from furiosa_opt_engine.placement import PE_COUNT
from furiosa_opt_engine.speculative import cache_blocks_for_memory

if TYPE_CHECKING:
    from pydantic import JsonValue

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
    """A stateless decoder executable and its loaded weights, where its checkpoint is, the device
    it runs on, the vocabulary its token IDs index, and the block format and layers of its paged
    cache group."""

    model: engine.Decoder
    # None while SGLang's memory saver released the weights.
    weights: engine.Weights | None
    # With a backup, the checkpoint read into host memory that the weights last loaded from; None
    # without one, and while the released weights hold it.
    copy: engine.Checkpoint | None
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    pool: engine.decoder.Pool
    layers: range
    media: engine.Encoder | None = None
    media_weights: engine.Weights | None = None

    @classmethod
    def load(
        cls,
        model: engine.Decoder,
        checkpoint: Location,
        device: engine.Device,
        vocabulary: int,
        *,
        backup: bool = False,
        media: bool = False,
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
        mapped = checkpoint.mapped()
        copy = mapped.read() if backup else None
        source = mapped if copy is None else copy
        weights = model.load(source, device)
        media_pair = encoder(source, device, chips=model.chips) if media else None
        media_enc, media_weights = media_pair if media_pair is not None else (None, None)
        return cls(
            model,
            weights,
            copy,
            checkpoint,
            device,
            vocabulary,
            pool,
            group.layers,
            media_enc,
            media_weights,
        )

    def loaded(self, checkpoint: engine.Checkpoint) -> Decoder:
        """This decoder with the weights of `checkpoint` loaded onto its device: the line of its
        first load, whose cache format it keeps."""
        media_weights = self.media.load(checkpoint, self.device) if self.media is not None else None
        return replace(
            self,
            weights=self.model.load(checkpoint, self.device),
            media_weights=media_weights,
        )

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.rows

    @property
    def num_labels(self) -> int | None:
        """The score labels of the loaded weights' sequence score head, or None without one."""
        if self.weights is None:
            raise RuntimeError(RELEASED)
        return self.model.num_labels(self.weights)

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        return cache_blocks_for_memory(
            memory, *(decoder.model.cache for decoder in (self, *others))
        )


def encoder(
    checkpoint: engine.Checkpoint, device: engine.Device, *, chips: int = 1
) -> tuple[engine.Encoder, engine.Weights] | None:
    """The checkpoint's media encoder and weights, or None when its architecture has none."""
    try:
        media = engine.Encoder(checkpoint, chips=chips)
    except NotImplementedError as error:
        if "holds no media encoder" in str(error):
            return None
        raise
    return media, media.load(checkpoint, device)
