"""A decoder the engine loaded onto a scheduler's chips, and the rows and blocks its calls take.

- `Decoder.load` loads a checkpoint's weights for a stateless `engine.Decoder`, whose calls return
  each kept row's greedy token for a causal model or hidden values for a base model.
- A served decoder caches each layer in its native paged group; the groups share a token block
  size, which SGLang's token pool uses for their block IDs.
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

if TYPE_CHECKING:
    from pydantic import JsonValue

# Every PE of an RNGD chip.
PES: Final = range(8)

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
    cache groups."""

    model: engine.Decoder
    # None while SGLang's memory saver released the weights.
    weights: engine.Weights | None
    # With a backup, the checkpoint read into host memory that the weights last loaded from; None
    # without one, and while the released weights hold it.
    copy: engine.Checkpoint | None
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    cache_spec: engine.decoder.CacheSpec

    @classmethod
    def load(
        cls,
        model: engine.Decoder,
        checkpoint: Location,
        device: engine.Device,
        vocabulary: int,
        *,
        backup: bool = False,
    ) -> Decoder:
        """`checkpoint` loaded for `model` onto `device`, whose token IDs lie below `vocabulary`;
        with `backup`, loaded from a copy of its tensors in host memory, which the decoder keeps.
        Refuses a decoder whose calls return scores, has non-paged state, or whose groups use
        different token block sizes."""
        match model:
            case engine.Decoder(output=engine.decoder.Output.TOKENS | engine.decoder.Output.HIDDEN):
                pass
            case _:
                raise NotImplementedError(f"{model.architecture} is no served decoder")
        spec = model.cache
        if not spec.groups or any(
            not isinstance(group.kind, engine.decoder.Kind.Paged) for group in spec.groups
        ):
            raise NotImplementedError("the plugin pages only attention groups")
        blocks = {spec.pools[group.pool].block for group in spec.groups}
        if len(blocks) != 1:
            raise NotImplementedError("the plugin pages groups with one common token block size")
        mapped = checkpoint.mapped()
        copy = mapped.read() if backup else None
        weights = model.load(mapped if copy is None else copy, device)
        return cls(model, weights, copy, checkpoint, device, vocabulary, spec)

    def loaded(self, checkpoint: engine.Checkpoint) -> Decoder:
        """This decoder with the weights of `checkpoint` loaded onto its device: the line of its
        first load, whose cache format it keeps."""
        return replace(self, weights=self.model.load(checkpoint, self.device))

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.rows

    @property
    def pool(self) -> engine.decoder.Pool:
        """A group's common token page size, retained for framework allocators."""
        group = self.cache_spec.groups[0]
        return self.cache_spec.pools[group.pool]

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        decoders = (self, *others)
        page = sum(
            decoder.cache_spec.pools[group.pool].bytes * len(group.layers)
            for decoder in decoders
            for group in decoder.cache_spec.groups
        )
        maximum = min(
            2**31 // decoder.cache_spec.pools[group.pool].bytes
            for decoder in decoders
            for group in decoder.cache_spec.groups
        )
        return min(max(0, memory) // page, maximum)
