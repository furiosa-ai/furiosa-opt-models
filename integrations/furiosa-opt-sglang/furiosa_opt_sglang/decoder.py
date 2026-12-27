"""A decoder the engine loaded onto a physical placement, and the rows and blocks its calls take.

- `Decoder.load` loads a stored engine root onto a device: a call of `engine.CausalLM` returns each
  kept row's greedy token, one of `engine.Decoder` its hidden values and one of `engine.Classifier`
  its label scores.
- A served decoder caches every layer in one paged group of full-history attention, which SGLang's
  token pool pages as one pool.
- A decoder keeps its stored `model`, its load `options` and where its checkpoint is (`Location`):
  SGLang's memory saver drops `loaded` to free device memory while keeping `model`, and resuming or
  reloading selects the same root from the source checkpoint and loads it with `to_device`. With a
  backup, the decoder loads a copy of the checkpoint's tensors in host memory and keeps it, so the
  weights come back as the server loaded them whatever happens to the files.
- An engine root does not hold its device, so a decoder keeps the `device` its calls take.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias

import numpy as np

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pydantic import JsonValue

    from furiosa_opt_sglang.load import Options

    Stored: TypeAlias = (
        engine.CausalLM[engine.host.Storage]
        | engine.Decoder[engine.host.Storage]
        | engine.Classifier[engine.host.Storage]
    )
    Loaded: TypeAlias = (
        engine.CausalLM[engine.device.Dram]
        | engine.Decoder[engine.device.Dram]
        | engine.Classifier[engine.device.Dram]
    )

# Every PE of an RNGD chip.
PES: Final = range(engine.Placement.PE_COUNT)

RELEASED: Final = "SGLang's memory saver released the device memory this call reads: resume it"


@dataclass(frozen=True, slots=True)
class Location:
    """A checkpoint's local directory and the config it loads under, which every map of it keeps,
    as SGLang keeps the config it resolved at startup; None is the directory's own."""

    directory: str
    config: dict[str, JsonValue] | None

    def mapped(self) -> engine.Checkpoint:
        """The checkpoint's tensors, mapped from its files as they are now."""
        checkpoint = engine.Checkpoint.from_dir(self.directory)
        if self.config is None:
            return checkpoint
        return engine.Checkpoint(self.config, checkpoint.tensors)


def admit(ids: Sequence[int], vocabulary: int) -> None:
    """Refuse token IDs outside `vocabulary`: the engine never reads an ID, and one past its table
    reads other device memory."""
    if any(not 0 <= id < vocabulary for id in ids):
        raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")


def upload(
    ids: Sequence[int], vocabulary: int, device: engine.Device
) -> engine.Tensor[engine.device.Dram]:
    """The token operand of a call on `device`, after admitting its IDs."""
    admit(ids, vocabulary)
    return engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)


def gather(
    tokens: Sequence[engine.Tensor[engine.device.Dram]], device: engine.Device
) -> engine.Tensor[engine.device.Dram]:
    """The token operand of a call whose rows are `tokens`, one token each, already on `device`."""
    if len(tokens) == 1:
        return tokens[0]
    joined = engine.Tensor.from_buffer(
        engine.DramBuffer(device, len(tokens) * np.int32().itemsize), [len(tokens)], "int32"
    )
    _ = device.copy(
        [(token.buffer, joined[row : row + 1].buffer) for row, token in enumerate(tokens)]
    )
    return joined


def budget(device: engine.Device, utilization: float) -> int:
    """Bytes a chip of `device` has left for caches while the share of its memory past `utilization`
    stays free."""
    if not 0.0 <= utilization <= 1.0:
        raise ValueError(f"memory utilization must be in 0..1, not {utilization!r}")
    headroom = device.capacity - int(device.capacity * utilization)
    return max(0, device.available - headroom)


@dataclass(frozen=True, slots=True)
class Decoder:
    """A stored engine root, the same root on the device while loaded, its load options, where its
    checkpoint is, the device it runs on, the vocabulary its token IDs index, and the block format
    and layers of its paged cache group."""

    model: Stored
    # None while SGLang's memory saver released the weights.
    loaded: Loaded | None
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
        model: Stored,
        checkpoint: Location,
        device: engine.Device,
        vocabulary: int,
        *,
        options: Options | None = None,
        backup: bool = False,
    ) -> Decoder:
        """`checkpoint` loaded for `model` onto `device`, whose token IDs lie below `vocabulary`;
        with `backup`, loaded from a copy of its tensors in host memory, which the decoder keeps.
        Refuses a cache that is not one paged full-history group."""
        cache = model.spec.limits.cache
        match cache.groups:
            case [
                engine.decoder.Group(
                    kind=engine.decoder.Kind.Paged(), window=engine.decoder.Window.Full()
                ) as group
            ]:
                pool = cache.pools[group.pool]
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention group")
        resolved: Options = {} if options is None else options
        copy = checkpoint.mapped().read() if backup else None
        source = model if copy is None else type(model).from_checkpoint(copy, **resolved)
        loaded = source.to_device(device)
        return cls(
            model, loaded, resolved, copy, checkpoint, device, vocabulary, pool, group.layers
        )

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.spec.limits.rows

    @property
    def num_labels(self) -> int | None:
        """The labels a sequence classifier scores each kept row on, or None for another root."""
        return self.model.num_labels if isinstance(self.model, engine.Classifier) else None

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        specs = [decoder.model.spec.limits.cache for decoder in (self, *others)]
        fits = memory // sum(spec.block_bytes for spec in specs)
        return min(fits, *(spec.capacity for spec in specs))
