"""A decoder's weights, in every memory that holds them while the server sleeps, wakes and reloads.

`Decoder` holds an engine root in each memory its weights are in: `host.Storage` always, to reopen
and to read limits from; `host.Dram` under sleep mode, from which level 1 wakes whatever later
happens to the files; and `device.Dram` while awake.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from vllm.platforms import current_platform

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder import options

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from furiosa_opt_vllm.checkpoint import Location
    from furiosa_opt_vllm.decoder.options import Options, Root

# The device memory vLLM's sleep mode releases, by the tag vLLM names it with.
Tag: TypeAlias = Literal["weights", "kv_cache"]

RELEASED: Final = "no weights are on the device: wake them up, or reload them after a failed reload"


@dataclass(frozen=True, slots=True)
class Decoder:
    """An engine root in each memory that holds its weights, the options and checkpoint it opens
    from, the device it runs on and the vocabulary its token IDs index."""

    model: Root[engine.host.Storage]
    # None while sleep mode, or a reload that failed, left the weights off the device.
    loaded: Root[engine.device.Dram] | None
    # Under sleep mode, the weights last loaded; None without it, and once level 2 drops them.
    staged: Root[engine.host.Dram] | None
    options: Options
    checkpoint: Location
    device: engine.Device
    vocabulary: int

    @classmethod
    def load(cls, config: VllmConfig) -> Decoder:
        """The checkpoint of `config` on the chips vLLM assigns its local ranks, every PE of each,
        with the options the platform checked at startup. Refuses a resolved `max_model_len` past
        the decoder's window."""
        settings = config.model_config
        loads = options.options(config)
        location = checkpoint.locate(settings, config.load_config.download_dir)
        model = options.root(location.open(), loads)
        window = model.spec.window
        if settings.max_model_len > window:
            raise Refused("max_model_len", f"requires max_model_len at most {window}")
        ranks = range(config.parallel_config.tensor_parallel_size)
        chips = [current_platform.device_id_to_physical_device_id(rank) for rank in ranks]
        device = engine.Device(engine.Placement(chips, range(engine.Placement.PE_COUNT)))
        decoder = cls(model, None, None, loads, location, device, settings.get_vocab_size())
        return decoder.load_weights(model, staged=settings.enable_sleep_mode)

    def reopen(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.open(), **self.options)

    def load_weights(self, source: Root[engine.host.Storage], *, staged: bool) -> Decoder:
        """This decoder awake with the weights of `source`, by way of host memory that keeps them
        if `staged`."""
        if not staged:
            return replace(self, loaded=source.to_device(self.device), staged=None)
        host = source.to_host()
        return replace(self, loaded=host.to_device(self.device), staged=host)

    def release(self, *, keep: bool) -> Decoder:
        """This decoder without weights on the device, and without its staged ones unless `keep`."""
        return replace(self, loaded=None, staged=self.staged if keep else None)

    def wake(self) -> Decoder:
        """This decoder awake with its staged weights, or its files' when it keeps none."""
        if self.staged is None:
            return self.load_weights(self.reopen(), staged=True)
        return replace(self, loaded=self.staged.to_device(self.device))
