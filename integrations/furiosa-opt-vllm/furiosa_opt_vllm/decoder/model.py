"""The decoder a server runs: an engine root, and where its weights lie.

They lie in the checkpoint's files, and may be `staged` in host memory, from which level 1 of sleep
mode wakes, and `placed` on the device.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vllm.platforms import current_platform

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.decoder.config import options, root

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from furiosa_opt_vllm.checkpoint import Location
    from furiosa_opt_vllm.decoder.config import Options, Root


@dataclass(frozen=True, slots=True)
class Decoder:
    """An engine root on its checkpoint's files, the options and checkpoint it opens from, the
    device it runs on, the vocabulary its token IDs index, and its weights off the files."""

    model: Root[engine.host.Storage]
    # Whether a load keeps the weights in host memory too, as sleep mode wakes from there.
    stages: bool
    options: Options
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    # The weights last loaded, in host memory, whatever later happens to the files.
    staged: Root[engine.host.Dram] | None = None
    placed: Root[engine.device.Dram] | None = None

    @classmethod
    def load(cls, config: VllmConfig) -> Decoder:
        """The checkpoint of `config` on the chips vLLM assigns its local ranks, every PE of each,
        with the options the platform checked at startup. Refuses a resolved `max_model_len` past
        the decoder's window."""
        settings = config.model_config
        loads = options(config)
        location = Source.of(settings, config.load_config.download_dir).fetch()
        model = root(location.open(), loads)
        window = model.spec.window
        if settings.max_model_len > window:
            raise Refused("max_model_len", f"requires max_model_len at most {window}")
        ranks = range(config.parallel_config.tensor_parallel_size)
        chips = [current_platform.device_id_to_physical_device_id(rank) for rank in ranks]
        return cls(
            model,
            settings.enable_sleep_mode,
            loads,
            location,
            engine.Device(engine.Placement(chips, range(engine.Placement.PE_COUNT))),
            settings.get_vocab_size(),
        ).reload(model)

    @property
    def active(self) -> Root[engine.device.Dram]:
        """The root on the device, which runs calls."""
        if self.placed is None:
            raise RuntimeError(
                "no weights are on the device: wake them up, or reload them after a failed reload"
            )
        return self.placed

    def sleep(self, *, keep: bool) -> Decoder:
        """This decoder without weights on the device, and with its staged ones only if `keep`."""
        return replace(self, staged=self.staged if keep else None, placed=None)

    def wake(self) -> Decoder:
        """This decoder awake with its staged weights, or its files' when it keeps none."""
        if self.placed is not None:
            return self
        if self.staged is None:
            return self.reload(self.reopen())
        return replace(self, placed=self.staged.to_device(self.device))

    def reopen(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.open(), **self.options)

    def reload(self, source: Root[engine.host.Storage]) -> Decoder:
        """This decoder awake with the weights of `source`. The device must have room for them, so
        a served decoder sleeps first."""
        staged = source.to_host() if self.stages else None
        return replace(self, staged=staged, placed=(staged or source).to_device(self.device))
