"""A decoder the engine loaded onto the chips of vLLM's local ranks, and the rows its calls take.

- `Decoder.load` opens the engine decoder in `Storage` as its causal model, whose calls return each
  kept row's greedy token, as its base model, whose calls return the kept rows' hidden values, when
  vLLM pools the hidden rows of a causal model, or as its sequence classifier, whose calls return
  the kept rows' label scores, then loads it into `Hbm` on the device.
- Sleep mode drops the `Hbm` decoder to free device memory while keeping the `Storage` decoder and
  its options, and waking or reloading opens a `Storage` decoder on the source checkpoint and loads
  it with `to_hbm`.
- Under sleep mode the decoder loads a copy of the checkpoint's tensors in host memory and keeps
  it, so level 1 wakes to the weights it loaded whatever later happens to the files.
- Under `VLLM_BATCH_INVARIANT=1` the decoder is batch invariant, and so is every reload: a row's
  values keep their bits whatever other rows share its calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final

from vllm.platforms import current_platform

import furiosa_opt_engine as engine
from furiosa_opt_engine.placement import PE_COUNT
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.admission import DecoderOptions, Refused, decoder_options

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from furiosa_opt_vllm.checkpoint import Location

# Every PE of an RNGD chip.
PES: Final = range(PE_COUNT)

RELEASED: Final = "no weights are on the device: wake them up, or reload them after a failed reload"


@dataclass(frozen=True, slots=True)
class Decoder:
    """A `Storage` decoder, its `Hbm` decoder while loaded, its load options, where its checkpoint
    is, the device it runs on and the vocabulary its token IDs index."""

    model: engine.Decoder[engine.Storage]
    # None while sleep mode, or a reload that failed, left the weights off the device.
    loaded: engine.Decoder[engine.Hbm] | None
    options: DecoderOptions
    # Under sleep mode, the checkpoint read into host memory that the weights last loaded from;
    # None without sleep mode, and while sleep mode holds it for the released weights.
    copy: engine.Checkpoint | None
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    # A call allocates its buffers as it runs, from the memory the cache leaves free.
    workspace: ClassVar[int] = 0

    @classmethod
    def load(cls, config: VllmConfig) -> Decoder:
        """The checkpoint of `config` on the chips vLLM assigns its local ranks, every PE of each,
        with the options the platform checked at startup; under sleep mode, loaded from its copy.
        Refuses a resolved `max_model_len` past the decoder's window."""
        settings = config.model_config
        options = decoder_options(config)
        located = checkpoint.located(settings, config.load_config.download_dir)
        mapped = located.mapped()
        model = engine.Decoder.open(mapped, **options)
        if settings.max_model_len > model.window:
            raise Refused("max_model_len", f"requires max_model_len at most {model.window}")
        tensor = config.parallel_config.tensor_parallel_size
        chips = [current_platform.device_id_to_physical_device_id(rank) for rank in range(tensor)]
        device = engine.Device(engine.Placement(chips, PES))
        copy = mapped.read() if settings.enable_sleep_mode else None
        source = model if copy is None else engine.Decoder.open(copy, **options)
        loaded = source.to_hbm(device)
        return cls(model, loaded, options, copy, located, device, settings.get_vocab_size())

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
