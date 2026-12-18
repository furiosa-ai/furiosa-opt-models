"""A decoder the engine loaded onto the chips of vLLM's local ranks, and the rows its calls take.

- `Decoder.load` selects the stateless engine decoder as its causal model, whose calls return each
  kept row's greedy token, or as its base model, whose calls return the kept rows' hidden values,
  when vLLM pools the hidden rows of a causal model, then loads its weights onto the device.
- Sleep mode drops the weights to free device memory while keeping the stateless decoder, and
  waking or reloading calls `model.load` to bring weights back.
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
from furiosa_opt_engine.frontend import prefer_logits
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.admission import Refused, decoder_options

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from furiosa_opt_vllm.checkpoint import Location

# Every PE of an RNGD chip.
PES: Final = range(8)

RELEASED: Final = "no weights are on the device: wake them up, or reload them after a failed reload"


@dataclass(frozen=True, slots=True)
class Decoder:
    """A stateless decoder, its loaded weights, where its checkpoint is, the device it runs on and
    the vocabulary its token IDs index."""

    model: engine.Decoder
    # None while sleep mode, or a reload that failed, left the weights off the device.
    weights: engine.Weights | None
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
        located = checkpoint.located(settings, config.load_config.download_dir)
        mapped = located.mapped()
        model = (
            prefer_logits(mapped, **decoder_options(config))
            if settings.runner_type == "generate"
            else engine.Decoder(mapped, **decoder_options(config))
        )
        match model.output:
            case (
                engine.decoder.Output.TOKENS
                | engine.decoder.Output.LOGITS
                | engine.decoder.Output.HIDDEN
            ):
                pass
            case _:
                raise NotImplementedError(f"{model.architecture} is no served decoder")
        if settings.max_model_len > model.window:
            raise Refused("max_model_len", f"requires max_model_len at most {model.window}")
        tensor = config.parallel_config.tensor_parallel_size
        chips = [current_platform.device_id_to_physical_device_id(rank) for rank in range(tensor)]
        device = engine.Device(engine.Placement(chips, PES))
        copy = mapped.read() if settings.enable_sleep_mode else None
        weights = model.load(mapped if copy is None else copy, device)
        return cls(model, weights, copy, located, device, settings.get_vocab_size())

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.rows
