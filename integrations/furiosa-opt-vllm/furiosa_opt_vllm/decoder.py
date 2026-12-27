"""A decoder the engine loaded onto the chips of vLLM's local ranks, and the rows its calls take.

- `Decoder.load` opens the engine root that serves the checkpoint in `host.Storage`: its causal
  model, whose calls return each kept row's greedy token; its base model, whose calls return the
  kept rows' hidden values, when vLLM pools the hidden rows of a causal model; or its sequence
  classifier, whose calls return the kept rows' label scores. It then loads that root into the
  memory of the device, which every call and copy takes, so the decoder keeps the device open.
- Sleep mode drops the loaded root to free device memory while keeping the `host.Storage` root and
  its options, and waking or reloading opens a root of the same class on the source checkpoint and
  loads it with `to_device`.
- Under sleep mode the decoder loads a copy of the checkpoint's tensors in host memory and keeps
  it, so level 1 wakes to the weights it loaded whatever later happens to the files.
- Under `VLLM_BATCH_INVARIANT=1` the decoder is batch invariant, and so is every reload: a row's
  values keep their bits whatever other rows share its calls.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Final, TypeAlias, TypeVar

from vllm.platforms import current_platform

import furiosa_opt_models as engine
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.admission import DecoderOptions, Refused, decoder_options

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from furiosa_opt_vllm.checkpoint import Location

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]

# Every PE of an RNGD chip.
PES: Final = range(engine.Placement.PE_COUNT)

RELEASED: Final = "no weights are on the device: wake them up, or reload them after a failed reload"


def root(checkpoint: engine.Checkpoint, options: DecoderOptions) -> Root[engine.host.Storage]:
    """The engine root that serves `checkpoint` under `options`, reading no weight; a checkpoint
    none serves is refused with the first root's reason."""
    refusal: NotImplementedError | None = None
    for candidate in (engine.CausalLM, engine.Decoder, engine.Classifier):
        try:
            return candidate.from_checkpoint(checkpoint, **options)
        except NotImplementedError as error:
            refusal = refusal or error
    assert refusal is not None
    raise refusal


@dataclass(frozen=True, slots=True)
class Decoder:
    """A `host.Storage` root, the root on the device while loaded, its load options, where its
    checkpoint is, the device it runs on and the vocabulary its token IDs index."""

    model: Root[engine.host.Storage]
    # None while sleep mode, or a reload that failed, left the weights off the device.
    loaded: Root[engine.device.Dram] | None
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
        model = root(mapped, options)
        window = model.spec.limits.window
        if settings.max_model_len > window:
            raise Refused("max_model_len", f"requires max_model_len at most {window}")
        tensor = config.parallel_config.tensor_parallel_size
        chips = [current_platform.device_id_to_physical_device_id(rank) for rank in range(tensor)]
        device = engine.Device(engine.Placement(chips, PES))
        copy = mapped.read() if settings.enable_sleep_mode else None
        released = cls(model, None, options, copy, located, device, settings.get_vocab_size())
        source = model if copy is None else released.source(copy)
        return replace(released, loaded=source.to_device(device))

    def source(self, checkpoint: engine.Checkpoint) -> Root[engine.host.Storage]:
        """`checkpoint` as another root of this decoder's class and options, to load from."""
        return type(self.model).from_checkpoint(checkpoint, **self.options)

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.spec.limits.rows
