"""What the plugin serves of vLLM's options whatever model it runs, and the requirement each refusal
names.

- A `Contract` table holds what each option must be, and `refuse` applies one; `refuse_unserved`
  applies those of the whole server, and each model kind has its own beside it.
- `Section` parses the plugin's own options from vLLM's `additional_config`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Annotated, ClassVar, Final, Generic, Literal, Self, TypeVar, cast

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError
from vllm import envs

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.bindings import CONVOLUTIONAL, RECURRENT

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# vLLM's spellings of a `--kv-cache-dtype` of one element type, under the engine's dtype name;
# `auto` keeps the engine's. Whether a model caches in that dtype is the engine's to decide.
CACHE_DTYPES: Final[Mapping[str, str | None]] = {
    "auto": None,
    "bfloat16": "bfloat16",
    "fp8": "float8_e4m3fn",
    "fp8_e4m3": "float8_e4m3fn",
}

# The checkpoint format of FP8 activations quantized per token, under which each request keeps its
# own cache.
PER_TOKEN: Final = "naive-quantized"

# vLLM's entry point group of logits processors, whose module needs the platform that imports this.
LOGITSPROCS_GROUP: Final = "vllm.logits_processors"

Subject = TypeVar("Subject")


def refuse_unserved(config: VllmConfig) -> None:
    """Refuse the first option of `config` the plugin serves for no model of its kind."""
    refuse(SERVED, config)
    if config.is_mm_encoder_only:
        refuse(ENCODER_ONLY, config, ", which an encoder-only instance does not run")


def refuse(contracts: tuple[Contract[Subject], ...], subject: Subject, reason: str = "") -> None:
    """Refuse `subject` by the first of `contracts` it breaks, for `reason` past the requirement."""
    for contract in contracts:
        if not contract.accepts(subject):
            raise Refused(contract.option, contract.requirement + reason)


@dataclass(frozen=True, slots=True)
class Contract(Generic[Subject]):
    """An option the plugin serves only where `accepts` holds, and what a refusal says it does."""

    option: str
    accepts: Callable[[Subject], bool]
    requirement: str


SERVED: Final[tuple[Contract[VllmConfig], ...]] = (
    Contract(
        "data_parallel_size",
        lambda c: (
            c.parallel_config.data_parallel_size == 1
            or not (c.model_config and c.model_config.is_moe)
        ),
        "requires data_parallel_size=1 for a mixture-of-experts model",
    ),
    Contract(
        "data_parallel_backend",
        lambda c: c.parallel_config.data_parallel_backend == "mp",
        "requires data_parallel_backend=mp",
    ),
    Contract(
        "data_parallel_size",
        lambda c: c.parallel_config.data_parallel_size == 1 or c.speculative_config is None,
        "requires data_parallel_size=1 with speculative decoding",
    ),
    *(
        Contract(
            option,
            lambda c, option=option: getattr(c.parallel_config, option) == 1,
            f"requires {option}=1",
        )
        for option in (
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
            "nnodes",
        )
    ),
    Contract(
        "enable_expert_parallel",
        lambda c: not c.parallel_config.enable_expert_parallel,
        "serves no expert parallelism",
    ),
    Contract(
        "enable_return_routed_experts",
        lambda c: not c.aux_output_config.enable_return_routed_experts,
        "returns no routed experts",
    ),
    # A consumer needs the checkpoint's language model, which the engine does not serve; of vLLM's
    # connectors, the example one saves a producer's host rows as they are.
    Contract(
        "ec_transfer_config",
        lambda c: (
            not (t := c.ec_transfer_config)
            or (t.is_encode_only and t.ec_connector == "ECExampleConnector")
        ),
        "serves an encoder cache connector only as an encoder-only ECExampleConnector producer",
    ),
    Contract(
        "cpu_offload_gb",
        lambda c: c.offload_config.uva.cpu_offload_gb == 0,
        "keeps every weight on the device, so it takes no --cpu-offload-gb",
    ),
    Contract(
        "offload_group_size",
        lambda c: c.offload_config.prefetch.offload_group_size == 0,
        "keeps every weight on the device, so it takes no --offload-group-size",
    ),
    Contract(
        "load_format",
        lambda c: c.load_config.load_format == "auto",
        "finds the checkpoint's weight files itself, so it takes only --load-format auto",
    ),
    Contract(
        "dtype",
        lambda c: not c.model_config or c.model_config.dtype == torch.bfloat16,
        "uses bfloat16 activations",
    ),
    Contract(
        "cache_dtype",
        lambda c: c.cache_config.cache_dtype in CACHE_DTYPES,
        "names the engine a cache dtype only for --kv-cache-dtype auto, bfloat16, fp8 or fp8_e4m3",
    ),
    Contract(
        "kv_cache_dtype_skip_layers",
        lambda c: not c.cache_config.kv_cache_dtype_skip_layers,
        "does not support --kv-cache-dtype-skip-layers",
    ),
    # vLLM applies the processors that installed packages register to every generation request.
    Contract(
        "logits_processors",
        lambda c: (
            not (m := c.model_config)
            or not (
                m.logits_processors
                or (m.runner_type == "generate" and entry_points(group=LOGITSPROCS_GROUP))
            )
        ),
        "runs no custom logits processor: a decoder call returns tokens, not the scores one reads",
    ),
    Contract(
        "watermark_config",
        lambda c: c.watermark_config is None,
        "draws no watermark: a decoder call returns tokens, not the scores one draws from",
    ),
    # A hybrid prefix hit at a match unit finer than the block asks the runner to copy the block;
    # the block size is aligned only after this check, so every explicit unit is refused.
    Contract(
        "prefix_match_unit",
        lambda c: (
            c.cache_config.prefix_match_unit is None
            or not (c.model_config and c.model_config.is_hybrid)
        ),
        "copies no cache blocks, so hybrid prefix caching takes no --prefix-match-unit",
    ),
    Contract(
        "enable_prefix_caching",
        lambda c: (
            not (c.model_config and c.cache_config.enable_prefix_caching)
            or cast(
                "dict[str, object]",
                c.model_config.hf_text_config.to_dict().get("quantization_config") or {},
            ).get("format")
            != PER_TOKEN
        ),
        f"requires --no-enable-prefix-caching for a {PER_TOKEN} checkpoint",
    ),
    Contract(
        "VLLM_SSM_CONV_STATE_LAYOUT",
        lambda c: (
            not (m := c.model_config)
            or m.hf_text_config.model_type not in CONVOLUTIONAL
            or envs.VLLM_SSM_CONV_STATE_LAYOUT != "DS"
        ),
        "reads recurrent state only in the SD convolution layout",
    ),
    *(
        Contract(
            option,
            lambda c, option=option: (
                not (m := c.model_config)
                or m.hf_text_config.model_type not in RECURRENT
                or getattr(c.cache_config, option) in ("auto", "float32")
            ),
            "keeps recurrent state in float32",
        )
        for option in ("mamba_cache_dtype", "mamba_ssm_cache_dtype")
    ),
)

# An encoder-only instance runs no decoder, which each of these configures.
ENCODER_ONLY: Final[tuple[Contract[VllmConfig], ...]] = (
    Contract("enable_lora", lambda c: c.lora_config is None, "applies LoRA only to a decoder"),
    Contract(
        "VLLM_BATCH_INVARIANT",
        lambda _: not envs.VLLM_BATCH_INVARIANT,
        "serves VLLM_BATCH_INVARIANT=1 only for a decoder",
    ),
    Contract(
        "speculative_config",
        lambda c: c.speculative_config is None,
        "runs speculative decoding only for a decoder",
    ),
    Contract(
        "cache_dtype",
        lambda c: c.cache_config.cache_dtype == "auto",
        "takes --kv-cache-dtype only for a decoder",
    ),
)

# A chip or PE index, which no bool or float stands for.
Index = Annotated[int, Field(strict=True, ge=0)]


class Section(BaseModel):
    """The plugin's options, each at its default unless `additional_config["furiosa"]` sets it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    # Where the draft model loads; by default on the target's chips.
    draft_placement: Placement | None = None
    # The order a chip evicts cached blocks in: vLLM's, least recently used first; or `resume`,
    # which keeps a finished request's resume tails as long as its history and evicts first the
    # tails a resumed request passed and the blocks past its last resume position.
    eviction: Literal["lru", "resume"] = "lru"
    # The most rows a request counts toward its chip's load when the scheduler places it: its rows
    # a step on a decode server; none counts its whole uncomputed prompt.
    owner_rows: Annotated[int, Field(strict=True, ge=1)] | None = None
    # When a chip's share of a step's rows (--max-num-scheduled-tokens / chips) binds: while
    # decode runs, a chip's prompt rows taking at least `floor`; or `always`, a prefill server's
    # choice, since the engine runs a step past its rows in several launches.
    cap: Literal["decode", "always"] = "decode"
    # The prompt rows a chip still takes a step while its decode rows reach its share.
    floor: Annotated[int, Field(strict=True, ge=0)] = 32
    # The most prompt rows a chip takes a step while decode runs; none caps them by its share alone.
    pieces: Annotated[int, Field(strict=True, ge=1)] | None = None
    borrow: Borrow | None = None
    # When prompts may leave the wave the decode rows run; none keeps them to it until they waited.
    burst: Burst | None = None
    # Steps a new request waits for the chip that holds its prefix before another chip restores
    # it; none waits until that chip has room.
    holder: Annotated[int, Field(strict=True, ge=0)] | None = None
    # Steps a placed hand-off waits for its chip's blocks before another chip takes it; none waits
    # until its chip frees them.
    replace: Annotated[int, Field(strict=True, ge=0)] | None = None
    # Whether hand-offs and prompts of few rows left go ahead of longer prompts, a decode
    # server's order.
    tails: bool = False
    # The collections a step runs once its calls are submitted, in place of Python's own: the
    # youngest generation each step (`young`), and also the next one every <n> steps; none keeps
    # Python's own.
    collect: Literal["young"] | Annotated[int, Field(strict=True, ge=1)] | None = None

    @classmethod
    def parse(cls, config: VllmConfig) -> Section:
        """The section of `config`'s `additional_config`, refused if malformed or if it places a
        draft model `config` does not name."""
        option, settings = "additional_config.furiosa", config.additional_config
        try:
            section = cls.model_validate(
                settings.get("furiosa", {}) if isinstance(settings, dict) else settings
            )
        except ValidationError as error:
            raise Refused(
                option,
                "; ".join(
                    ".".join(map(str, (option, *detail["loc"]))) + f": {detail['msg']}"
                    for detail in error.errors()
                ),
            ) from None
        speculation = config.speculative_config
        if section.draft_placement is not None and (
            speculation is None or speculation.method != "draft_model"
        ):
            raise Refused(
                "additional_config.furiosa.draft_placement",
                "requires speculative_config.method=draft_model",
            )
        return section


class Placement(BaseModel):
    """Physical chips, in rank order, and the half-open range `pes` of the PEs used on each."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chips: tuple[Index, ...]
    pes: tuple[Index, Index]

    @model_validator(mode="after")
    def check(self) -> Self:
        """The engine's placement decides which chips and PEs place a model."""
        try:
            _ = self.engine()
        except (ValueError, OverflowError) as error:
            raise PydanticCustomError("placement", "{reason}", {"reason": str(error)}) from None
        return self

    def engine(self) -> engine.Placement:
        """These chips and PEs as the engine's placement."""
        return engine.Placement(list(self.chips), range(*self.pes))


class Borrow(BaseModel):
    """Total fresh rows per chip at or below a maximum decode width."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")
    rows: Annotated[int, Field(strict=True, ge=1)]
    decode: Annotated[int, Field(strict=True, ge=1)]


class Burst(BaseModel):
    """The first `active` of every `period` steps give each chip's prompts its whole share, while at
    least `waiting` requests wait."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")
    active: Annotated[int, Field(strict=True, ge=1)]
    period: Annotated[int, Field(strict=True, ge=1)]
    waiting: Annotated[int, Field(strict=True, ge=1)]

    @model_validator(mode="after")
    def ordered(self) -> Burst:
        if self.active > self.period:
            raise PydanticCustomError("ordered", "Input should have active <= period")
        return self
