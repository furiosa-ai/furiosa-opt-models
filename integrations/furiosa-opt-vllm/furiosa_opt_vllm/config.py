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
from typing import TYPE_CHECKING, Annotated, ClassVar, Final, Generic, Self, TypeVar

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError
from vllm import envs

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.bindings import CONVOLUTIONAL, GATED_DELTA, RECURRENT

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
            or c.cache_config.mamba_cache_mode != "align"
            or not (c.model_config and c.model_config.is_hybrid)
        ),
        "copies no cache blocks, so hybrid prefix caching takes no --prefix-match-unit",
    ),
    Contract(
        "enable_prefix_caching",
        lambda c: (
            not (c.model_config and c.cache_config.enable_prefix_caching)
            or (c.model_config.hf_text_config.to_dict().get("quantization_config") or {}).get(
                "format"
            )
            != PER_TOKEN
        ),
        f"requires --no-enable-prefix-caching for a {PER_TOKEN} checkpoint",
    ),
    Contract(
        "enable_prefix_caching",
        lambda c: (
            not (c.model_config and c.cache_config.enable_prefix_caching)
            or c.model_config.hf_text_config.model_type not in GATED_DELTA
        ),
        "requires --no-enable-prefix-caching: cached blocks restore no recurrent state",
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
    *(
        Contract(
            option,
            lambda c, option=option: (
                not (m := c.model_config)
                or m.hf_text_config.model_type not in GATED_DELTA
                # vLLM resolves an unset state dtype to the one the checkpoint declares.
                or getattr(c.cache_config, option)
                in ("auto", "bfloat16", getattr(m.hf_text_config, "mamba_ssm_dtype", None))
            ),
            "keeps gated-delta state in bfloat16",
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
