"""The speculative method vLLM's config asks for, with the settings it drafts with.

The platform and the runner, which run in different processes, both parse it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, assert_never, cast

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder.contracts import CACHE_DTYPES
from furiosa_opt_vllm.decoder.options import shared

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig, VllmConfig

    from furiosa_opt_vllm.decoder.contracts import Placement, Section
    from furiosa_opt_vllm.decoder.options import Options

ROLLBACK: Final = (
    "speculative decoding requires an attention-cache rollback path; recurrent-state rollback "
    "is unsupported"
)


def recurrent(model: ModelConfig) -> bool:
    """Whether `model` keeps recurrent state the speculative path cannot restore."""
    return model.is_hybrid or model.hf_text_config.model_type in ("mamba", "mamba2", "bamba")


class Method(StrEnum):
    """A speculative method the plugin serves, under its vLLM name."""

    NGRAM = "ngram"
    SUFFIX = "suffix"
    MODEL = "draft_model"

    @classmethod
    def parse(cls, name: str | None) -> Method:
        """The method `name` names, refused unless the plugin serves it."""
        try:
            return cls(name)
        except ValueError:
            raise Refused(
                "speculative_config.method",
                "supports only the ngram, suffix and draft_model speculative methods",
            ) from None


def resolve_mask_token(config: Mapping[str, object], vocabulary: int) -> int | None:
    """The mask token a parallel draft model's config names, read as vLLM's proposer reads it:
    `dflash_config.mask_token_id` if present, a set `mask_token_id`, else the first present of
    `dspark_noise_token_id`, `pard_token` and `ptd_token_id`; none if that names none, and refused
    unless in `vocabulary`."""
    dflash = config.get("dflash_config")
    if isinstance(dflash, Mapping) and "mask_token_id" in dflash:
        token = cast("Mapping[str, object]", dflash)["mask_token_id"]
    elif config.get("mask_token_id") is not None:
        token = config["mask_token_id"]
    else:
        names = ("dspark_noise_token_id", "pard_token", "ptd_token_id")
        token = next((config[name] for name in names if name in config), None)
    if token is None:
        return None
    # JSON's `true` is a Python int too, which names no token.
    if type(token) is not int or not 0 <= token < vocabulary:
        raise ValueError(
            f"mask token ID {token!r} must lie in the vocabulary of {vocabulary} tokens"
        )
    return token


@dataclass(frozen=True, slots=True)
class Draft:
    """A draft model beside its target: checkpoint, placement, cache budget and context."""

    model: ModelConfig
    parallel: ParallelConfig
    # By default the draft model loads on the target's chips.
    placement: Placement | None
    download_dir: str | None
    # The engine's dtype name; `None` keeps the engine's.
    cache_dtype: str | None
    # The target's context length, to which drafting extends a request.
    max_model_len: int
    # Disjoint draft cache fraction; a colocated draft uses the target's resolved block budget.
    memory_utilization: float
    # Under parallel drafting, the token the draft model reads at each draft position after the
    # first; `None` drafts each position from the draft before it.
    mask: int | None

    @classmethod
    def parse(cls, config: VllmConfig, settings: SpeculativeConfig, section: Section) -> Draft:
        """The draft model of `config`'s speculative `settings`, whose load config and cache dtype
        default to the target's; refuses a setting the drafter would not honor, naming its
        option."""
        # This proposer rewrites attention blocks after rejection; it does not manage recurrent
        # state snapshots. Refuse before the engine reads the draft checkpoint.
        if recurrent(settings.draft_model_config):
            raise Refused("speculative_config.model", ROLLBACK)
        if settings.draft_sample_method != "greedy":
            raise Refused(
                "speculative_config.draft_sample_method",
                "speculative_config.draft_sample_method requires greedy drafting",
            )
        if settings.use_heterogeneous_vocab:
            raise Refused(
                "speculative_config.use_heterogeneous_vocab",
                "takes no use_heterogeneous_vocab; a draft model needs the target vocabulary",
            )
        # vLLM's model loader imports the platform, which imports this module.
        from vllm.model_executor.model_loader.utils import get_draft_load_config

        load = get_draft_load_config(config)
        if load.load_format != "auto":
            raise Refused(
                "speculative_config.draft_load_config",
                "speculative_config.draft_load_config requires load_format auto",
            )
        dtype = settings.kv_cache_dtype or config.cache_config.cache_dtype
        if dtype not in CACHE_DTYPES:
            raise Refused(
                "speculative_config.kv_cache_dtype",
                "names the engine a draft cache dtype only for auto, bfloat16, fp8 or fp8_e4m3",
            )
        drafter = settings.draft_model_config
        if checkpoint.online_quantization(drafter, "speculative_config.") is not None:
            raise Refused("speculative_config.quantization", "quantizes no draft model at load")
        mask = None
        if settings.parallel_drafting:
            # The engine reads no token ID, so one past the vocabulary would read other memory.
            vocabulary = settings.draft_model_config.get_vocab_size()
            try:
                config_dict = settings.draft_model_config.hf_config.to_dict()
                mask = resolve_mask_token(config_dict, vocabulary)
                reason = "the config names none"
            except ValueError as error:
                reason = str(error)
            if mask is None:
                raise Refused(
                    "speculative_config.parallel_drafting",
                    "requires a draft config whose mask token (dflash_config.mask_token_id, "
                    "mask_token_id, dspark_noise_token_id, pard_token or ptd_token_id) lies in "
                    f"the draft vocabulary of {vocabulary} tokens: {reason}",
                )
        draft = cls(
            settings.draft_model_config,
            settings.draft_parallel_config,
            section.draft_placement,
            load.download_dir,
            CACHE_DTYPES[dtype],
            config.model_config.max_model_len,
            config.cache_config.gpu_memory_utilization,
            mask,
        )
        _ = checkpoint.verify(
            draft.model,
            load,
            "speculative_config.model",
            lambda stored: engine.CausalLM(stored, **draft.options),
        )
        return draft

    @property
    def options(self) -> Options:
        """Keyword options of the draft model's engine root."""
        return shared(self.parallel, self.cache_dtype)


# vLLM's ngram or suffix proposer, or a draft model.
Speculative: TypeAlias = Literal[Method.NGRAM, Method.SUFFIX] | Draft


def speculative(config: VllmConfig, section: Section) -> Speculative | None:
    """The speculative method `config` asks for, with the settings it drafts with, or `None`
    without speculation; refuses a setting the plugin would not honor, naming its option."""
    settings = config.speculative_config
    if settings is None:
        if section.draft_placement is not None:
            raise Refused(
                "additional_config.furiosa.draft_placement",
                "requires speculative_config.method=draft_model",
            )
        return None
    method = Method.parse(settings.method)
    if section.draft_placement is not None and method != Method.MODEL:
        raise Refused(
            "additional_config.furiosa.draft_placement",
            "requires speculative_config.method=draft_model",
        )
    if settings.rejection_sample_method != "standard":
        raise Refused(
            "speculative_config.rejection_sample_method",
            "requires speculative_config.rejection_sample_method=standard",
        )
    if config.model_config and recurrent(config.model_config):
        raise Refused("speculative_config", ROLLBACK)
    match method:
        case Method.NGRAM:
            return method
        case Method.SUFFIX:
            # vLLM's suffix proposer drafts its configured count, which the schedule would shrink.
            if settings.uses_dynamic_speculative_decoding():
                raise Refused(
                    "speculative_config.num_speculative_tokens_per_batch_size",
                    "takes no num_speculative_tokens_per_batch_size for suffix decoding",
                )
            return method
        case Method.MODEL:
            return Draft.parse(config, settings, section)
        case _:
            assert_never(method)
