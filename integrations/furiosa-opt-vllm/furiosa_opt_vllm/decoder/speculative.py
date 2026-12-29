"""Speculative decoding: the method vLLM's config asks for, and the step that accepts a draft prefix
as vLLM's rejection does and proposes the next drafts.

The platform and the runner, which run in different processes, both parse the method."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import accumulate
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, assert_never

import torch
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder.contracts import CACHE_DTYPES, Section
from furiosa_opt_vllm.decoder.drafter import Drafter
from furiosa_opt_vllm.decoder.options import shared
from furiosa_opt_vllm.decoder.step import read

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig, VllmConfig
    from vllm.v1.outputs import LogprobsLists
    from vllm.v1.worker.gpu_input_batch import InputBatch

    from furiosa_opt_vllm.decoder.contracts import Placement
    from furiosa_opt_vllm.decoder.options import Options
    from furiosa_opt_vllm.decoder.step import Token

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
        token = dflash["mask_token_id"]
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


def parallel_mask(draft: ModelConfig) -> int:
    """The mask token `draft` reads at the positions it drafts in parallel. The engine reads no
    token ID, so one past the vocabulary would read other memory."""
    vocabulary, reason = draft.get_vocab_size(), "the config names none"
    try:
        mask = resolve_mask_token(draft.hf_config.to_dict(), vocabulary)
    except ValueError as error:
        mask, reason = None, str(error)
    if mask is None:
        raise Refused(
            "speculative_config.parallel_drafting",
            "requires a draft config whose mask token (dflash_config.mask_token_id, "
            + "mask_token_id, dspark_noise_token_id, pard_token or ptd_token_id) lies in "
            + f"the draft vocabulary of {vocabulary} tokens: {reason}",
        )
    return mask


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
    def parse(cls, config: VllmConfig, settings: SpeculativeConfig) -> Draft:
        """The draft model of `config`'s speculative `settings`, whose load config and cache dtype
        default to the target's; refuses a setting the drafter would not honor, naming its
        option."""
        # This proposer rewrites attention blocks after rejection; it does not manage recurrent
        # state snapshots. Refuse before the engine reads the draft checkpoint.
        drafter = settings.draft_model_config
        if recurrent(drafter):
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
        if checkpoint.online_quantization(drafter, "speculative_config.") is not None:
            raise Refused("speculative_config.quantization", "quantizes no draft model at load")
        draft = cls(
            model=drafter,
            parallel=settings.draft_parallel_config,
            placement=Section.parse(config).draft_placement,
            download_dir=load.download_dir,
            cache_dtype=CACHE_DTYPES[dtype],
            max_model_len=config.model_config.max_model_len,
            memory_utilization=config.cache_config.gpu_memory_utilization,
            mask=parallel_mask(drafter) if settings.parallel_drafting else None,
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


def speculative(config: VllmConfig) -> Speculative | None:
    """The speculative method `config` asks for, with the settings it drafts with, or `None`
    without speculation; refuses a setting the plugin would not honor, naming its option."""
    settings = config.speculative_config
    if settings is None:
        return None
    method = Method.parse(settings.method)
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
            return Draft.parse(config, settings)
        case _:
            assert_never(method)


Proposer: TypeAlias = NgramProposer | SuffixDecodingProposer | Drafter


def accepted(targets: Sequence[int], drafts: Sequence[int]) -> list[int]:
    """The tokens greedy rejection keeps from the greedy `targets` of a request's sampled rows,
    one per draft and one more: each draft's target while it equals the draft, then the first
    that differs or, after the last draft, the last row's."""
    pairs = enumerate(zip(targets[:-1], drafts, strict=True))
    kept = next((index for index, (target, draft) in pairs if target != draft), len(drafts))
    return list(targets[: kept + 1])


@dataclass(slots=True)
class Speculation:
    """vLLM's rejection of the scheduled drafts, beside the `proposer` of the next ones."""

    rejection: RejectionSampler
    proposer: Proposer
    # The drafts proposed after the last sampled step, until vLLM takes them.
    drafts: DraftTokenIds | None = None

    @classmethod
    def over(cls, proposer: Proposer, config: VllmConfig) -> Speculation:
        """Rejection as `config` samples, of what `proposer` drafts."""
        model = config.model_config
        return cls(RejectionSampler(Sampler(model.logprobs_mode, model.use_fp64_gumbel)), proposer)

    @property
    def drafter(self) -> Drafter | None:
        """The draft model, whose weights and cache follow the target's."""
        return self.proposer if isinstance(self.proposer, Drafter) else None

    def accept(
        self, tokens: Mapping[str, Sequence[Token]], batch: InputBatch, device: engine.Device
    ) -> dict[str, list[int]]:
        """The tokens greedy rejection keeps of each request's argmax `tokens` on `device`, one per
        draft vLLM's `batch` holds for it and one more."""
        host = read(tokens, device)
        return {
            req_id: accepted(host[req_id], batch.spec_token_ids[index])
            for index, req_id in enumerate(batch.req_ids)
            if req_id in host
        }

    def sample(
        self, logits: torch.Tensor, rows: Sequence[int], batch: InputBatch
    ) -> tuple[list[list[int]], LogprobsLists | None]:
        """Each request's tokens and their logprobs from its `rows` consecutive rows of
        `logits`, in batch order: one row per draft vLLM's batch holds for it, then one more."""
        # vLLM keeps more draft lists than the batch has requests.
        drafts = batch.spec_token_ids[: len(rows)]
        counts = [len(tokens) for tokens in drafts]
        if list(rows) != [count + 1 for count in counts]:
            raise RuntimeError("a request's sampled rows must number one more than its drafts")
        ends = list(accumulate(rows))
        bonus = [end - 1 for end in ends]
        metadata = SpecDecodeMetadata(
            draft_token_ids=_int32(token for tokens in drafts for token in tokens),
            num_draft_tokens=counts,
            cu_num_draft_tokens=_int32(accumulate(counts)),
            cu_num_sampled_tokens=_int32(ends),
            target_logits_indices=_int32(
                index
                for last, count in zip(bonus, counts, strict=True)
                for index in range(last - count, last)
            ),
            bonus_logits_indices=_int32(bonus),
            logits_indices=torch.arange(ends[-1], dtype=torch.int32),
        )
        result = self.rejection.forward(metadata, None, logits, batch.sampling_metadata)
        return RejectionSampler.parse_output(
            result.sampled_token_ids, batch.vocab_size, logprobs_tensors=result.logprobs_tensors
        )

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> None:
        """Draft up to `count` tokens after each request's `sampled` tokens, in batch order, from
        vLLM's batch rows, which hold the sampled tokens."""
        match self.proposer:
            case NgramProposer():
                drafts = self.proposer.propose(
                    count, sampled, batch.num_tokens_no_spec, batch.token_ids_cpu
                )
            # Suffix decoding keys its cache by request ID: a request missing from the batch ends,
            # and its response stays to draft for later requests.
            case SuffixDecodingProposer():
                drafts = self.proposer.propose(count, batch, sampled)
            case Drafter():
                drafts = self.proposer.propose(batch, sampled, count)
            case _:
                assert_never(self.proposer)
        self.drafts = DraftTokenIds(list(batch.req_ids), drafts)


def _int32(values: Iterable[int]) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.int32)
