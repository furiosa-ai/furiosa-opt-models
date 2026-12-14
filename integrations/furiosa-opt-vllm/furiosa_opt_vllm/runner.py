"""Shared runner state between the model runner and the modules that drive each serving step."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypeAlias, assert_never

import torch
from vllm.v1.worker.cpu.kv_connector import NO_OP_KV_CONNECTOR

import furiosa_opt_engine as engine
from furiosa_opt_vllm.additional import Section
from furiosa_opt_vllm.admission import speculative
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.multimodal import Media
from furiosa_opt_vllm.paging import Paging, Sequences
from furiosa_opt_vllm.spread import Owning

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.pooler.abstract import Pooler
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.cpu.kv_connector import KVConnector

    from furiosa_opt_vllm import lora
    from furiosa_opt_vllm.admission import Speculative
    from furiosa_opt_vllm.generation import Collected, Drawing
    from furiosa_opt_vllm.mirror import Mirrors
    from furiosa_opt_vllm.request import TokenScores
    from furiosa_opt_vllm.selection import Sampling, Speculation
    from furiosa_opt_vllm.states import CachedRequestState, InputBatch

# The memory sleep mode releases and restores, as vLLM's sleep/wake tags name it.
Tag: TypeAlias = Literal["weights", "kv_cache"]


@dataclass(frozen=True, slots=True)
class Weights:
    """Released weights: their host copy under level-1 sleep, or `None` to read the checkpoint
    again."""

    copy: engine.Checkpoint | None


@dataclass(frozen=True, slots=True)
class Storage:
    """A released KV cache: the spec and block count that waking allocates again."""

    spec: engine.decoder.CacheSpec
    blocks: int


@dataclass(frozen=True, slots=True)
class Labels:
    """A sequence-classification checkpoint whose linear head is missing from the engine."""


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """A causal checkpoint asked to classify from vocabulary scores."""


@dataclass(frozen=True, slots=True)
class Tokens:
    """The token of each request that completed its scheduled rows: the device argmax or draw of
    `values`' requests, the output of the model call that writes it and its row there, and the
    host's draws of `drawing`'s. A request the device drew for carries its call's `scores`."""

    values: Mapping[str, tuple[engine.HbmTensor, int]]
    drawing: Drawing | None = None
    scores: Mapping[str, tuple[engine.HbmTensor, int]] = field(default_factory=dict)
    fed: set[int] = field(default_factory=set)

    def selects(self, req_id: str) -> bool:
        """Whether the step selects `req_id`'s next token."""
        return req_id in self.values or (self.drawing is not None and req_id in self.drawing.ids)


@dataclass(frozen=True, slots=True)
class Argmax:
    """The device argmax token of each completed request's sampled rows, in position order: one
    row, and one more per scheduled draft; each is the output of the call that writes it and its
    row there."""

    values: Mapping[str, list[tuple[engine.HbmTensor, int]]]
    scores: Mapping[str, tuple[engine.HbmTensor, int]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Draws:
    """A step of a decoder whose calls return each kept row's scores beside its token: device
    argmax `tokens`, per-request `scores` for host draws, and rows `drawn` while the step ran."""

    tokens: Mapping[str, list[tuple[engine.HbmTensor, int]]]
    scores: Mapping[str, tuple[engine.HbmTensor, int]]
    drawn: Mapping[str, list[int]]


@dataclass(frozen=True, slots=True)
class Logits:
    """The vocabulary scores `[vocab]` of each completed request's sampled rows, in position
    order: one row, and one more per scheduled draft."""

    values: Mapping[str, list[torch.Tensor]]


@dataclass(slots=True)
class DrawBase:
    """Periodic RNG checkpoint for `Runner.draws`, avoiding full state copies every decode step."""

    state: torch.Tensor
    steps: int


class Runner:
    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config: VllmConfig = vllm_config
        section = Section.parse(vllm_config)
        self.balance_launches = section.balance_launches
        # The speculative method the platform admitted before the runner starts.
        self.speculative: Speculative | None = speculative(vllm_config, section)
        self.threads: int = min(section.sampling_threads, len(os.sched_getaffinity(0)))
        self.exact: bool = section.rounding == "exact"
        self.draw: Literal["device", "chained", "host"] = section.draw
        self.postpones: bool = issubclass(vllm_config.scheduler_config.get_scheduler_cls(), Owning)
        self.model: Decoder | Media | None = None
        self.cache: engine.decoder.Cache | None = None
        # Per cache group, the vLLM group whose block table addresses it (`None` for a state group).
        self.tables: list[int | None] = []
        self.paged: list[bool] = []
        # req_id -> state block a live request keeps its recurrent state in, starting from block 1.
        self.slots: dict[str, int] = {}
        self.sequences: Sequences = Sequences()
        self.paging: Paging = Paging(1, None)
        self.mirrors: Mirrors | None = None
        self.zeros: engine.HostBuffer | None = None
        self.leases: Mapping[str, list[list[list[int]]]] = {}
        self.restores: dict[str, int] = {}
        # vLLM's driver of the KV connector around each step, which does nothing without one.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR
        # The memory sleep mode released, by its tag, and what waking restores it from.
        self.asleep: dict[Tag, Weights | Storage] = {}
        # The LoRA adapters vLLM loads, when it enables LoRA.
        self.adapters: lora.Adapters | None = None
        self.requests: dict[str, CachedRequestState] = {}
        self.greedy: dict[str, tuple[SamplingParams, bool]] = {}
        self.sampling_info: dict[str, tuple[SamplingParams, bool, bool, int, list[int]]] = {}
        # req_id -> the logprobs of fixed token IDs the request asks for at its prompt rows.
        self.prompt_scores: dict[str, TokenScores] = {}
        self.prompt_embeds_reqs: set[str] = set()
        self.prompt_logprobs_reqs: set[str] = set()
        self.draws: dict[str, dict[int, torch.Tensor | tuple[torch.Tensor, int]]] = {}
        self.draw_base: dict[str, DrawBase] = {}
        self.pending: tuple[SchedulerOutput, Argmax | Draws | Logits] | None = None
        # Greedy steps whose output vLLM has not collected, oldest first.
        self.issued: list[Collected] = []
        # req_id -> the uncollected output that selects the request's next token, and its row.
        self.selecting: dict[
            str,
            tuple[engine.HbmTensor, int] | tuple[engine.HbmTensor, int, engine.HbmTensor] | Drawing,
        ] = {}
        # Chosen once the target loads, since a draft model loads beside it.
        self.selection: Sampling | Speculation
        self.pooler: Pooler | None = None
        self.classifier: Labels | Vocabulary | None = None
        self.input_batch: InputBatch

    def extend(self, request: CachedRequestState, tokens: Sequence[int]) -> None:
        """Append `tokens` to `request`'s output and, while vLLM's batch holds the request, to its
        row there, which the proposers read; the batch copies earlier tokens when it admits one."""
        batch = self.input_batch
        index = batch.req_id_to_index.get(request.req_id)
        if len(tokens) == 1:
            tok = tokens[0]
            if index is not None:
                start = request.num_tokens
                batch.token_ids_cpu[index, start] = tok
                batch.num_tokens_no_spec[index] = start + 1
            request.output_token_ids.append(tok)
            return
        if index is not None:
            start = request.num_tokens
            end = start + len(tokens)
            batch.token_ids_cpu[index, start:end] = tokens
            batch.num_tokens_no_spec[index] = end
        request.output_token_ids.extend(tokens)

    def acknowledge(self, request: CachedRequestState, count: int) -> None:
        """Restore dropped draws and forget states before the scheduler's confirmed output."""
        if (states := self.draws.get(request.req_id)) is None:
            return
        if count < len(request.output_token_ids) and request.generator is not None:
            if (state := states.get(count)) is not None:
                if isinstance(state, tuple):
                    base_state, steps = state
                    _ = request.generator.set_state(base_state)
                    if steps:
                        _ = torch.rand(steps, dtype=torch.float64, generator=request.generator)
                else:
                    _ = request.generator.set_state(state)
                self.draw_base.pop(request.req_id, None)
        remaining = {position: state for position, state in states.items() if position >= count}
        if remaining:
            self.draws[request.req_id] = remaining
        else:
            self.draws.pop(request.req_id, None)

    def flush_stores(self) -> None:
        connector = getattr(self.kv_connector, "kv_connector", None)
        flush = getattr(connector, "flush_stores", None)
        if flush is not None:
            flush()

    @property
    def state(self) -> Decoder:
        match self.model:
            case Decoder():
                return self.model
            case None | Media():
                raise RuntimeError("no sequence model is loaded")
            case _:
                assert_never(self.model)
