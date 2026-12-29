"""SGLang's model runner over a decoder: `Causal` generates with its greedy tokens, `Pooling` pools
the hidden rows or label scores its calls return."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn, assert_never, final

import torch
from sglang.srt.layers.pooler import (
    EmbeddingPoolerOutput,
    Pooler,
    PoolingType,
    pool_hidden_states,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    resolve_attention_backend_strs,
)
from sglang.srt.model_executor.model_runner_components.layer_setup import ModelLayerInfo
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
    get_schedule,
    get_server_args,
    get_spec,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from typing_extensions import override

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused
from furiosa_opt_sglang.decoder.cache import (
    Allocator,
    Attention,
    Cache,
    Pages,
    Requests,
    budget,
    integers,
)
from furiosa_opt_sglang.decoder.contracts import Ngram, Speculations, Standalone
from furiosa_opt_sglang.decoder.drafter import Drafter
from furiosa_opt_sglang.decoder.options import load
from furiosa_opt_sglang.decoder.speculative import Corpus
from furiosa_opt_sglang.decoder.step import Inputs, Sampled, Token, forward
from furiosa_opt_sglang.decoder.weights import READ_UNSUPPORTED, Exporter, Module, Updater

if TYPE_CHECKING:
    from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    from furiosa_opt_sglang.decoder.model import Decoder


class Runner(ModelRunner):
    model: Module
    req_to_token_pool: Requests
    # Each request row's next token while a greedy step holds it on the device, until SGLang
    # releases the row; SGLang's own relay holds a placeholder for these rows.
    selected: dict[int, Token]
    # What drafts each decoding request's tokens under speculative decoding.
    proposer: Corpus | Drafter | None
    canary_manager: CanaryManager | None = None
    prefill_aware_swa = False

    @property
    @override
    def preloaded_weights_bytes(self) -> int:
        return 0

    @property
    @override
    def logical_max_total_num_tokens(self) -> int:
        # The base asks SGLang's KV configurator, which only the replaced pool allocation builds.
        return self.req_to_token_pool.schedulable_token_capacity(self.max_total_num_tokens)

    @override
    def initialize(self) -> None:
        from sglang.srt.layers.sampler import create_sampler

        self.selected = {}
        decoder = load(self.model_config, self.gpu_id)
        self.proposer = self.load_proposer(decoder)
        drafter = self.proposer if isinstance(self.proposer, Drafter) else None
        self.model = Module(decoder, self.allocate_pools(decoder, drafter), drafter)
        self.sampler = create_sampler()
        self.maybe_init_watermark_state()
        self.init_kv_index_translator()
        self.init_attention_backends()
        self.init_cuda_graphs()
        self.init_ngram_embedding_manager()

    def load_proposer(self, target: Decoder) -> Corpus | Drafter | None:
        speculation = Speculations.parse(get_server_args())
        # Verification selects each draft position's token on the device, which only a causal
        # language model's head does.
        if speculation is not None and not isinstance(target.model, engine.CausalLM):
            raise Refused(
                "speculative_algorithm",
                "speculative_algorithm requires a causal attention language model",
            )
        match speculation:
            case None:
                return None
            case Ngram():
                return Corpus(speculation, get_spec().speculative_num_draft_tokens)
            case Standalone():
                return Drafter.load(speculation, target, self.model_config.context_len)
            case _:
                assert_never(speculation)

    def allocate_pools(self, decoder: Decoder, drafter: Drafter | None) -> Cache:
        """Size SGLang's token and request pools for `decoder` beside `drafter`, whose cache is
        allocated with them, and lend them the decoder's storage."""
        from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_extra_context_len

        schedule, config = get_schedule(), self.model_config
        block = decoder.cache.block_size
        # Engine block IDs are request-table page starts divided by the page size.
        if schedule.page_size != block:
            raise ValueError(f"the compiled cache pages hold {block} tokens")
        pages = Pages.parse(decoder, config.get_num_kv_heads(1), config.head_dim)
        self.dtype = torch.bfloat16
        self.sliding_window_size = None
        self.is_hybrid_swa = False
        self.weight_load_mem_usage = 0
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
        # This runner owns every checkpoint layer.
        layers: int = config.num_hidden_layers
        self.layer_info = ModelLayerInfo(
            start_layer=0, end_layer=layers, num_effective_layers=layers
        )
        self.kv_cache_dtype = pages.dtype
        self.kv_cache_dtype_str = "fp8_e4m3" if pages.dtype == torch.float8_e4m3fn else "auto"
        fraction = self.mem_fraction_static
        free = budget(decoder.device, fraction)
        count = (
            decoder.blocks(free) if drafter is None else drafter.capacity(decoder, free, fraction)
        )
        # The token pool keeps one dummy block.
        capacity = max(0, count - 1) * block
        limit: int | None = schedule.max_total_tokens
        if limit is not None and not 0 < limit <= capacity:
            raise ValueError(f"max_total_tokens must be in 1..{capacity}")
        self.max_total_num_tokens = (limit or capacity) // block * block
        self.max_running_requests = schedule.max_running_requests or decoder.rows
        pool = Cache(decoder.device, pages, self.max_total_num_tokens)
        if drafter is not None:
            assert pool.storage is not None, "a new token pool holds its storage"
            # The draft caches each request in the blocks the target's table names.
            drafter.allocate(pool.storage.count)
        self.token_to_kv_pool = pool
        # SGLang reserves table entries past the context for a speculative step's draft slots.
        self.req_to_token_pool = Requests(
            self.max_running_requests,
            config.context_len + get_req_to_token_extra_context_len(),
            self.selected,
        )
        self.token_to_kv_pool_allocator = Allocator(
            size=self.max_total_num_tokens,
            page_size=block,
            dtype=self.kv_cache_dtype,
            device="cpu",
            kvcache=pool,
            need_sort=False,
        )
        return pool

    @override
    def init_weight_updater(self) -> None:
        self.weight_updater = Updater(
            tp_rank=get_parallel().tp_rank,
            device=self.device,
            gpu_id=self.gpu_id,
            model_config=self.model_config,
            custom_weight_loaders=get_model().custom_weight_loader,
            get_model=lambda: self.model,
            update_model_fields=self.update_model_fields,
            recapture_cuda_graph=self.recapture_decode_cuda_graph,
            get_model_runner=lambda: self,
        )

    @override
    def init_weight_exporter(self) -> None:
        self.weight_exporter = Exporter(
            tp_rank=get_parallel().tp_rank,
            tp_size=get_parallel().tp_size,
            gpu_id=self.gpu_id,
            get_model_path=lambda: self.model_config.model_path,
            get_model=lambda: self.model,
        )

    @override
    def check_weights(self, *args: object, **kwargs: object) -> NoReturn:
        raise NotImplementedError(READ_UNSUPPORTED)

    @override
    def alloc_memory_pool(self, memory_pool_config: MemoryPoolConfig | None = None) -> None:
        pass

    @override
    def init_attention_backends(self) -> None:
        resolved = resolve_attention_backend_strs(model_runner=self)
        self.prefill_attention_backend_str = resolved.prefill
        self.decode_attention_backend_str = resolved.decode
        self.attn_backend = Attention()

    @override
    def init_cuda_graphs(self, capture_decode_cuda_graph: bool = True) -> None:
        self.decode_cuda_graph_runner = None
        self.prefill_cuda_graph_runner = None


@final
class Causal(Runner):
    """Generates with a causal language model, whose calls select each row's token on the device."""

    def issue(self, batch: ScheduleBatch) -> Sampled:
        """Submit the step's engine calls and return its result without waiting for them."""
        sampling = batch.sampling_info
        # SGLang fills the step's grammars as it builds a ForwardBatch, which the engine call skips.
        sampling.grammars = (
            [request.grammar for request in batch.reqs] if batch.has_grammar else None
        )
        # SGLang's overlap loop hands the step a copy that holds its penalties; its other loop hands
        # its own, which keeps changing.
        if sampling.penalizer_orchestrator is not None:
            sampling = sampling.copy_for_forward()
        if batch.return_logprob or not greedy(sampling):
            raise NotImplementedError(
                "sampling and scoring read scores the engine's calls do not return"
            )
        slots = integers(batch.req_pool_indices)
        # A decoding request's one row is the token its last step selected.
        decode, running = batch.forward_mode.is_decode(), set(batch.decoding_reqs or ())
        feed = {
            i: token
            for i, request in enumerate(batch.reqs)
            if (decode or request in running) and (token := self.selected.get(slots[i])) is not None
        }
        steps = forward(self, batch, Inputs.scheduled(batch), every=False, feed=feed)
        calls = tuple((kept, tokens) for kept, tokens in steps if kept)
        for kept, tokens in calls:
            self.selected.update((slots[i], Token(tokens, row)) for row, (i, _) in enumerate(kept))
        return Sampled(calls, len(slots), self.model.decoder.device)


def greedy(sampling: SamplingBatchInfo) -> bool:
    """Whether the device's argmax selects the tokens SGLang's sampler would: a greedy step without
    penalties, grammar, logit bias or sampling masks."""
    return (
        sampling.is_all_greedy
        and not sampling.grammars
        and sampling.logit_bias is None
        and sampling.acc_additive_penalties is None
        and sampling.acc_scaling_penalties is None
        and sampling.sampling_mask_batch_indices is None
        and not sampling.has_custom_logit_processor
        and not sampling.has_watermark_candidates
    )


@final
class Pooling(Runner):
    """Pools a decoder's hidden rows, or keeps a classifier's one score row a sequence."""

    @override
    def initialize(self) -> None:
        super().initialize()
        self.pooler = Pooler(PoolingType.LAST, normalize=True)

    def pool(self, batch: ScheduleBatch, forward_batch: ForwardBatch) -> EmbeddingPoolerOutput:
        """Pool hidden rows for embeddings and only the last score for each sequence."""
        decoder = self.model.decoder
        labels = decoder.num_labels
        steps = forward(self, batch, Inputs.scheduled(batch), every=labels is None, feed={})
        # A classifier's columns past its labels are unspecified; `:None` keeps every hidden value.
        rows = torch.cat(
            [
                torch.as_tensor(output.to_host(decoder.device).numpy())[:, :labels]
                for _, output in steps
            ]
        )
        # Pooling score rows again with LAST would select from the score batch as though it held
        # every token's hidden state.
        output = (
            self.pooler.forward(rows, forward_batch)
            if labels is None
            else EmbeddingPoolerOutput(embeddings=rows)
        )
        if forward_batch.return_pooled_hidden_states:
            output.pooled_hidden_states = pool_hidden_states(
                self.pooler.pooling_type, rows, forward_batch
            )
        return output
