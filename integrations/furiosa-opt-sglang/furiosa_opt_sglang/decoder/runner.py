"""SGLang's model runner over a decoder, which loads it and sizes SGLang's pools for its cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn, assert_never

import torch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    resolve_attention_backend_strs,
)
from sglang.srt.model_executor.model_runner_components.layer_setup import ModelLayerInfo
from sglang.srt.runtime_context import (
    get_exec,
    get_model,
    get_parallel,
    get_schedule,
    get_server_args,
    get_spec,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from typing_extensions import override

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused, refusing
from furiosa_opt_sglang.checkpoint import Source
from furiosa_opt_sglang.decoder.cache import Allocator, Attention, Cache, Pages, Requests, budget
from furiosa_opt_sglang.decoder.config import options, root
from furiosa_opt_sglang.decoder.config.drafting import speculation
from furiosa_opt_sglang.decoder.inputs import Token
from furiosa_opt_sglang.decoder.model import Decoder
from furiosa_opt_sglang.decoder.speculative import Corpus
from furiosa_opt_sglang.decoder.speculative.drafter import Drafter
from furiosa_opt_sglang.decoder.weights import READ_UNSUPPORTED, Exporter, Module, Updater

if TYPE_CHECKING:
    from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig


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
        decoder = self.load_decoder()
        self.proposer = self.load_proposer(decoder)
        drafter = self.proposer if isinstance(self.proposer, Drafter) else None
        self.model = Module(decoder, self.allocate_pools(decoder, drafter), drafter)
        self.sampler = create_sampler()
        self.maybe_init_watermark_state()
        self.init_kv_index_translator()
        self.init_attention_backends()
        self.init_cuda_graphs()
        self.init_ngram_embedding_manager()

    def load_decoder(self) -> Decoder:
        """The configured checkpoint on this runner's chips, with the options the platform checked
        at startup."""
        from sglang.srt.environ import envs

        config, settings, execution = self.model_config, get_model(), get_exec()
        if envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.get() is not None:
            raise Refused("SGLANG_EMBEDDINGS_SPARSE_HEAD", "serves no sparse embedding head")
        # The operator's options keep the tensor degree the platform resolved to one scheduler.
        tensor = get_parallel().tp_size
        location = Source.of(config, settings.download_dir).fetch()
        loads = options(
            config,
            tensor,
            settings.kv_cache_dtype,
            # Verifying drafts takes an ordinary step's tiling only from a batch-invariant load.
            deterministic=execution.deterministic.enable_deterministic_inference
            or get_spec().speculative_algorithm is not None,
            quantization=settings.quantization,
        )
        with refusing("model_path"):
            model = root(config)(location.open(), **loads)
        window = model.spec.window
        if config.context_len > window:
            raise Refused("context_length", f"requires context_length at most {window}")
        if model.spec.num_labels is not None and config.is_generation:
            raise NotImplementedError("a sequence score head requires SGLang's embedding runner")
        device = engine.Device(
            engine.Placement.visible(
                range(self.gpu_id, self.gpu_id + tensor), range(engine.Placement.PE_COUNT)
            )
        )
        # Only the memory saver releases the weights, so only it keeps the copy they wake from.
        features = execution.features
        staged = features.enable_memory_saver and features.enable_weights_cpu_backup
        with refusing("model_path"):
            return Decoder.load(
                model, location, device, config.vocab_size, options=loads, staged=staged
            )

    def load_proposer(self, target: Decoder) -> Corpus | Drafter | None:
        server_args = get_server_args()
        algorithm = speculation(server_args)
        # Verification selects each draft position's token on the device, which only a causal
        # language model's head does.
        if algorithm is not None and not isinstance(target.model, engine.CausalLM):
            raise Refused(
                "speculative_algorithm",
                "speculative_algorithm requires a causal attention language model",
            )
        match algorithm:
            case None:
                return None
            case "NGRAM":
                return Corpus(server_args, get_spec().speculative_num_draft_tokens)
            case "STANDALONE":
                return Drafter.load(server_args, target, self.model_config.context_len)
            case _:
                assert_never(algorithm)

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
