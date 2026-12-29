"""SGLang's model runner over a decoder: `Causal` generates with its greedy tokens, `Pooling` pools
the hidden rows or label scores its calls return.

- SGLang's memory saver on the engine: releasing memory by tag drops what holds it, and waking loads
  or allocates it again. With `--enable-weights-cpu-backup`, released weights stay staged in
  host memory as the server loaded them. Without it, resuming reads the checkpoint's files as they
  are then, so releasing the weights also flushes the cache SGLang keeps of them, as its own weight
  updates do.
- The engine loads weights from a checkpoint's files only and reads none back, so every other
  weight update or export is refused with that reason.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    NoReturn,
    TypeAlias,
    assert_never,
    cast,
    final,
)

import torch
from sglang.srt.layers.pooler import (
    EmbeddingPoolerOutput,
    Pooler,
    PoolingType,
    pool_hidden_states,
)
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqOutput,
    EndWeightUpdateReqOutput,
    GetWeightsByNameReqOutput,
    UpdateWeightsFromDistributedReqOutput,
    UpdateWeightsFromTensorReqOutput,
)
from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    resolve_attention_backend_strs,
)
from sglang.srt.model_executor.model_runner_components.layer_setup import ModelLayerInfo
from sglang.srt.model_executor.model_runner_components.weight_exporter import WeightExporter
from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
from sglang.srt.runtime_context import (
    get_exec,
    get_model,
    get_parallel,
    get_schedule,
    get_server_args,
    get_spec,
)
from sglang.srt.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
    _TorchMemorySaverAdapterNoop,
)
from typing_extensions import override

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused, checkpoint
from furiosa_opt_sglang.decoder.cache import (
    Allocator,
    Attention,
    Cache,
    Pages,
    budget,
    integers,
)
from furiosa_opt_sglang.decoder.contracts import Ngram, Speculations, Standalone
from furiosa_opt_sglang.decoder.drafter import Drafter
from furiosa_opt_sglang.decoder.model import Decoder
from furiosa_opt_sglang.decoder.options import options, root
from furiosa_opt_sglang.decoder.speculative import Corpus, Speculative
from furiosa_opt_sglang.decoder.step import (
    Inputs,
    Sampled,
    Schedule,
    Token,
    forward,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.managers.io_struct import (
        BeginWeightUpdateReqInput,
        EndWeightUpdateReqInput,
        GetWeightsByNameReqInput,
        UpdateWeightsFromDistributedReqInput,
        UpdateWeightsFromTensorReqInput,
    )
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
    from sglang.srt.model_executor.runner.base_runner import BaseRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    from furiosa_opt_sglang.decoder.contracts import CacheDtype

# The memory SGLang's memory saver releases, by the tag SGLang names it with.
Tag: TypeAlias = Literal["weights", "kv_cache"]

# TODO: Support tensor updates once the engine can load weights from host tensors.
LOAD_UNSUPPORTED: Final = "the engine has no API to load weights from host tensors"
READ_UNSUPPORTED: Final = "the engine has no API to read device weights"


def load(model_config: ModelConfig, first: int) -> Decoder:
    """The checkpoint of `model_config` on the chips from SGLang's device index `first`, with the
    options the platform checked at startup."""
    from sglang.srt.environ import envs

    # SGLang's namespace bags and environment accessor do not preserve their field types.
    settings, features = get_model(), get_exec().features
    if cast("str | None", envs.SGLANG_EMBEDDINGS_SPARSE_HEAD.get()) is not None:
        raise Refused("SGLANG_EMBEDDINGS_SPARSE_HEAD", "serves no sparse embedding head")
    # The operator's options keep the tensor degree the platform resolved to one scheduler.
    tensor = cast("int", get_parallel().tp_size)
    location = checkpoint.located(model_config)
    loads = options(
        model_config,
        tensor,
        # The platform admitted only cache dtypes it spells for the engine.
        cast("CacheDtype", settings.kv_cache_dtype),
        # Verifying drafts takes an ordinary step's tiling only from a batch-invariant load.
        deterministic=cast("bool", get_exec().deterministic.enable_deterministic_inference)
        or get_spec().speculative_algorithm is not None,
        quantization=cast("str | None", settings.quantization),
    )
    try:
        model = root(model_config)(location.mapped(), **loads)
    except (NotImplementedError, ValueError) as error:
        raise Refused("model_path", str(error)) from None
    window = model.spec.window
    if model_config.context_len > window:
        raise Refused("context_length", f"requires context_length at most {window}")
    if isinstance(model, engine.Classifier) and model_config.is_generation:
        raise NotImplementedError("a sequence score head requires SGLang's embedding runner")
    device = engine.Device(
        engine.Placement.visible(range(first, first + tensor), range(engine.Placement.PE_COUNT))
    )
    # Only the memory saver releases the weights, so only it keeps the copy they wake from.
    staged = cast("bool", features.enable_memory_saver and features.enable_weights_cpu_backup)
    try:
        return Decoder.load(
            model, location, device, model_config.vocab_size, options=loads, staged=staged
        )
    except NotImplementedError as error:
        raise Refused("model_path", str(error)) from None


@final
class Module(torch.nn.Module):
    """SGLang's model object: the decoder the worker runs scheduled batches on, the token pool that
    holds its cache storage, and the draft model beside it. SGLang's memory saver releases and
    restores a decoder's memory, and a weight update reloads both models."""

    def __init__(
        self, decoder: Decoder, pool: Cache | None = None, drafter: Drafter | None = None
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.pool = pool
        self.drafter = drafter
        # The memory the memory saver released and has not restored.
        self.asleep: set[Tag] = set()

    @override
    def forward(self) -> NoReturn:
        # SGLang only inspects this signature; the worker replaces its forward calls.
        raise RuntimeError("the plugin worker executes scheduled batches")

    def release(self, tag: Tag, flush: Callable[[], bool]) -> None:
        """Release the awake memory `tag` names; `flush` drops SGLang's cache."""
        if tag in self.asleep:
            return
        match tag:
            case "kv_cache":
                assert self.pool is not None, "SGLang builds its pools before releasing them"
                self.pool.storage = None
                self.asleep.add(tag)
            case "weights":
                self.decoder = self.decoder.released()
                self.asleep.add(tag)
                # Woken from the files, the weights may no longer be those the cached rows hold.
                if self.decoder.staged is None and "kv_cache" not in self.asleep and not flush():
                    raise RuntimeError("SGLang kept requests while releasing the weights")
            case _:
                assert_never(tag)

    def wake(self, tag: Tag) -> None:
        """Restore the released memory `tag` names, awake once restored."""
        if tag not in self.asleep:
            return
        match tag:
            case "kv_cache":
                assert self.pool is not None, "SGLang builds its pools before releasing them"
                self.pool.allocate()
            case "weights":
                self.decoder = self.decoder.woken()
            case _:
                assert_never(tag)
        self.asleep.remove(tag)

    def reload(self) -> None:
        """Load the awake weights, a draft model's with the target's, again from the checkpoints'
        files, into the device memory the served ones free first.

        Files that cannot be opened keep the served weights. A failed load leaves the target none on
        the device, and each decoder the ones it staged before."""
        if "weights" in self.asleep:
            raise RuntimeError("resume the weights first")
        drafter, staged = self.drafter, self.decoder.staged is not None
        source = self.decoder.reopened()
        draft = None if drafter is None else drafter.decoder.reopened()
        # The load takes the served weights' memory: their calls end, then their last reference
        # drops.
        self.decoder.device.synchronize()
        if drafter is not None:
            drafter.decoder.device.synchronize()
        self.decoder = released = self.decoder.released()
        loaded = released.placed(source, staged=staged)
        if drafter is not None and draft is not None:
            try:
                drafter.reload(draft, staged=staged)
            except BaseException:
                # The target's new weights leave with the draft's.
                del loaded
                raise
        self.decoder = loaded


class Saver(_TorchMemorySaverAdapterNoop):
    """SGLang controls admission and tag order; this adapter moves engine storage."""

    def __init__(self) -> None:
        self.binding: tuple[Module, Callable[[], bool]] | None = None

    def bind(self, module: Module, flush: Callable[[], bool]) -> None:
        self.binding = module, flush

    @property
    @override
    def enabled(self) -> bool:
        return True

    @override
    def pause(self, tag: str) -> None:
        assert self.binding is not None, "the scheduler binds memory before releasing it"
        module, flush = self.binding
        # SGLang's `cuda_graph` names no memory of the engine.
        if tag == "weights" or tag == "kv_cache":
            module.release(tag, flush)

    @override
    def resume(self, tag: str) -> None:
        assert self.binding is not None, "the scheduler binds memory before restoring it"
        module, _ = self.binding
        if tag == "weights" or tag == "kv_cache":
            module.wake(tag)


@final
class Requests(ReqToTokenPool):
    """SGLang's request rows; releasing a row drops the token a greedy step left for its next step.

    A released row's request runs no further step from that row, so its token has no reader."""

    def __init__(self, size: int, context: int, selected: dict[int, Token]) -> None:
        super().__init__(size, context, "cpu", enable_memory_saver=False)
        self.selected = selected

    @override
    def free_rows(self, indices: list[int]) -> None:
        for index in indices:
            _ = self.selected.pop(index, None)
        super().free_rows(indices)

    @override
    def clear(self) -> None:
        self.selected.clear()
        super().clear()


class Runner(ModelRunner):
    model: Module
    req_to_token_pool: ReqToTokenPool | None
    # Each request row's next token while a greedy step holds it on the device, until SGLang
    # releases the row; SGLang's own relay holds a placeholder for these rows.
    selected: dict[int, Token]
    canary_manager: CanaryManager | None = None
    prefill_aware_swa = False
    speculative: Speculative | None = None

    @property
    @override
    def preloaded_weights_bytes(self) -> int:
        return 0

    @property
    @override
    def logical_max_total_num_tokens(self) -> int:
        # The base asks SGLang's KV configurator, which only the replaced pool allocation builds.
        pool = self.req_to_token_pool
        if pool is None:
            raise RuntimeError("cache initialization must precede the token capacity")
        return pool.schedulable_token_capacity(self.max_total_num_tokens)

    @override
    def initialize(self) -> None:
        from sglang.srt.layers.sampler import create_sampler

        self.selected = {}
        decoder = load(self.model_config, self.gpu_id)
        speculation = Speculations.parse(get_server_args())
        if speculation is not None:
            # Verification selects each draft position's token on the device, which only a causal
            # language model's head does.
            if not isinstance(decoder.model, engine.CausalLM):
                raise Refused(
                    "speculative_algorithm",
                    "speculative_algorithm requires a causal attention language model",
                )
            width = get_spec().speculative_num_draft_tokens
            match speculation:
                case Ngram():
                    proposer = Corpus(speculation, width)
                case Standalone():
                    proposer = Drafter.load(speculation, decoder, self.model_config.context_len)
                case _:
                    assert_never(speculation)
            self.speculative = Speculative(decoder.cache.block_size, proposer, width)
        drafter = self.speculative.drafter if self.speculative is not None else None
        self.model = Module(decoder, self.allocate_pools(decoder, drafter), drafter)
        self.sampler = create_sampler()
        self.maybe_init_watermark_state()
        self.init_kv_index_translator()
        self.init_attention_backends()
        self.init_cuda_graphs()
        self.init_ngram_embedding_manager()

    def allocate_pools(self, decoder: Decoder, drafter: Drafter | None) -> Cache:
        """Size SGLang's token and request pools for `decoder` beside `drafter`, whose cache is
        allocated with them, and lend them the decoder's storage."""
        from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_extra_context_len

        # SGLang's runtime namespace bags and model config erase their declared field types.
        schedule, config = get_schedule(), self.model_config
        limit = cast("int | None", schedule.max_total_tokens)
        layers = cast("int", config.num_hidden_layers)
        width = cast("int | None", config.head_dim)
        block = decoder.cache.block_size
        # Engine block IDs are request-table page starts divided by the page size.
        if cast("int", schedule.page_size) != block:
            raise ValueError(f"the compiled cache pages hold {block} tokens")
        if width is None:
            raise ValueError("the framework must resolve the attention head width")
        pages = Pages.parse(decoder, config.get_num_kv_heads(1), width)
        self.dtype = torch.bfloat16
        self.sliding_window_size = None
        self.is_hybrid_swa = False
        self.weight_load_mem_usage = 0
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
        # This runner owns every checkpoint layer.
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
        if limit is not None and not 0 < limit <= capacity:
            raise ValueError(f"max_total_tokens must be in 1..{capacity}")
        self.max_total_num_tokens = (limit or capacity) // block * block
        requests = cast("int | None", schedule.max_running_requests)
        self.max_running_requests = requests or decoder.rows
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
        self.weight_updater: WeightUpdater = Updater(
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
        self.weight_exporter: WeightExporter = Exporter(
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
        self.attn_backend: AttentionBackend = Attention()

    @override
    def init_cuda_graphs(self, capture_decode_cuda_graph: bool = True) -> None:
        self.decode_cuda_graph_runner: BaseRunner | None = None
        self.prefill_cuda_graph_runner: BaseRunner | None = None


@final
class Causal(Runner):
    """Generates with a causal language model, whose calls select each row's token on the device."""

    # The steps issued since the last one SGLang has certainly processed, oldest first.
    issued: deque[Sampled]

    @override
    def initialize(self) -> None:
        self.issued = deque()
        super().initialize()

    def issue(self, batch: ScheduleBatch, *, overlap: bool) -> Sampled:
        """Submit the step's engine calls and return its result without waiting for them; with
        `overlap`, SGLang processes the step before this one while the device runs."""
        # SGLang processes a step before it issues the second one after it, or the next one without
        # overlap, and the plugin's hook collects a greedy step's tokens as SGLang processes it.
        while len(self.issued) > (1 if overlap else 0):
            if self.issued.popleft().calls:
                raise RuntimeError("SGLang processed a greedy step without collecting its tokens")
        schedule = Schedule.parse(batch)
        sampling = batch.sampling_info
        # SGLang fills the step's grammars as it builds a ForwardBatch, which the engine call skips.
        sampling.grammars = (
            [request.grammar for request in batch.reqs] if batch.has_grammar else None
        )
        # SGLang's overlap loop hands the step a copy that holds its penalties; its other loop hands
        # its own, which keeps changing.
        if sampling.penalizer_orchestrator is not None:
            sampling = sampling.copy_for_forward()
        if schedule.logprob or not greedy(sampling):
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
        calls = tuple(
            (kept, tokens)
            for kept, tokens in forward(self, batch, schedule.inputs, every=False, feed=feed)
            if kept
        )
        for kept, tokens in calls:
            self.selected.update((slots[i], Token(tokens, row)) for row, (i, _) in enumerate(kept))
        result = Sampled(calls, len(slots), self.model.decoder.device)
        self.issued.append(result)
        return result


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

    pooler: Pooler

    @override
    def initialize(self) -> None:
        super().initialize()
        self.pooler = Pooler(PoolingType.LAST, normalize=True)

    def pool(self, batch: ScheduleBatch, forward_batch: ForwardBatch) -> EmbeddingPoolerOutput:
        """Pool hidden rows for embeddings and only the last score for each sequence."""
        decoder = self.model.decoder
        labels = decoder.num_labels
        inputs = Inputs.parse(
            integers(batch.input_ids), batch.extend_lens, integers(batch.seq_lens)
        )
        # A classifier's columns past its labels are unspecified; `:None` keeps every hidden value.
        rows = torch.cat(
            [
                torch.as_tensor(output.to_host(decoder.device).numpy())[:, :labels]
                for _, output in forward(self, batch, inputs, every=labels is None, feed={})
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


@dataclass(frozen=True, slots=True, kw_only=True)
class Updater(WeightUpdater):
    """Reloads the served checkpoint; `Controls` answers the updates SGLang does not ask here."""

    @override
    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: str | None,
        weight_name_filter: Callable[[str], bool] | None = None,
        recapture_cuda_graph: bool = False,
    ) -> tuple[bool, str]:
        if load_format not in (None, "auto"):
            return False, "checkpoint reload requires load_format=auto"
        if weight_name_filter is not None:
            return False, "the engine reloads the entire checkpoint"
        module = cast(Module, self.get_model())
        path, configured = Path(model_path), cast("str", get_model().model_path)
        if path.is_dir():
            served = path.resolve() == Path(module.decoder.checkpoint.directory)
        else:
            served = model_path == configured and not Path(configured).is_dir()
        if not served:
            return False, "checkpoint reload reads only the served checkpoint"
        try:
            module.reload()
        except (OSError, RuntimeError, ValueError) as error:
            return False, str(error)
        return True, "Reloaded the served checkpoint."

    def refused(self, *args: object, **kwargs: object) -> tuple[bool, str]:
        return False, LOAD_UNSUPPORTED

    init_weights_update_group = refused
    destroy_weights_update_group = refused
    load_weights_from_distributed = refused
    update_weights_from_tensor = refused
    update_weights_from_ipc = refused


class Exporter(WeightExporter):
    """Refuses every read of the device's weights."""

    def refused(self, *args: object, **kwargs: object) -> tuple[bool, str]:
        return False, READ_UNSUPPORTED

    def unsupported(self, *args: object, **kwargs: object) -> NoReturn:
        raise NotImplementedError(READ_UNSUPPORTED)

    init_weights_send_group_for_remote_instance = refused
    send_weights_to_remote_instance = refused
    get_weights_by_name = unsupported
    save_remote_model = unsupported
    save_sharded_model = unsupported


class Controls(SchedulerWeightUpdaterManager):
    """Report unsupported operations that the base manager cannot defer to the runner."""

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.memory_saver_adapter, Saver):
            runner = cast(Runner, self.tp_worker.model_runner)
            self.memory_saver_adapter.bind(runner.model, self.flush_cache)

    @override
    def begin_weight_update(
        self, recv_req: BeginWeightUpdateReqInput
    ) -> BeginWeightUpdateReqOutput:
        return BeginWeightUpdateReqOutput(success=False, message=LOAD_UNSUPPORTED)

    @override
    def end_weight_update(self, recv_req: EndWeightUpdateReqInput) -> EndWeightUpdateReqOutput:
        return EndWeightUpdateReqOutput(success=False, message=LOAD_UNSUPPORTED)

    @override
    def update_weights_from_tensor(
        self, recv_req: UpdateWeightsFromTensorReqInput
    ) -> UpdateWeightsFromTensorReqOutput:
        return UpdateWeightsFromTensorReqOutput(success=False, message=LOAD_UNSUPPORTED)

    @override
    # SGLang annotates a tuple but dispatches the request's output struct.
    def update_weights_from_distributed(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, recv_req: UpdateWeightsFromDistributedReqInput
    ) -> UpdateWeightsFromDistributedReqOutput:
        return UpdateWeightsFromDistributedReqOutput(success=False, message=LOAD_UNSUPPORTED)

    @override
    def get_weights_by_name(self, recv_req: GetWeightsByNameReqInput) -> GetWeightsByNameReqOutput:
        # The reply holds only the parameter, so the reason goes to the log.
        logging.getLogger(__name__).warning("Weight lookup refused: %s", READ_UNSUPPORTED)
        return GetWeightsByNameReqOutput(parameter=None)
