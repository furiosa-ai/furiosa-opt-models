"""SGLang's model runner over a decoder, and SGLang's controls of the decoder's weights.

- `Decoder` keeps its weights in one state: `Active` on the device, or asleep, `Staged` in host
  memory under `--enable-weights-cpu-backup` and `Stored` in the checkpoint's files otherwise.
- A served decoder caches every layer in one paged group of full-history attention, which SGLang's
  token pool pages as one pool.
- `Module` is SGLang's model object over a `Decoder`. `Causal` generates with its greedy tokens, and
  `Pooling` pools the hidden rows or label scores its calls return.
- `Saver` releases and restores the module's memory by SGLang's tags. Weights that come back from
  the files may differ from those the cached rows were computed with, so releasing them also flushes
  SGLang's cache, as its own weight updates do.
- The engine loads weights from a checkpoint's files only and reads none back, so `Updater`,
  `Exporter` and `Controls` refuse every other weight update or export with that reason.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, NoReturn, TypeAlias, TypeVar, assert_never, final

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
from furiosa_opt_sglang import Refused, refusing
from furiosa_opt_sglang.checkpoint import Source
from furiosa_opt_sglang.decoder.cache import (
    RELEASED,
    Allocator,
    Attention,
    Cache,
    Pages,
    Requests,
    budget,
)
from furiosa_opt_sglang.decoder.config import options, root, speculation
from furiosa_opt_sglang.decoder.inputs import Inputs, Sampled, Token, forward
from furiosa_opt_sglang.decoder.speculative import Corpus
from furiosa_opt_sglang.decoder.speculative.drafter import Drafter

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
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
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    from furiosa_opt_sglang.checkpoint import Location
    from furiosa_opt_sglang.decoder.config import Options

    M = TypeVar("M")
    # The engine's decoder roots, which differ in what their calls return.
    Root: TypeAlias = engine.CausalLM[M] | engine.Decoder[M] | engine.Classifier[M]

# TODO: Support tensor updates once the engine can load weights from host tensors.
LOAD_UNSUPPORTED: Final = "the engine has no API to load weights from host tensors"
READ_UNSUPPORTED: Final = "the engine has no API to read device weights"


@dataclass(frozen=True, slots=True)
class Stored:
    """Weights in the checkpoint's files alone."""


@dataclass(frozen=True, slots=True)
class Staged:
    """Weights that host memory keeps, whatever later happens to the files."""

    model: Root[engine.host.Dram]


@dataclass(frozen=True, slots=True)
class Active:
    """Weights on the device, and the state that sleeping leaves them in."""

    model: Root[engine.device.Dram]
    beneath: Stored | Staged


@dataclass(frozen=True, slots=True)
class Decoder:
    """The engine root on a checkpoint's files, where its weights are, the options and checkpoint
    it opens from, the device it runs on, the vocabulary its token IDs index, and the spec of its
    one paged cache."""

    model: Root[engine.host.Storage]
    weights: Stored | Staged | Active
    options: Options
    checkpoint: Location
    device: engine.Device
    vocabulary: int
    cache: engine.decoder.cache.Spec.Paged

    @classmethod
    def load(
        cls,
        model: Root[engine.host.Storage],
        checkpoint: Location,
        device: engine.Device,
        vocabulary: int,
        *,
        options: Options,
        staged: bool = False,
    ) -> Decoder:
        """`checkpoint` loaded for `model` onto `device`, whose token IDs lie below `vocabulary`;
        by way of host memory that keeps the weights if `staged`. `options` are those `model` was
        opened with, which waking and a reload open it again with. Refuses caches other than one
        paged full-history one."""
        match model.spec.cache:
            case [
                engine.decoder.cache.Spec.Paged(window=engine.decoder.cache.Window.Full()) as cache
            ]:
                weights = Staged(model.to_host()) if staged else Stored()
                decoder = cls(model, weights, options, checkpoint, device, vocabulary, cache)
                return decoder.wake() if staged else decoder.reload(model)
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention cache")

    def reopen(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.open(), **self.options)

    @property
    def beneath(self) -> Stored | Staged:
        """Where the weights are once they leave the device."""
        return self.weights.beneath if isinstance(self.weights, Active) else self.weights

    def sleep(self) -> Decoder:
        """This decoder without weights on the device; those host memory keeps stay."""
        return replace(self, weights=self.beneath)

    def wake(self) -> Decoder:
        """This decoder with the weights host memory keeps, else its files', on the device."""
        match self.weights:
            case Stored():
                return self.reload(self.reopen())
            case Staged(model) as staged:
                return replace(self, weights=Active(model.to_device(self.device), staged))
            case Active():
                return self

    def reload(self, source: Root[engine.host.Storage]) -> Decoder:
        """This decoder with the weights of `source` on the device, by way of host memory where it
        keeps weights there. The caller drops an active one first, whose memory the load takes."""
        match self.beneath:
            case Staged():
                return replace(self, weights=Staged(source.to_host())).wake()
            case Stored() as stored:
                return replace(self, weights=Active(source.to_device(self.device), stored))

    @property
    def active(self) -> Root[engine.device.Dram]:
        """The root on the device, which a decoder without weights there refuses."""
        if not isinstance(self.weights, Active):
            raise RuntimeError(RELEASED)
        return self.weights.model

    @property
    def rows(self) -> int:
        """Rows one call runs at most."""
        return self.model.spec.rows

    @property
    def num_labels(self) -> int | None:
        """The labels a sequence classifier scores each kept row on, or None for another root."""
        return self.model.spec.num_labels

    def blocks(self, memory: int, *others: Decoder) -> int:
        """Cache blocks that `memory` bytes a chip hold for this decoder and `others`, which number
        their blocks alike, within the I32 byte offsets a layer addresses its blocks by."""
        specs = [decoder.cache for decoder in (self, *others)]
        fits = memory // sum(spec.total_entry_bytes for spec in specs)
        return min(fits, *(spec.capacity for spec in specs))


@final
class Module(torch.nn.Module):
    """SGLang's model object: the decoder the worker runs scheduled batches on, the token pool that
    holds its cache storage, and the draft model beside it."""

    def __init__(self, decoder: Decoder, pool: Cache, drafter: Drafter | None) -> None:
        super().__init__()
        self.decoder = decoder
        self.pool = pool
        self.drafter = drafter
        # Whether the memory saver released the weights and has not restored them.
        self.asleep = False

    @override
    def forward(self) -> NoReturn:
        # SGLang only inspects this signature; the worker replaces its forward calls.
        raise RuntimeError("the plugin worker executes scheduled batches")

    def release(self, tag: str, flush: Callable[[], bool]) -> None:
        """Release the memory SGLang names `tag`; `flush` drops SGLang's cache."""
        match tag:
            case "kv_cache":
                self.pool.storage = None
            case "weights" if not self.asleep:
                self.decoder = self.decoder.sleep()
                self.asleep = True
                # Woken from the files, the weights may no longer be those the cached rows hold.
                stale = isinstance(self.decoder.weights, Stored) and self.pool.storage is not None
                if stale and not flush():
                    raise RuntimeError("SGLang kept requests while releasing the weights")
            case _:
                # SGLang's `cuda_graph` names no memory of the engine.
                pass

    def wake(self, tag: str) -> None:
        """Restore the memory SGLang names `tag`, if released."""
        match tag:
            case "kv_cache" if self.pool.storage is None:
                self.pool.allocate()
            case "weights" if self.asleep:
                self.decoder = self.decoder.wake()
                self.asleep = False
            case _:
                pass

    def reload(self) -> None:
        """Load the awake weights, a draft model's with the target's, again from the checkpoints'
        files, into the device memory the served ones free first.

        Files that cannot be opened keep the served weights. A failed load leaves the target none on
        the device, and each decoder the ones it staged before."""
        if self.asleep:
            raise RuntimeError("resume the weights first")
        drafter = self.drafter
        source = self.decoder.reopen()
        draft = None if drafter is None else drafter.decoder.reopen()
        # The load takes the served weights' memory: their calls end, then their last reference
        # drops.
        self.decoder.device.synchronize()
        if drafter is not None:
            drafter.decoder.device.synchronize()
        self.decoder = asleep = self.decoder.sleep()
        loaded = asleep.reload(source)
        if drafter is not None and draft is not None:
            try:
                drafter.reload(draft)
            except BaseException:
                # The target's new weights leave with the draft's.
                del loaded
                raise
        self.decoder = loaded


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
        slots = batch.req_pool_indices.tolist()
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


@final
class Saver(_TorchMemorySaverAdapterNoop):
    """SGLang controls admission and tag order; this adapter moves engine storage."""

    # The scheduler builds its adapter before the model; `Controls` binds the two.
    module: Module
    flush: Callable[[], bool]

    @property
    @override
    def enabled(self) -> bool:
        return True

    @override
    def pause(self, tag: str) -> None:
        self.module.release(tag, self.flush)

    @override
    def resume(self, tag: str) -> None:
        self.module.wake(tag)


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
        module: Module = self.get_model()
        path, configured = Path(model_path), get_model().model_path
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
            self.memory_saver_adapter.module = self.tp_worker.model_runner.model
            self.memory_saver_adapter.flush = self.flush_cache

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
