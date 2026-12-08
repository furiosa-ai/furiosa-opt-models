"""Install the plugin into SGLang: its model configurations, the attention backends deterministic
inference takes, its response encoder, its host-pool strategy, and each SGLang function it replaces
or precedes, beside the reason."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast


def select_transfer_manager(
    original: Callable[..., object], transfer_backend: object, class_type: object
) -> object:
    """Select engine adapters while retaining SGLang's native transfer backend."""
    result = original(transfer_backend, class_type)
    backend = getattr(transfer_backend, "value", None)
    kind = getattr(class_type, "value", None)
    if backend == "nixl":
        from furiosa_opt_sglang.nixl import FuriosaNixlKVManager, FuriosaNixlKVReceiver

        return {"manager": FuriosaNixlKVManager, "receiver": FuriosaNixlKVReceiver}.get(
            kind, result
        )
    if backend == "mooncake":
        from furiosa_opt_sglang.mooncake_transfer import (
            FuriosaMooncakeKVManager,
            FuriosaMooncakeKVReceiver,
        )

        return {"manager": FuriosaMooncakeKVManager, "receiver": FuriosaMooncakeKVReceiver}.get(
            kind, result
        )
    return result


def attach_transfer_manager(
    original: Callable[..., object], owner: object, *args: object, **kwargs: object
) -> object:
    """Attach the engine cache after either native transfer manager initializes."""
    manager = original(owner, *args, **kwargs)
    from furiosa_opt_sglang.cache import Cache
    from furiosa_opt_sglang.mooncake_transfer import FuriosaMooncakeKVManager
    from furiosa_opt_sglang.nixl import FuriosaNixlKVManager

    if isinstance(manager, (FuriosaNixlKVManager, FuriosaMooncakeKVManager)):
        cache = getattr(owner, "token_to_kv_pool", None)
        if not isinstance(cache, Cache):
            raise TypeError("SGLang transfer adapter requires the engine-owned token cache")
        manager.attach_cache(cache)
    return manager


def register() -> None:
    """Register extensions before SGLang starts its workers."""
    import torch
    from fastapi.encoders import ENCODERS_BY_TYPE
    from sglang.srt.configs.linear_attn_model_registry import (
        LinearAttnModelSpec,
        register_linear_attn_model,
    )
    from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput
    from sglang.srt.managers.scheduler_components.weight_updater import (
        SchedulerWeightUpdaterManager,
    )
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import register_stack_strategy
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.server_args import (
        ServerArgs,
        add_deterministic_attention_backend_choices,
        add_radix_supported_deterministic_attention_backend_choices,
    )
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
    from transformers import AutoConfig

    from furiosa_opt_sglang import speculative
    from furiosa_opt_sglang.generation import Sampled
    from furiosa_opt_sglang.offload import Strategy
    from furiosa_opt_sglang.paging import assign
    from furiosa_opt_sglang.recurrent import BambaConfig, Config, Mamba2Config
    from furiosa_opt_sglang.request import render, validate_request
    from furiosa_opt_sglang.residency import Adapter, transfer_managers
    from furiosa_opt_sglang.staging import (
        _MOONCAKE_SEGMENT_FRAME_INDEX,
        _NIXL_SEGMENT_FRAME_INDEX,
        EngineDecodeStagingHandler,
        parse_staging_registration,
    )
    from furiosa_opt_sglang.weights import Controls
    from furiosa_opt_sglang.worker import Worker

    def unbound(*, device: str) -> None:
        _ = device

    def watermark(check: Callable[[object], None], arguments: ServerArgs) -> None:
        # SGLang requires CUDA for its Triton selector; the plugin samples with its torch one.
        # The check reads the last declaration of each option first.
        class Cuda:
            def __getattr__(self, name: str) -> object:
                if name == "_resolved_overrides":
                    declared = getattr(arguments, name, None) or ()
                    return [*declared, ("furiosa", {"device": "cuda"})]
                return getattr(arguments, name)

        check(Cuda())

    def speculation(_algorithm: object, _server_args: ServerArgs) -> type[speculative.Worker]:
        return speculative.Worker

    def collect(_scheduler: object, _batch: object, result: object) -> None:
        if isinstance(result, Sampled):
            result.collect()

    def saver(
        create: Callable[[bool], TorchMemorySaverAdapter], enable: bool
    ) -> TorchMemorySaverAdapter:
        return Adapter() if enable else create(False)

    def check_transfer_staging(
        updater: SchedulerWeightUpdaterManager, request: ReleaseMemoryOccupationReqInput
    ) -> None:
        """Refuse upstream queue teardown while an adapter still owns staging pages."""
        tags = request.tags
        if tags and "kv_cache" not in tags:
            return
        for manager in transfer_managers(updater):
            check = getattr(manager, "ensure_staging_quiescent", None)
            if check is not None:
                check()

    def nixl_staging_registration(original, cls, message):
        return parse_staging_registration(
            original, cls, message, segment_frame_index=_NIXL_SEGMENT_FRAME_INDEX
        )

    def mooncake_staging_registration(original, cls, message):
        return parse_staging_registration(
            original, cls, message, segment_frame_index=_MOONCAKE_SEGMENT_FRAME_INDEX
        )

    # SGLang stacks pooled tensors before HTTP serialization and exposes no response encoder hook.
    ENCODERS_BY_TYPE[torch.Tensor] = cast(
        "Callable[[torch.Tensor], list[float]]", torch.Tensor.tolist
    )
    # Transformers and SGLang leave their registries' entry parameters untyped.
    configure = cast("Callable[..., None]", AutoConfig.register)
    install = cast("Callable[..., None]", HookRegistry.register)

    # SGLang schedules a recurrent model's cache only for configurations it knows as linear
    # attention.
    for config, architecture in (
        (Config, "MambaForCausalLM"),
        (Mamba2Config, "Mamba2ForCausalLM"),
        (BambaConfig, "BambaForCausalLM"),
    ):
        configure(config.model_type, config, exist_ok=True)
        register_linear_attn_model(
            LinearAttnModelSpec(
                config_class=config,
                backend_class_name="furiosa_opt_sglang.runner.Attention",
                arch_names=[architecture],
                support_mamba_cache_extra_buffer=False,
            )
        )

    # Deterministic inference takes only the attention backends SGLang lists; the engine replaces
    # the host one SGLang names, and its batch-invariant load reads a cached prefix as it wrote it.
    for add in (
        add_deterministic_attention_backend_choices,
        add_radix_supported_deterministic_attention_backend_choices,
    ):
        add(["intel_amx", "torch_native"])

    # SGLang's hierarchical cache builds the host tier of the engine's token pool by this strategy.
    register_stack_strategy(Strategy())

    manager = f"{SchedulerWeightUpdaterManager.__module__}.{SchedulerWeightUpdaterManager.__name__}"
    for target, kind, function in (
        # Keep native sender/receiver protocols, routing engine KV through bounded staging.
        (
            "sglang.srt.disaggregation.decode.get_kv_class",
            HookType.AROUND,
            select_transfer_manager,
        ),
        (
            "sglang.srt.disaggregation.prefill.get_kv_class",
            HookType.AROUND,
            select_transfer_manager,
        ),
        (
            "sglang.srt.disaggregation.decode.DecodePreallocQueue._init_kv_manager",
            HookType.AROUND,
            attach_transfer_manager,
        ),
        (
            "sglang.srt.disaggregation.prefill.PrefillBootstrapQueue._init_kv_manager",
            HookType.AROUND,
            attach_transfer_manager,
        ),
        (
            "sglang.srt.disaggregation.nixl.conn.KVArgsRegisterInfo.from_zmq",
            HookType.AROUND,
            nixl_staging_registration,
        ),
        (
            "sglang.srt.disaggregation.mooncake.conn.KVArgsRegisterInfo.from_zmq",
            HookType.AROUND,
            mooncake_staging_registration,
        ),
        (
            "sglang.srt.disaggregation.common.staging_handler.DecodeStagingHandler",
            HookType.REPLACE,
            EngineDecodeStagingHandler,
        ),
        # The engine executes the scheduled batches.
        ("sglang.srt.managers.tp_worker.TpModelWorker", HookType.REPLACE, Worker),
        # SGLang's speculative workers run torch draft models; the engine drafts and verifies.
        (
            "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.create_worker",
            HookType.REPLACE,
            speculation,
        ),
        # SGLang writes a step's cache slots to the request table with a Triton kernel unless its
        # own CPU kernels are installed; the table lives on the host.
        ("sglang.srt.mem_cache.allocation.assign_req_to_token_pool_func", HookType.REPLACE, assign),
        # A request with inputs the plugin does not serve is refused before tokenization.
        (
            "sglang.srt.managers.tokenizer_manager.TokenizerManager._validate_one_request",
            HookType.BEFORE,
            validate_request,
        ),
        # A rerank query and document render through the checkpoint's chat template.
        (
            "sglang.srt.entrypoints.openai.serving_rerank._render_jinja_chat_template",
            HookType.REPLACE,
            render,
        ),
        # SGLang binds the scheduler's threads to a NUMA node for a model that runs on the CPU;
        # the engine runs this one, so they stay unbound.
        ("sglang.srt.distributed.bootstrap._bind_threads_if_cpu", HookType.REPLACE, unbound),
        # An overlapped generation step's tokens are collected before SGLang reads its result.
        ("sglang.srt.managers.scheduler.Scheduler.process_batch_result", HookType.BEFORE, collect),
        # The engine, not torch's allocator, holds the device memory the memory saver releases.
        (
            "sglang.srt.utils.torch_memory_saver_adapter.TorchMemorySaverAdapter.create",
            HookType.AROUND,
            saver,
        ),
        (manager, HookType.REPLACE, Controls),
        (f"{manager}.release_memory_occupation", HookType.BEFORE, check_transfer_staging),
        # Watermarking keeps every other check SGLang makes of its options.
        (
            "sglang.srt.arg_groups.validation_hook.check_watermark_server_args",
            HookType.AROUND,
            watermark,
        ),
    ):
        install(target, function, kind)
