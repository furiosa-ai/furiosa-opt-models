"""Install the plugin into SGLang: its model configurations, the attention backends deterministic
inference takes, its response encoder, its host-pool strategy, and each SGLang function it replaces
or precedes, beside the reason."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, assert_never

if TYPE_CHECKING:
    from sglang.srt.entrypoints.openai.protocol import RerankContent


def render(
    chat_template: str,
    *,
    query: RerankContent,
    document: RerankContent,
    instruct: str | None,
) -> str:
    """Render a rerank query and document through the checkpoint's chat template.

    The checkpoint templates read `query` and `document` roles and an optional system instruction,
    unlike SGLang's generic renderer, so the plugin replaces it."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def text(content: RerankContent) -> str:
        match content:
            case str():
                return content
            case list():
                return "".join(part.text for part in content if part.type == "text")
            case _:
                assert_never(content)

    messages = [
        {"role": role, "content": text(content)}
        for role, content in [("query", query), ("document", document)]
    ]
    if instruct:
        messages.insert(0, {"role": "system", "content": instruct})
    return (
        ImmutableSandboxedEnvironment()
        .from_string(chat_template)
        .render(messages=messages, **({"instruct": instruct} if instruct else {}))
    )


def select_transfer_manager(
    original: Callable[..., object], transfer_backend: object, class_type: object
) -> object:
    """Select the engine's cache adapter while leaving SGLang's sender/control code intact."""
    result = original(transfer_backend, class_type)
    backend = getattr(transfer_backend, "value", None)
    kind = getattr(class_type, "value", None)
    if backend == "nixl":
        from furiosa_opt_sglang.disaggregation.nixl import (
            FuriosaNixlKVManager,
            FuriosaNixlKVReceiver,
        )

        return {"manager": FuriosaNixlKVManager, "receiver": FuriosaNixlKVReceiver}.get(
            kind, result
        )
    if backend == "mooncake":
        from furiosa_opt_sglang.disaggregation.mooncake import (
            FuriosaMooncakeKVManager,
            FuriosaMooncakeKVReceiver,
        )

        return {"manager": FuriosaMooncakeKVManager, "receiver": FuriosaMooncakeKVReceiver}.get(
            kind, result
        )
    return result


def transfer_buf_infos(original: Callable[..., object], pool: object) -> object:
    """Describe engine cache pages without exposing their device addresses to SGLang."""
    from furiosa_opt_sglang.decoder.cache import Cache

    if isinstance(pool, Cache):
        return [], [], pool.transfer_item_lens()
    return original(pool)


def attach_transfer_manager(
    original: Callable[..., object], owner: object, *args: object, **kwargs: object
) -> object:
    """Bind the manager to the engine cache after SGLang constructs its native manager."""
    if getattr(owner, "draft_token_to_kv_pool", None) is not None:
        raise NotImplementedError(
            "SGLang disaggregation does not transfer a separate draft KV pool"
        )
    manager = original(owner, *args, **kwargs)
    from furiosa_opt_sglang.decoder.cache import Cache
    from furiosa_opt_sglang.disaggregation.mooncake import FuriosaMooncakeKVManager
    from furiosa_opt_sglang.disaggregation.nixl import FuriosaNixlKVManager

    if isinstance(manager, (FuriosaNixlKVManager, FuriosaMooncakeKVManager)):
        cache = getattr(owner, "token_to_kv_pool", None)
        if not isinstance(cache, Cache):
            raise TypeError("SGLang transfer adapter requires the engine-owned token cache")
        manager.attach_cache(cache)
    return manager


def register() -> None:
    """Install the plugin before SGLang starts its workers."""
    import torch
    from fastapi.encoders import ENCODERS_BY_TYPE
    from sglang.srt.configs.linear_attn_model_registry import (
        LinearAttnModelSpec,
        register_linear_attn_model,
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

    from furiosa_opt_sglang.decoder import speculative
    from furiosa_opt_sglang.decoder.cache import BambaConfig, Mamba2Config, MambaConfig, assign
    from furiosa_opt_sglang.decoder.cache.offload import Strategy
    from furiosa_opt_sglang.decoder.config import validate_request
    from furiosa_opt_sglang.decoder.inputs import Sampled
    from furiosa_opt_sglang.decoder.runner import Controls, Saver
    from furiosa_opt_sglang.disaggregation.staging import EngineDecodeStagingHandler
    from furiosa_opt_sglang.encoder import config as encoder
    from furiosa_opt_sglang.encoder import runner
    from furiosa_opt_sglang.worker import Worker

    def unbound(**_: object) -> None:
        pass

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
        return Saver() if enable else create(False)

    # SGLang stacks pooled tensors before HTTP serialization and exposes no response encoder hook.
    ENCODERS_BY_TYPE[torch.Tensor] = torch.Tensor.tolist

    # SGLang schedules a recurrent model's cache only for configurations it knows as linear
    # attention.
    for config, architecture in (
        (MambaConfig, "MambaForCausalLM"),
        (Mamba2Config, "Mamba2ForCausalLM"),
        (BambaConfig, "BambaForCausalLM"),
    ):
        AutoConfig.register(config.model_type, config, exist_ok=True)
        register_linear_attn_model(
            LinearAttnModelSpec(
                config_class=config,
                backend_class_name="furiosa_opt_sglang.decoder.cache.Attention",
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

    for target, kind, function in (
        # SGLang owns the prefill/decode protocol; the adapter replaces only its cache manager.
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
            "sglang.srt.disaggregation.decode.get_kv_transfer_buf_infos",
            HookType.AROUND,
            transfer_buf_infos,
        ),
        (
            "sglang.srt.disaggregation.prefill.get_kv_transfer_buf_infos",
            HookType.AROUND,
            transfer_buf_infos,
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
            "sglang.srt.disaggregation.common.staging_handler.DecodeStagingHandler",
            HookType.REPLACE,
            EngineDecodeStagingHandler,
        ),
        # The engine executes the scheduled batches.
        ("sglang.srt.managers.tp_worker.TpModelWorker", HookType.REPLACE, Worker),
        # SGLang's EPD service keeps preprocessing, caching and transport; the engine runs a
        # registered media encoder through its model-specific processor adapter.
        (
            "sglang.srt.disaggregation.encoder.server.load_model",
            HookType.AROUND,
            runner.load,
        ),
        # SGLang's EPD allowlist can lag the architectures exposed through engine adapters.
        (
            "sglang.srt.arg_groups.pd_disaggregation_hook.handle_encoder_disaggregation",
            HookType.AROUND,
            encoder.allow,
        ),
        # A model adapter can replace SGLang's generic media preprocessing when its processor
        # defines a different input or output-row contract.
        (
            "sglang.srt.disaggregation.encoder.preprocessor.EncoderPreprocessor.process_mm_items",
            HookType.AROUND,
            runner.preprocess,
        ),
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
        # The scheduler answers the weight updates that never reach a runner.
        (
            "sglang.srt.managers.scheduler_components.weight_updater.SchedulerWeightUpdaterManager",
            HookType.REPLACE,
            Controls,
        ),
        # SGLang reads a draft's config without the draft's revision to resolve its algorithm.
        (
            "sglang.srt.arg_groups.speculative_hook.handle_speculative_decoding",
            HookType.AROUND,
            speculative.pinned,
        ),
        # Watermarking keeps every other check SGLang makes of its options.
        (
            "sglang.srt.arg_groups.validation_hook.check_watermark_server_args",
            HookType.AROUND,
            watermark,
        ),
    ):
        HookRegistry.register(target, function, kind)
