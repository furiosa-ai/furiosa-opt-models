"""Install the plugin into SGLang: its model configurations, the attention backends deterministic
inference takes, its response encoder, its host-pool strategy, and each SGLang function it replaces
or precedes, beside the reason."""


def register() -> None:
    """Register extensions before SGLang starts its workers."""
    from collections.abc import Callable
    from typing import cast

    import torch
    from fastapi.encoders import ENCODERS_BY_TYPE
    from fastapi.responses import Response
    from sglang.srt.configs.linear_attn_model_registry import (
        LinearAttnModelSpec,
        register_linear_attn_model,
    )
    from sglang.srt.managers.scheduler_components.weight_updater import (
        SchedulerWeightUpdaterManager,
    )
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import register_stack_strategy
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.server_args import (
        ServerArgs,
        add_deterministic_attention_backend_choices,
        add_radix_supported_deterministic_attention_backend_choices,
    )
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
    from transformers import AutoConfig

    from furiosa_opt_sglang import speculative
    from furiosa_opt_sglang.configuration import ASRConfig, TTSConfig
    from furiosa_opt_sglang.encoder import (
        allow_encoder_disaggregation,
        load_encoder_model,
        preprocess_media,
    )
    from furiosa_opt_sglang.generation import Sampled
    from furiosa_opt_sglang.offload import Strategy
    from furiosa_opt_sglang.paging import assign
    from furiosa_opt_sglang.recurrent import BambaConfig, Config, Mamba2Config
    from furiosa_opt_sglang.request import render, validate_request
    from furiosa_opt_sglang.residency import Adapter
    from furiosa_opt_sglang.serving import (
        initialize_speech_tokenizer,
        respond_to_speech_health,
        speech,
    )
    from furiosa_opt_sglang.speculative.standalone import pinned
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

    # SGLang stacks pooled tensors before HTTP serialization and exposes no response encoder hook.
    ENCODERS_BY_TYPE[torch.Tensor] = cast(
        "Callable[[torch.Tensor], list[float]]", torch.Tensor.tolist
    )
    # Transformers and SGLang leave their registries' entry parameters untyped.
    configure = cast("Callable[..., None]", AutoConfig.register)
    install = cast("Callable[..., None]", HookRegistry.register)
    for config in (ASRConfig, TTSConfig):
        configure(config.model_type, config, exist_ok=True)

    # ModelConfig needs a registry entry, while the replacement worker loads this architecture
    # directly with the engine and never instantiates SGLang's marker module.
    ModelRegistry.register("furiosa_opt_sglang.models", overwrite=True)
    # SGLang has no speech-generation route; its TokenizerManager remains the request transport.
    from sglang.srt.entrypoints import http_server

    if not any(
        getattr(route, "path", None) == "/v1/audio/speech" for route in http_server.app.routes
    ):
        http_server.app.add_api_route(
            "/v1/audio/speech",
            speech,
            methods=["POST"],
            response_class=Response,
            name="openai_v1_audio_speech",
        )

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
        # The engine executes the scheduled batches.
        ("sglang.srt.managers.tp_worker.TpModelWorker", HookType.REPLACE, Worker),
        # SGLang's EPD service keeps preprocessing, caching and transport; the engine runs a
        # registered media encoder through its model-specific processor adapter.
        (
            "sglang.srt.disaggregation.encoder.server.load_model",
            HookType.AROUND,
            load_encoder_model,
        ),
        # SGLang's EPD allowlist can lag the architectures exposed through engine adapters.
        (
            "sglang.srt.arg_groups.pd_disaggregation_hook.handle_encoder_disaggregation",
            HookType.AROUND,
            allow_encoder_disaggregation,
        ),
        # A model adapter can replace SGLang's generic media preprocessing when its processor
        # defines a different input or output-row contract.
        (
            "sglang.srt.disaggregation.encoder.preprocessor.EncoderPreprocessor.process_mm_items",
            HookType.AROUND,
            preprocess_media,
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
        # TTS reference audio is prepared by the speech worker; scheduling uses its tokenizer.
        (
            "sglang.srt.managers.tokenizer_manager.TokenizerManager.init_tokenizer_and_processor",
            HookType.AROUND,
            initialize_speech_tokenizer,
        ),
        # A TTS health probe has no reference voice; require a live scheduler heartbeat instead.
        (
            "sglang.srt.managers.scheduler.Scheduler.process_input_requests",
            HookType.BEFORE,
            respond_to_speech_health,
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
        # SGLang reads a draft's config without the draft's revision to resolve its algorithm.
        (
            "sglang.srt.arg_groups.speculative_hook.handle_speculative_decoding",
            HookType.AROUND,
            pinned,
        ),
        # Watermarking keeps every other check SGLang makes of its options.
        (
            "sglang.srt.arg_groups.validation_hook.check_watermark_server_args",
            HookType.AROUND,
            watermark,
        ),
    ):
        install(target, function, kind)
