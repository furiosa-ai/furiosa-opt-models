"""vLLM platform that keeps framework tensors on the host and refuses configurations the plugin
does not serve."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, ClassVar, final

import psutil
import torch
from typing_extensions import override
from vllm.platforms import interface

import furiosa_opt_models as engine
from furiosa_opt_vllm import bindings, config
from furiosa_opt_vllm.decoder import config as decoder
from furiosa_opt_vllm.decoder.config import offloading, request

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig


@final
class Platform(interface.Platform):
    """vLLM platform for RNGD: host tensors, the plugin worker and no attention backend."""

    _enum: interface.PlatformEnum = interface.PlatformEnum.OOT
    # vLLM's process groups place their tensors on this torch device; framework tensors are on
    # the host.
    device_name: str = "cpu"
    device_type: str = "furiosa"
    # PyTorch needs a fallback dispatch key because RNGD has no registered backend.
    dispatch_key: str = "CPU"
    ray_device_key: str = ""
    # The runtime's mask of the chips a process may open, which vLLM's local ranks index.
    device_control_env_var: str = "FURIOSA_VISIBLE_CHIPS"
    # Whether the configured decoder draws tokens on the device: vLLM validates a request without
    # the configuration.
    draws: ClassVar[bool] = False

    @classmethod
    @override
    def pre_register_and_update(cls, parser: FlexibleArgumentParser | None = None) -> None:
        from vllm.model_executor.models import ModelRegistry

        ModelRegistry.register_model(bindings.HYBRID, "furiosa_opt_vllm.decoder.cache:Hybrid")

    @classmethod
    @override
    def get_device_name(cls, device_id: int = 0) -> str:
        return "rngd"

    @classmethod
    @override
    def get_current_memory_usage(cls, device: torch.device | str | int | None = None) -> int:
        # Framework tensors and streamed host sources use process memory. The engine accounts
        # for its NPU allocations separately, on the context owning those chips.
        return psutil.Process().memory_info().rss

    @classmethod
    @override
    def device_id_to_physical_device_id(cls, device_id: int) -> int:
        if interface.get_assigned_physical_gpu_ids() is not None:
            # A worker publishes the chips vLLM assigned its replica, whose ranks index them.
            return super().device_id_to_physical_device_id(device_id)
        pes = range(engine.Placement.PE_COUNT)
        return engine.Placement.visible([device_id], pes).chips[0]

    @override
    def uses_host_device_handling(self) -> bool:
        return True

    @classmethod
    @override
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        # Host-side sampling runs torch CPU kernels on OpenMP, whose thread pool does not survive a
        # fork: a forked engine core would crash in its first parallel region.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        # Its idle threads sleep instead of spinning on the cores the scheduler and server use.
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        if vllm_config.speculative_config is not None:
            # Proposers draft from each step's accepted tokens on the host, so steps never overlap.
            vllm_config.scheduler_config.async_scheduling = False
        decoder.fill(vllm_config)
        _ = config.Section.parse(vllm_config)
        if (transfer := offloading.offloading_transfer(vllm_config)) is not None:
            vllm_config.kv_transfer_config = transfer
            # vLLM derives its own connector's config after this check, from a size it still sees.
            vllm_config.cache_config.kv_offloading_size = None
        config.refuse_unserved(vllm_config)
        decoder.refuse_unserved(vllm_config)
        if vllm_config.speculative_config is not None:
            # Its proposers need the platform that vLLM is resolving as this module loads.
            from furiosa_opt_vllm.decoder.speculative import speculative

            _ = speculative(vllm_config)
        # One process drives every chip of a replica; vLLM would start a process per rank.
        parallel_config.distributed_executor_backend = "uni"
        if not vllm_config.cache_config.user_specified_block_size:
            # The engine's paged attention caches take 16 positions a block.
            vllm_config.cache_config.block_size = 16
        if model_config:
            if model_config.multimodal_config is not None:
                # The engine's encoders take pixels the host's processor normalized.
                model_config.multimodal_config.mm_device_do_normalize = False
            if model_config.hf_text_config.model_type in bindings.RECURRENT:
                vllm_config.cache_config.mamba_cache_dtype = "float32"
                vllm_config.cache_config.mamba_ssm_cache_dtype = "float32"
            if vllm_config.is_mm_encoder_only:
                from furiosa_opt_vllm.encoder.config import verify

                verify(vllm_config)
            else:
                spec = decoder.verify(vllm_config).spec
                cls.draws = request.draws(spec)
                decoder.fit_context(vllm_config, spec.window)
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "furiosa_opt_vllm.worker.Worker"
        scheduler = vllm_config.scheduler_config
        if scheduler.scheduler_cls is None:
            kind = "AsyncScheduler" if scheduler.async_scheduling else "Scheduler"
            scheduler.scheduler_cls = f"furiosa_opt_vllm.decoder.scheduler.{kind}"

    @classmethod
    @override
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        if (
            vllm_config.model_config
            and vllm_config.model_config.hf_text_config.model_type == bindings.HYBRID_TYPE
        ):
            from vllm.v1.attention.backend import AttentionBackend

            # Indexed rows accept the base backend's unrestricted positive block size.
            cls._align_hybrid_block_size(vllm_config, AttentionBackend)

    @classmethod
    @override
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    @override
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum,
        attn_selector_config: AttentionSelectorConfig,
        num_heads: int | None = None,
    ) -> str:
        raise NotImplementedError(
            "furiosa-opt-vllm runs attention in the engine, so vLLM selects no attention backend"
        )

    @classmethod
    @override
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        raise NotImplementedError(
            "furiosa-opt-vllm sizes KV through Worker.determine_available_memory"
        )

    @classmethod
    @override
    def is_pin_memory_available(cls) -> bool:
        return False

    @override
    def is_sleep_mode_available(self) -> bool:
        # The worker drops and loads the engine's weights and cache; vLLM's allocator holds neither.
        return True

    @classmethod
    @override
    def num_compute_units(cls, device_id: int = 0) -> int:
        # vLLM's sampler kernels size their grids by this; they run on the host's threads.
        return torch.get_num_threads()

    @classmethod
    @override
    def set_device(cls, device: torch.device) -> None:
        # The model runner opens the device when loading the model.
        pass

    @classmethod
    @override
    def manual_seed_all(cls, seed: int) -> None:
        # The device draws no random numbers; vLLM seeds the host generators that sampling uses.
        pass

    @classmethod
    @override
    def validate_request(
        cls, processed_inputs: EngineInput, params: SamplingParams | PoolingParams
    ) -> None:
        request.validate_request(processed_inputs, params, draws=cls.draws)
