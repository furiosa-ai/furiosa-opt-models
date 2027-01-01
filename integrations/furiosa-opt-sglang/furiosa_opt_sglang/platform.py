"""SGLang platform that keeps framework tensors on the host and refuses options the plugin does not
serve."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, final

from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from typing_extensions import override

from furiosa_opt_sglang import Refused
from furiosa_opt_sglang.decoder import config as decoder
from furiosa_opt_sglang.decoder.config import refuse

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs
    from transformers import PretrainedConfig


@final
class Platform(SRTPlatform):
    """Use CPU tensor operations for framework scheduling, not for model execution."""

    # Out of tree: SGLang takes memory capacity from this class instead of probing the host.
    _enum = PlatformEnum.OOT
    # Names the platform in SGLang's record of the server defaults it applied.
    device_name = "furiosa"
    # Framework tensors are torch CPU tensors; SGLang's process groups use gloo for this type.
    device_type = "cpu"

    @override
    def get_device(self, device_id: int = 0) -> str:
        # An unset `--device` resolves to this name, which keeps framework tensors on the host.
        return "cpu"

    @override
    def get_device_total_memory(self, device_id: int = 0) -> int:
        # SGLang sizes memory-dependent defaults from it; framework tensors live in host memory.
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")

    @override
    def apply_server_args_defaults(self, server_args: ServerArgs) -> None:
        # Refuses options the plugin does not serve and pins the scheduling the engine requires.
        from sglang.srt.arg_groups.model_override_base import model_config_of

        from furiosa_opt_sglang.encoder import config as encoder

        decoder.refuse_unserved(server_args)
        disaggregation_mode = getattr(
            server_args.disaggregation_mode, "value", server_args.disaggregation_mode
        )
        disaggregation = disaggregation_mode != "null"
        if disaggregation:
            decoder.refuse(decoder.DISAGGREGATION, server_args)
            backend = getattr(
                server_args.disaggregation_transfer_backend,
                "value",
                server_args.disaggregation_transfer_backend,
            )
            if backend == "nixl" and server_args.enable_pd_role_switch:
                raise Refused(
                    "enable_pd_role_switch",
                    "requires Mooncake because SGLang NIXL has no role-switch teardown hook",
                )
            if backend == "mooncake" and os.environ.get("MC_FORCE_TCP") != "1":
                raise Refused(
                    "disaggregation_transfer_backend",
                    "requires SGLang Mooncake TCP: RNGD-pinned staging is not Mooncake RDMA memory",
                )
            from sglang.srt.environ import envs

            if not envs.SGLANG_DISAGG_STAGING_BUFFER.get():
                raise Refused(
                    "SGLANG_DISAGG_STAGING_BUFFER",
                    "requires bounded engine cache staging for prefill/decode transfers",
                )
        speculation = decoder.speculation(server_args)
        speculative = speculation is not None
        raw: dict[str, Any] = server_args._raw_input
        # One scheduler drives every chip of a split model, which SGLang's ranks would each load
        # whole, so each data-parallel replica starts that many chips past the last one.
        tensor: int = raw.get("tp_size") or 1
        if server_args.encoder_only:
            refuse(encoder.ENCODER_ONLY, server_args)
        server_args.gpu_id_step = tensor
        server_args.tp_size = 1
        # The engine allocates each chip's cache whole, so a model split over chips needs the
        # headroom vLLM's default utilization leaves; an operator's fraction stays.
        if raw.get("mem_fraction_static") is None:
            server_args.mem_fraction_static = 0.9
        server_args.device = "cpu"
        server_args.dtype = "bfloat16"
        model_config = model_config_of(server_args)
        # The engine refuses from the config alone, before a scheduler starts or a weight downloads,
        # what the scheduler's load of these options would.
        if server_args.encoder_only:
            encoder.verify(model_config)
        else:
            loads = decoder.options(
                model_config,
                tensor,
                server_args.kv_cache_dtype,
                deterministic=server_args.enable_deterministic_inference or speculative,
                quantization=server_args.quantization,
            )
            decoder.verify_checkpoint(model_config, loads, "model_path")
        if speculation == "STANDALONE":
            decoder.verify_draft(server_args, tensor)
        hf_config: PretrainedConfig = model_config.hf_config
        model_type = hf_config.model_type
        quantization_config = getattr(hf_config, "quantization_config", None) or {}
        if (
            model_type == "llama"
            and quantization_config.get("format") == "naive-quantized"
            and not server_args.disable_radix_cache
        ):
            raise Refused(
                "disable_radix_cache",
                "requires --disable-radix-cache for Llama 3.1 FP8 dynamic",
            )
        state = model_type in ("mamba", "mamba2", "bamba")
        if disaggregation and state:
            raise Refused(
                "disaggregation_mode",
                "requires a full-history attention cache without recurrent state",
            )
        if state:
            refuse(decoder.RECURRENT, server_args)
        if server_args.enable_hierarchical_cache:
            refuse(decoder.HIERARCHICAL, server_args)
        server_args.page_size = 1 if state else 16
        # A generation step returns before the device ends it; recurrent state, embeddings and
        # verified drafts are read back within the step, so overlapping only delays their results.
        server_args.disable_overlap_schedule = (
            server_args.disable_overlap_schedule
            or speculative
            or state
            or not model_config.is_generation
            or disaggregation_mode == "prefill"
            or (disaggregation and server_args.enable_pd_role_switch)
        )
        # Prompt chunks share a step with decode rows, so long prompts neither stall them nor wait
        # for a prefill wave; a speculative step verifies decode rows only.
        server_args.enable_mixed_chunk = (
            model_config.is_generation and not state and not speculative
        )
        server_args.disable_cuda_graph = True
        server_args.disable_piecewise_cuda_graph = True
        server_args.sampling_backend = "pytorch"
