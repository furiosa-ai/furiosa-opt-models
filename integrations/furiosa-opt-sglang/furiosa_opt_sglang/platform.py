"""SGLang platform that keeps framework tensors on the host and refuses options the plugin does not
serve."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, final

from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from typing_extensions import override

from furiosa_opt_sglang import config
from furiosa_opt_sglang.bindings import GATED_DELTA, RECURRENT
from furiosa_opt_sglang.decoder import config as decoder
from furiosa_opt_sglang.decoder.config import cache, drafting

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs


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

        config.refuse_unserved(server_args)
        drafting.refuse_unserved(server_args)
        speculation = drafting.speculation(server_args)
        speculative = speculation is not None
        raw: dict[str, Any] = server_args._raw_input
        # One scheduler drives every chip of a split model, which SGLang's ranks would each load
        # whole, so each data-parallel replica starts that many chips past the last one.
        tensor: int = raw.get("tp_size") or 1
        if server_args.encoder_only:
            config.refuse(encoder.ENCODER_ONLY, server_args)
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
        page = None
        if server_args.encoder_only:
            encoder.verify(model_config)
        else:
            decoder.verify_prefixes(server_args, model_config)
            loads = decoder.options(
                model_config,
                tensor,
                server_args.kv_cache_dtype,
                deterministic=server_args.enable_deterministic_inference or speculative,
                quantization=server_args.quantization,
            )
            spec = decoder.verify_checkpoint(model_config, loads, "model_path")
            page = spec.cache[0].block_size
        if speculation == "STANDALONE":
            decoder.verify_draft(server_args, tensor)
        state = model_config.hf_config.model_type in RECURRENT
        if state:
            config.refuse(cache.RECURRENT, server_args)
        gated = model_config.hf_config.model_type in GATED_DELTA
        if gated:
            config.refuse(cache.GATED_DELTA, server_args)
            # The engine loads these checkpoints without their vision tower, which SGLang would warm
            # up with an image.
            server_args.enable_multimodal = False
        if server_args.enable_hierarchical_cache:
            config.refuse(cache.HIERARCHICAL, server_args)
        server_args.page_size = page if gated else 1 if state else 16
        # A generation step returns before the device ends it; recurrent state, embeddings and
        # verified drafts are read back within the step, so overlapping only delays their results.
        server_args.disable_overlap_schedule = (
            server_args.disable_overlap_schedule
            or speculative
            or state
            or not model_config.is_generation
        )
        # Prompt chunks share a step with decode rows, so long prompts neither stall them nor wait
        # for a prefill wave; a speculative step verifies decode rows only, and a gated-delta
        # decoder runs a prompt fast only in chunks of its own length.
        server_args.enable_mixed_chunk = (
            model_config.is_generation and not state and not gated and not speculative
        )
        server_args.disable_cuda_graph = True
        server_args.disable_piecewise_cuda_graph = True
        server_args.sampling_backend = "pytorch"
