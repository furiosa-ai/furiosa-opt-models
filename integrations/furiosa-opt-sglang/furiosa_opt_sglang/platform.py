"""SGLang platform that keeps framework tensors on the host and refuses options the plugin does not
serve."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Final, Literal, cast, final

from pydantic import Field
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from typing_extensions import override

from furiosa_opt_sglang import Refused
from furiosa_opt_sglang.decoder import options as decoder
from furiosa_opt_sglang.decoder.contracts import (
    CacheDtype,
    Hierarchical,
    Recurrent,
    Served,
    Speculations,
    Standalone,
    Unset,
)

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs
    from transformers import PretrainedConfig


class Requested(Served):
    """The operator's choice of the options the platform pins or the engine replaces; SGLang's
    own defaults for them stand."""

    dtype: Literal["auto", "bfloat16"] = Field(description="requires bfloat16 weights")
    load_format: Literal["auto", "safetensors"] = Field(description="loads safetensors checkpoints")
    device: Literal["cpu"] | None = Field(
        description="keeps framework tensors on the host; omit --device"
    )
    attention_backend: Literal["torch_native"] | None = Field(
        description="runs attention in the engine; omit --attention-backend"
    )
    prefill_attention_backend: Literal["torch_native"] | None = Field(
        description="runs attention in the engine; omit --prefill-attention-backend"
    )
    decode_attention_backend: Literal["torch_native"] | None = Field(
        description="runs attention in the engine; omit --decode-attention-backend"
    )


LORA: Final = "serves no LoRA adapter; omit --enable-lora and --lora-paths"


class Resolved(Served):
    """The options SGLang derived from the operator's flags, among the values the plugin serves."""

    ep_size: Literal[1] = Field(description="requires ep_size=1")
    pp_size: Literal[1] = Field(description="requires pp_size=1")
    nnodes: Literal[1] = Field(description="requires nnodes=1")
    # The platform spaces data-parallel replicas a tensor degree of chips apart.
    gpu_id_step: Literal[1] = Field(description="requires gpu_id_step=1")
    dcp_size: Literal[1] = Field(description="requires dcp_size=1")
    attn_cp_size: Literal[1] = Field(description="requires attn_cp_size=1")
    attn_dp_size: Literal[1] = Field(description="requires attn_dp_size=1")
    enable_lora: Unset = Field(description=LORA)
    lora_paths: Unset = Field(description=LORA)
    # Keep SGLang's method string intact; load resolution checks it against the checkpoint.
    quantization: str | None
    quantization_param_path: Unset = Field(
        description="loads no external quantization parameter file; omit --quantization-param-path"
    )
    enable_hisparse: Unset
    enable_return_hidden_states: Unset
    enable_return_routed_experts: Unset
    enable_return_indexer_topk: Unset
    enable_watermark: Unset = Field(
        description="serves no watermarking, which samples from scores the engine does not return"
    )
    enable_strict_thinking: Unset = Field(
        description="serves no strict thinking, which masks scores the engine does not return"
    )
    dllm_algorithm: Unset
    enable_unified_memory: Unset
    enable_lmcache: Unset
    enable_flexkv: Unset
    enable_unified_cache_external_linker: Unset
    prefill_only_disable_kv_cache: Unset
    # The engine runs registered encoder-only media producers; it serves no other EPD role.
    encoder_only: bool
    language_only: Unset
    # The engine places every weight it loads; SGLang's per-layer embedding offload moves tables of
    # its own model, and its backend and directory options take effect only with it.
    ple_offload_embedding: Unset
    disaggregation_mode: Literal["null"] = Field(description="requires disaggregation_mode=null")
    startup_weight_load_mode: Literal["serial"] = Field(
        description="requires startup_weight_load_mode=serial"
    )
    kv_cache_dtype: CacheDtype = Field(
        description=(
            "names the engine a cache dtype only for --kv-cache-dtype auto, bf16, bfloat16, fp8 "
            "or fp8_e4m3"
        )
    )
    disable_overlap_schedule: bool
    enable_deterministic_inference: bool
    enable_hierarchical_cache: bool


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

        from furiosa_opt_sglang.encoder import admit as encoder

        raw = requested(server_args)
        _ = Requested.parse(raw)
        resolved = Resolved.parse(server_args)
        speculation = Speculations.parse(server_args)
        speculative = speculation is not None
        # One scheduler drives every chip of a split model, as SGLang's would drive one rank;
        # the engine reads the operator's degree, which SGLang's ranks would each load whole.
        # Each data-parallel replica's first chip then lies that many chips past the last one's.
        tensor = cast("int", raw.get("tp_size") or 1)
        if resolved.encoder_only:
            encoder.options(resolved, tensor, speculative=speculative)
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
        hf_config = cast("PretrainedConfig", model_config.hf_config)
        if resolved.encoder_only:
            encoder.verify(model_config)
        else:
            loads = decoder.options(
                model_config,
                tensor,
                resolved.kv_cache_dtype,
                deterministic=resolved.enable_deterministic_inference or speculative,
                quantization=resolved.quantization,
            )
            decoder.verify_checkpoint(model_config, loads, "model_path")
        if isinstance(speculation, Standalone):
            decoder.verify_draft(
                speculation, tensor, trust_remote_code=server_args.trust_remote_code
            )
        # SGLang leaves the checkpoint's Transformers config untyped.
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
        state = recurrent(model_type)
        if state:
            _ = Recurrent.parse(server_args)
        if resolved.enable_hierarchical_cache:
            _ = Hierarchical.parse(server_args)
        server_args.page_size = 1 if state else 16
        # A generation step returns before the device ends it; recurrent state, embeddings and
        # verified drafts are read back within the step, so overlapping only delays their results.
        server_args.disable_overlap_schedule = (
            resolved.disable_overlap_schedule
            or speculative
            or state
            or not model_config.is_generation
        )
        # Prompt chunks share a step with decode rows, so long prompts neither stall them nor wait
        # for a prefill wave; a speculative step verifies decode rows only.
        server_args.enable_mixed_chunk = (
            model_config.is_generation and not state and not speculative
        )
        server_args.disable_cuda_graph = True
        server_args.disable_piecewise_cuda_graph = True
        server_args.sampling_backend = "pytorch"


def requested(server_args: ServerArgs) -> dict[str, object]:
    """The options the operator passed, before resolution rules declared their defaults."""
    # Resolution snapshots every operator field on the record before its first rule runs.
    raw = cast("object", getattr(server_args, "_raw_input", None))
    if not isinstance(raw, dict):
        raise RuntimeError("SGLang resolved the server options without a snapshot of its input")
    return cast("dict[str, object]", raw)


def recurrent(model_type: str) -> bool:
    """Whether `model_type` keeps recurrent state."""
    return model_type in ("mamba", "mamba2", "bamba")
