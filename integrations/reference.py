"""Shared CPU reference models and greedy-token checks for framework integration tests."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Protocol, TypedDict, cast, final

from integrations.conftest import Session

if TYPE_CHECKING:
    import torch
    from transformers import PretrainedConfig, PreTrainedModel


class CachedStep(TypedDict):
    top: int
    threshold: float
    ratios: dict[str, float]


class ChatTokenizer(Protocol):
    """Minimal tokenizer contract for rendering a single-turn chat prompt."""

    @property
    def chat_template(self) -> object: ...

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = ...,
        add_generation_prompt: bool = ...,
        enable_thinking: bool = ...,
    ) -> object: ...


class ReferenceStep(Protocol):
    @property
    def logits(self) -> torch.Tensor: ...

    @property
    def past_key_values(self) -> object: ...


class TensorSource(Protocol):
    def get_tensor(self, name: str) -> torch.Tensor: ...


class CausalReference(Protocol):
    """Minimal causal model contract for teacher-forced greedy verification."""

    def __call__(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: object = ...,
        use_cache: bool = ...,
        logits_to_keep: int = ...,
    ) -> ReferenceStep: ...


@final
class Reference:
    """CPU reference model loading, quantization math, and teacher-forced greedy checks."""

    QUESTION: Final = "What is the capital of France? Answer with only the city name."
    NVFP4_GROUP: Final = 16

    @staticmethod
    def render(tokenizer: ChatTokenizer, text: str) -> str:
        """The chat prompt for one user message; checkpoints without a template take it as is."""
        if not tokenizer.chat_template:
            return text
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not isinstance(rendered, str):
            raise TypeError(
                f"apply_chat_template(tokenize=False) returned {type(rendered).__name__}"
            )
        return rendered

    @classmethod
    def load(
        cls, checkpoint: str, config: PretrainedConfig, revision: str | None = None
    ) -> PreTrainedModel:
        """Evaluate checkpoint quantization with independent Torch operations."""
        import torch
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
        from transformers.initialization import no_init_weights
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

        if not getattr(config, "quantization_config", None):
            # A multimodal checkpoint's language model answers text alone via its image-text class.
            auto = (
                AutoModelForImageTextToText
                if hasattr(config, "text_config")
                else AutoModelForCausalLM
            )
            return auto.from_pretrained(checkpoint, revision=revision, dtype=torch.bfloat16).eval()

        directory = (
            Path(checkpoint)
            if Path(checkpoint).is_dir()
            else Path(
                snapshot_download(
                    checkpoint, revision=revision, allow_patterns=["*.json", "*.safetensors"]
                )
            )
        )
        language = config.get_text_config()
        # A language model without a causal LM class runs in its multimodal class with checkpoint
        # parameter names intact.
        standalone = language.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        with no_init_weights():
            model = (
                AutoModelForCausalLM.from_config(language, dtype=torch.bfloat16)
                if standalone
                else AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
            )
        state: dict[str, torch.Tensor] = {}
        with ExitStack() as stack:
            sources = {
                name: source
                for path in sorted(directory.glob("model*.safetensors"))
                for source in [stack.enter_context(safe_open(path, framework="pt", device="cpu"))]
                for name in source.keys()
            }
            for name in model.state_dict():
                if name == "lm_head.weight" and config.get_text_config().tie_word_embeddings:
                    state[name] = state["model.embed_tokens.weight"]
                    continue
                key = (
                    name.replace("model.", "model.language_model.", 1)
                    if standalone and hasattr(config, "text_config")
                    else name
                )
                cls.load_parameter(model, state, sources, name, key)
        model.load_state_dict(state, strict=True, assign=True)
        if language.model_type == "qwen3":
            cls.qwen3_norms(model)
        return model.eval()

    @staticmethod
    def verify_greedy(
        reference: CausalReference,
        prompt_ids: Sequence[int],
        generated_ids: Sequence[int],
        *,
        min_ratio: float = 0.95,
        use_cache: bool = False,
    ) -> None:
        """Assert each greedy token stays within `min_ratio` of the reference's top probability."""
        assert generated_ids, "expected at least one generated token"
        import torch

        tokens = torch.tensor([list(prompt_ids)])
        cache_state: object = None
        with torch.inference_mode():
            for token in generated_ids:
                if use_cache:
                    step = reference(
                        tokens, past_key_values=cache_state, use_cache=True, logits_to_keep=1
                    )
                    expected = step.logits[0, -1].float()
                    cache_state = step.past_key_values
                    next_tokens = torch.tensor([[token]])
                else:
                    expected = reference(tokens).logits[0, -1].float()
                    next_tokens = torch.cat([tokens, torch.tensor([[token]])], dim=-1)
                # BF16 rounding can tie the two highest scores; compare the probability ratio.
                ratio = float((expected[token] - expected.max()).exp())
                assert ratio >= min_ratio, (
                    f"token {token} probability ratio {ratio:.4f} < {min_ratio} "
                    f"(expected {int(expected.argmax())})"
                )
                tokens = next_tokens

    @staticmethod
    def quantize_nvfp4(
        rows: torch.Tensor, global_scale: torch.Tensor, group: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize 2D activations to FP4 E2M1 codes and FP8 E4M3 per-group scales."""
        import torch

        assert global_scale.dtype == torch.float32
        assert rows.ndim == 2
        height, width = rows.shape
        assert width % group == 0

        def reciprocal(tensor: torch.Tensor) -> torch.Tensor:
            return 1.0 / (tensor + (tensor == 0) * 1e8)

        blocks = rows.reshape(height, width // group, group)
        peak = blocks.abs().max(dim=-1, keepdim=True).values.to(torch.float32)
        scale = (global_scale * (peak * (1.0 / 6.0))).clamp(-448, 448)
        scale = scale.to(torch.float8_e4m3fn).to(torch.float32)
        output_scale = reciprocal(scale * reciprocal(global_scale))
        clipped = (blocks.to(torch.float32) * output_scale).clamp(-6.0, 6.0).reshape(height, width)
        sign = torch.sign(clipped)
        magnitude = clipped.abs()
        magnitude[(magnitude >= 0.0) & (magnitude <= 0.25)] = 0.0
        magnitude[(magnitude > 0.25) & (magnitude < 0.75)] = 0.5
        magnitude[(magnitude >= 0.75) & (magnitude <= 1.25)] = 1.0
        magnitude[(magnitude > 1.25) & (magnitude < 1.75)] = 1.5
        magnitude[(magnitude >= 1.75) & (magnitude <= 2.5)] = 2.0
        magnitude[(magnitude > 2.5) & (magnitude < 3.5)] = 3.0
        magnitude[(magnitude >= 3.5) & (magnitude <= 5.0)] = 4.0
        magnitude[magnitude > 5.0] = 6.0
        return magnitude * sign, scale.squeeze(-1)

    @classmethod
    def unpack_nvfp4(cls, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Unpack NVFP4 E2M1 nibbles and apply per-group FP8 scales in FP32."""
        import torch

        e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1)
        return e2m1[codes.long()] * scale.float().repeat_interleave(cls.NVFP4_GROUP, -1)

    @staticmethod
    def fp8_linear(
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.nn.Module:
        """Linear module quantizing inputs to FP8 E4M3 and scaling the FP32 contraction."""
        import torch
        from typing_extensions import override

        class Linear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight", weight)
                self.register_buffer("input_scale", input_scale)
                self.register_buffer("weight_scale", weight_scale)
                self.register_buffer("bias", bias)

            @override
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                limit = torch.finfo(torch.float8_e4m3fn).max
                in_scale = self.get_buffer("input_scale")
                quantized = (value.float() / in_scale).clamp(-limit, limit)
                quantized = quantized.to(torch.float8_e4m3fn).float()
                result = torch.nn.functional.linear(quantized, self.get_buffer("weight").float())
                result = result * in_scale * self.get_buffer("weight_scale")
                stored_bias = getattr(self, "bias", None)
                if stored_bias is not None and isinstance(stored_bias, torch.Tensor):
                    result = result + stored_bias.float()
                return result.to(value.dtype)

        return Linear()

    @staticmethod
    def fp8_block_linear(
        weight: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.nn.Module:
        """Native 128-by-128 FP8 blocks, including their dynamic activation quantization."""
        import torch
        from typing_extensions import override

        group = 128
        outputs, inputs = weight.shape
        assert weight_scale.shape == (outputs // group, inputs // group)
        assert outputs % group == inputs % (2 * group) == 0

        class Linear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight", weight)
                self.register_buffer("weight_scale", weight_scale.float())
                self.register_buffer("bias", bias)

            @override
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                blocks = value.float().reshape(-1, inputs // group, group)
                # The native block kernel retains each activation scale in FP32
                # through input quantization and the scaled contraction.
                scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-10) * (1.0 / 448.0)
                codes = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                weights = self.get_buffer("weight").float().reshape(outputs, inputs // group, group)
                products = torch.einsum("mgk,ogk->mgo", codes, weights)
                scales = self.get_buffer("weight_scale").repeat_interleave(group, 0).T
                products = (products * scale) * scales
                # The served kernel sums each input half before adding the two halves.
                half = inputs // (2 * group)
                result = products[:, :half].sum(1) + products[:, half:].sum(1)
                stored_bias = getattr(self, "bias", None)
                if stored_bias is not None and isinstance(stored_bias, torch.Tensor):
                    result = result + stored_bias.float()
                return result.to(value.dtype).reshape(*value.shape[:-1], outputs)

        return Linear()

    @staticmethod
    def fp8_weight(weight: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
        """Restore online E4M3 codes under FP32 maximum/448 scales and their reciprocals."""
        import torch

        limit = torch.tensor(torch.finfo(torch.float8_e4m3fn).max, dtype=torch.float32)
        scale = maximum.float() / limit
        inverse = torch.where(scale == 0, 0.0, 1.0 / scale)
        codes = (weight.float() * inverse).clamp(-limit, limit).to(torch.float8_e4m3fn)
        return (codes.float() * scale).to(torch.bfloat16)

    @staticmethod
    def fp8_channel_linear(
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        round_weight_scale_to_bf16: bool = False,
    ) -> torch.nn.Module:
        """Run token-dynamic W8A8 with one weight scale per output row."""
        import torch
        from typing_extensions import override

        limit = torch.finfo(torch.float8_e4m3fn).max
        wide_weight = weight.detach().float()
        maximum = wide_weight.abs().amax(dim=1, keepdim=True)
        weight_scale = maximum / limit
        inverse = torch.where(weight_scale == 0, 0.0, 1.0 / weight_scale)
        weight_codes = (wide_weight * inverse).clamp(-limit, limit).to(torch.float8_e4m3fn).float()
        if round_weight_scale_to_bf16:
            weight_scale = weight_scale.to(torch.bfloat16).float()

        class Linear(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight_codes", weight_codes)
                self.register_buffer("weight_scale", weight_scale)
                self.register_buffer("bias", None if bias is None else bias.detach())

            @override
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                wide = value.float()
                input_scale = (wide.abs().amax(dim=-1, keepdim=True) / limit).clamp_min(
                    1.0 / (448.0 * 512.0)
                )
                input_codes = (
                    (wide / input_scale).clamp(-limit, limit).to(torch.float8_e4m3fn).float()
                )
                result = torch.nn.functional.linear(input_codes, self.get_buffer("weight_codes"))
                result = result * input_scale * self.get_buffer("weight_scale").squeeze(-1)
                stored_bias = self.get_buffer("bias")
                if isinstance(stored_bias, torch.Tensor):
                    result = result + stored_bias.float()
                return result.to(value.dtype)

        return Linear()

    @classmethod
    def qwen3_fp8_per_channel_w8a16(cls, model: PreTrainedModel) -> None:
        """Restore row-scaled E4M3 weights to BF16 and keep Qwen3 activations BF16."""
        import torch

        limit = torch.tensor(torch.finfo(torch.float8_e4m3fn).max, dtype=torch.float32)
        with torch.no_grad():
            for layer in model.model.layers:
                for name, module in list(layer.named_modules()):
                    if not name or not isinstance(module, torch.nn.Linear):
                        continue
                    weight = module.weight.detach().float()
                    maximum = weight.abs().amax(dim=1, keepdim=True)
                    scale = maximum / limit
                    inverse = torch.where(scale == 0, 0.0, 1.0 / scale)
                    codes = (weight * inverse).clamp(-limit, limit).to(torch.float8_e4m3fn)
                    module.weight.copy_((codes.float() * scale).to(torch.bfloat16))

    @classmethod
    def qwen3_fp8_per_tensor_vllm(cls, model: PreTrainedModel) -> None:
        """Restore vLLM batch-invariant, fused per-tensor FP8 weights to BF16."""
        import torch
        from vllm.model_executor.layers.quantization.utils.quant_utils import weight_amax
        from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

        groups = [*Qwen3ForCausalLM.packed_modules_mapping.values(), ["o_proj"], ["down_proj"]]
        with torch.inference_mode():
            for layer in model.model.layers:
                modules = {
                    name.rsplit(".", 1)[-1]: module for name, module in layer.named_modules()
                }
                for group in groups:
                    parts = [modules[name] for name in group]
                    maximum = torch.stack([weight_amax(part.weight) for part in parts]).max()
                    for part in parts:
                        part.weight.copy_(cls.fp8_online_vllm_weight(part.weight, maximum))

    @staticmethod
    def fp8_online_vllm_weight(weight: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
        """Restore online E4M3 codes with vLLM batch-invariant BF16 scale multiplication."""
        import torch

        limit = torch.tensor(torch.finfo(torch.float8_e4m3fn).max, dtype=torch.float32)
        scale = maximum.float() / limit
        inverse = torch.where(scale == 0, 0.0, 1.0 / scale)
        codes = (weight.float() * inverse).clamp(-limit, limit).to(torch.float8_e4m3fn)
        return codes.to(torch.bfloat16) * scale.to(torch.bfloat16)

    @staticmethod
    def rms_norm(weight: torch.Tensor, epsilon: float) -> torch.nn.Module:
        """RMS normalization with FP32 statistics and gain, rounded once as vLLM's fused kernel."""
        import torch
        from typing_extensions import override

        class RmsNorm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight", weight)

            @override
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                wide = value.float()
                inverse = torch.rsqrt(wide.square().mean(-1, keepdim=True) + epsilon)
                return (wide * inverse * self.get_buffer("weight").float()).to(value.dtype)

        return RmsNorm()

    @staticmethod
    def qwen3_rotary(
        query: torch.Tensor,
        key: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """BF16 coefficients, FP32 products and addition, then one BF16 output round."""
        cosine, sine = (
            cosine.unsqueeze(unsqueeze_dim).float(),
            sine.unsqueeze(unsqueeze_dim).float(),
        )

        def rotate(value: torch.Tensor) -> torch.Tensor:
            wide = value.float()
            first, second = wide.chunk(2, -1)
            from torch import cat

            return (wide * cosine + cat((-second, first), -1) * sine).to(value.dtype)

        return rotate(query), rotate(key)

    @staticmethod
    def qwen3_position_coefficients(
        frequencies: torch.Tensor,
        positions: torch.Tensor,
        amplitude: float,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The served host table: FP32 phases, FP64 trigonometry, FP32 then output rounding."""
        import torch

        phase = (positions.float()[..., None] * frequencies.float()).double()
        phase = torch.cat((phase, phase), -1)
        factor = torch.tensor(amplitude, dtype=torch.float32, device=phase.device).double()
        cosine = (phase.cos() * factor).float().to(dtype)
        sine = (phase.sin() * factor).float().to(dtype)
        return cosine, sine

    @classmethod
    def qwen3_norms(cls, model: PreTrainedModel) -> None:
        """Use the served Qwen3 norm and rotary rounding contracts on this model only."""
        from types import FunctionType, MethodType

        import torch
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3Attention,
            Qwen3RMSNorm,
            Qwen3RotaryEmbedding,
        )

        for name, module in list(model.named_modules()):
            if isinstance(module, Qwen3RMSNorm):
                model.set_submodule(name, cls.rms_norm(module.weight, module.variance_epsilon))
            elif isinstance(module, Qwen3Attention):
                original = module.forward.__func__
                # Bind a model-local forward. Changing Transformers' module globals would
                # alter another reference evaluated concurrently in the same process.
                namespace = dict(original.__globals__, apply_rotary_pos_emb=cls.qwen3_rotary)
                forward = FunctionType(
                    original.__code__,
                    namespace,
                    original.__name__,
                    original.__defaults__,
                    original.__closure__,
                )
                forward.__kwdefaults__ = original.__kwdefaults__
                module.forward = MethodType(forward, module)
            elif isinstance(module, Qwen3RotaryEmbedding) and module.rope_type == "default":
                # PairFrequencies binds FP64 powers as FP32 frequencies. HF's FP32 power
                # and reciprocal are a different rounding path even before rotation.
                parameters = getattr(module.config, "rope_parameters", None)
                theta = (
                    parameters["rope_theta"]
                    if isinstance(parameters, dict)
                    else module.config.rope_theta
                )
                width = 2 * module.inv_freq.numel()
                base = torch.tensor(theta, dtype=torch.float32, device=module.inv_freq.device)
                exponents = (
                    -2 * torch.arange(width // 2, dtype=torch.float64, device=base.device) / width
                )
                frequencies = base.double().pow(exponents).float()
                # Keep frequency buffers in FP32, including when model.to(BF16) was used.
                module.register_buffer("inv_freq", frequencies, persistent=False)
                module.register_buffer("original_inv_freq", frequencies.clone(), persistent=False)

                def coefficients(
                    self: Qwen3RotaryEmbedding, x: torch.Tensor, position_ids: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return cls.qwen3_position_coefficients(
                        self.inv_freq.to(x.device), position_ids, self.attention_scaling, x.dtype
                    )

                module.forward = MethodType(coefficients, module)

    @staticmethod
    def capture_logits(
        label: str,
        actual: torch.Tensor,
        expected: torch.Tensor,
        row_variation: torch.Tensor,
        input_ids: Sequence[int],
        generated_ids: Sequence[int] = (),
        *,
        logprobs: bool = False,
    ) -> None:
        """Optional CPU-tensor evidence; diagnostic I/O never replaces the test assertion."""
        directory = os.environ.get("FURIOSA_OPT_LOGIT_DIAGNOSTICS")
        if not directory:
            return

        import sys

        import numpy as np

        try:
            tensors = (actual, expected, row_variation)
            if any(tensor.device.type != "cpu" for tensor in tensors):
                print(
                    "logit diagnostics skipped: only existing CPU tensors are captured",
                    file=sys.stderr,
                )
                return
            identity = {
                "label": label,
                "input_ids": list(input_ids),
                "generated_ids": list(generated_ids),
            }
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
            destination = Path(directory)
            destination.mkdir(parents=True, exist_ok=True)
            stem = f"{digest}-{os.getpid()}"
            np.savez_compressed(
                destination / f"{stem}.npz",
                actual=actual.detach().float().numpy(),
                expected=expected.detach().float().numpy(),
                row_variation=row_variation.detach().float().numpy(),
                input_ids=np.asarray(input_ids, dtype=np.int64),
                generated_ids=np.asarray(generated_ids, dtype=np.int64),
            )
            metadata = identity | {
                "actual_shape": list(actual.shape),
                "expected_shape": list(expected.shape),
                "actual_dtype": str(actual.dtype),
                "expected_dtype": str(expected.dtype),
                "actual_kind": "logprobs" if logprobs else "logits",
                "expected_kind": "logits",
                "row_variation": row_variation.detach().float().tolist(),
                "threshold": 0.02,
            }
            (destination / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            print(f"logit diagnostics could not be saved: {error}", file=sys.stderr)

    @staticmethod
    def capture_key_values(
        label: str,
        role: str,
        layers: Sequence[tuple[torch.Tensor, torch.Tensor]],
        input_ids: Sequence[int],
        *,
        prefill: int,
    ) -> None:
        """Save existing CPU K/V rows as [position, key/value, head, dimension]."""
        directory = os.environ.get("FURIOSA_OPT_LOGIT_DIAGNOSTICS")
        if not directory or not layers:
            return

        import sys

        import numpy as np

        try:
            arrays = {}
            for index, (key, value) in enumerate(layers):
                if key.device.type != "cpu" or value.device.type != "cpu":
                    raise ValueError("only existing CPU K/V tensors are captured")
                if key.shape != value.shape or key.ndim != 3 or key.shape[0] != len(input_ids):
                    raise ValueError("K/V rows must match every recorded input position")
                arrays[f"layer_{index:02d}"] = np.stack(
                    (key.detach().float().numpy(), value.detach().float().numpy()), axis=1
                )
            identity = {
                "label": label,
                "role": role,
                "input_ids": list(input_ids),
                "prefill": prefill,
            }
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
            destination = Path(directory)
            destination.mkdir(parents=True, exist_ok=True)
            stem = f"kv-{digest}-{os.getpid()}"
            np.savez_compressed(
                destination / f"{stem}.npz",
                input_ids=np.asarray(input_ids, dtype=np.int64),
                **arrays,
            )
            metadata = identity | {
                "layout": "position,keyvalue,head,dimension",
                "dtype": "float32",
                "layer_shapes": {name: list(array.shape) for name, array in arrays.items()},
            }
            (destination / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            print(f"K/V diagnostics could not be saved: {error}", file=sys.stderr)

    @staticmethod
    def cached_logits(
        reference: CausalReference,
        input_ids: Sequence[int],
        *,
        prefill: int = 1,
        diagnostic_label: str | None = None,
    ) -> torch.Tensor:
        """Score the complete prefill once, then each continuation token with its KV cache.

        The first row scores the prefill's last token; prefill=1 scores every causal prefix.
        """
        import torch

        if not input_ids:
            raise ValueError("cached logits require at least one input token")
        if not 1 <= prefill <= len(input_ids):
            raise ValueError("prefill must select a nonempty input prefix")
        rows: list[torch.Tensor] = []
        state: object = None
        calls = [list(input_ids[:prefill]), *([token] for token in input_ids[prefill:])]
        with torch.inference_mode():
            for tokens in calls:
                step = reference(
                    torch.tensor([tokens]),
                    past_key_values=state,
                    use_cache=True,
                    logits_to_keep=1,
                )
                rows.append(step.logits[0, -1].float())
                state = step.past_key_values
        if diagnostic_label is not None and os.environ.get("FURIOSA_OPT_LOGIT_DIAGNOSTICS"):
            import sys

            try:
                layers = [
                    (layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1))
                    for layer in getattr(state, "layers", ())
                    if isinstance(getattr(layer, "keys", None), torch.Tensor)
                    and isinstance(getattr(layer, "values", None), torch.Tensor)
                ]
                Reference.capture_key_values(
                    diagnostic_label, "expected", layers, input_ids, prefill=prefill
                )
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as error:
                print(f"reference K/V diagnostics could not be saved: {error}", file=sys.stderr)
        return torch.stack(rows)

    @classmethod
    def nvfp4_linear(
        cls,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.nn.Module:
        """Linear module quantizing inputs in NVFP4 and applying both tensor scales once."""
        import torch
        from typing_extensions import override

        group = cls.NVFP4_GROUP

        class Nvfp4(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("weight", weight)
                self.register_buffer("input_scale", input_scale)
                self.register_buffer("weight_scale_2", weight_scale_2)
                self.register_buffer("bias", bias)

            @override
            def forward(self, value: torch.Tensor) -> torch.Tensor:
                in_scale = self.get_buffer("input_scale")
                rows = value.reshape(-1, value.shape[-1])
                codes, scales = Reference.quantize_nvfp4(rows, 1 / in_scale, group)
                quantized = codes.view(len(rows), -1, group) * scales.view(len(rows), -1, 1)
                result = torch.nn.functional.linear(
                    quantized.view(rows.shape), self.get_buffer("weight").float()
                )
                result = result * (in_scale * self.get_buffer("weight_scale_2"))
                stored_bias = getattr(self, "bias", None)
                if stored_bias is not None and isinstance(stored_bias, torch.Tensor):
                    result = result + stored_bias.float()
                return result.to(value.dtype).view(*value.shape[:-1], -1)

        return Nvfp4()

    @classmethod
    def load_parameter(
        cls,
        model: PreTrainedModel,
        state: dict[str, torch.Tensor],
        sources: Mapping[str, TensorSource],
        name: str,
        key: str,
    ) -> None:
        """Populate `state` (and swap quantized linear submodules) for one parameter tensor."""
        import torch

        def read(tensor_name: str) -> torch.Tensor:
            return sources[tensor_name].get_tensor(tensor_name)

        prefix = key.removesuffix(".weight")
        if prefix + ".weight_scale_2" in sources:
            # Codes times E4M3 scales hold at most six significant bits, exact in BF16.
            weight = cls.unpack_nvfp4(read(f"{prefix}.weight"), read(f"{prefix}.weight_scale")).to(
                torch.bfloat16
            )
            module = name.removesuffix(".weight")
            scales = {
                part: read(f"{prefix}.{part}").float() for part in ("input_scale", "weight_scale_2")
            }
            bias = getattr(model.get_submodule(module), "bias", None)
            assert bias is None or isinstance(bias, torch.Tensor)
            model.set_submodule(
                module,
                cls.nvfp4_linear(weight, scales["input_scale"], scales["weight_scale_2"], bias),
            )
            state[name] = weight
            state |= {f"{module}.{part}": scale for part, scale in scales.items()}
            return
        if prefix + ".weight_packed" in sources:
            value = cls.unpack_nvfp4(
                read(f"{prefix}.weight_packed"), read(f"{prefix}.weight_scale")
            ) / read(f"{prefix}.weight_global_scale")
            state[name] = value.to(torch.bfloat16)
            return
        value = read(key)
        if value.dtype == torch.float8_e4m3fn:
            scale_name = f"{prefix}.weight_scale"
            if scale_name not in sources:
                scale_name = f"{prefix}.weight_scale_inv"
            scale = read(scale_name)
            if prefix + ".input_scale" in sources:
                input_scale = read(f"{prefix}.input_scale")
                module = name.removesuffix(".weight")
                bias = getattr(model.get_submodule(module), "bias", None)
                assert bias is None or isinstance(bias, torch.Tensor)
                model.set_submodule(module, cls.fp8_linear(value, input_scale, scale, bias))
                state[name] = value
                state[module + ".input_scale"] = input_scale
                state[module + ".weight_scale"] = scale
                return
            if scale.dim() == 2 and tuple(count * 128 for count in scale.shape) == value.shape:
                module = name.removesuffix(".weight")
                bias = getattr(model.get_submodule(module), "bias", None)
                assert bias is None or isinstance(bias, torch.Tensor)
                model.set_submodule(module, cls.fp8_block_linear(value, scale, bias))
                state[name] = value
                state[module + ".weight_scale"] = scale.float()
                return
            if scale.dim() == value.dim():
                # Each scale covers an equal block of the weight's rows and columns.
                for axis, count in enumerate(scale.shape):
                    scale = scale.repeat_interleave(value.shape[axis] // count, axis)
            value = value.float() * scale.float()
        state[name] = value.to(torch.bfloat16)


@dataclass(frozen=True)
class GreedyCache:
    """Atomic on-disk cache of CPU greedy reference top-token probability ratios."""

    VERSION: ClassVar[int] = 1
    THRESHOLD: ClassVar[float] = 0.5

    root: Path

    @classmethod
    def of(cls, session: Session) -> GreedyCache:
        """The cache a session's runs share, under its references directory."""
        return cls(session.references / "greedy-cache")

    @staticmethod
    @cache
    def code_hash() -> str:
        """Short SHA-256 digest of `Reference` implementation to invalidate cache on math edits."""
        return hashlib.sha256(inspect.getsource(Reference).encode()).hexdigest()[:16]

    @staticmethod
    def prefix_hash(prompt_ids: Sequence[int], generated_prefix: Sequence[int]) -> str:
        payload = ",".join(map(str, (*prompt_ids, *generated_prefix))).encode()
        return hashlib.sha256(payload).hexdigest()[:24]

    def entry_path(
        self,
        checkpoint: str,
        revision: str | None,
        config_overrides: Mapping[str, object] | None,
        prompt_ids: Sequence[int],
        *,
        prefill_chunk_size: int | None = None,
    ) -> Path:
        identity = {
            "version": self.VERSION,
            "checkpoint": checkpoint,
            "revision": revision,
            "overrides": config_overrides,
            "prompt": self.prefix_hash(prompt_ids, ()),
            "code": self.code_hash(),
        }
        if prefill_chunk_size is not None:
            identity["prefill_chunk_size"] = prefill_chunk_size
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        return self.root / f"{hashlib.sha256(payload).hexdigest()[:32]}.json"

    @staticmethod
    def cached_prefill(
        reference: CausalReference, tokens: torch.Tensor, chunk_size: int
    ) -> tuple[torch.Tensor, object]:
        """Score the final prompt row with HF's ordinary causal cache in bounded chunks."""
        assert chunk_size > 0 and tokens.shape[1] > 0
        cache_state: object = None
        last: torch.Tensor | None = None
        for chunk in tokens.split(chunk_size, dim=1):
            step = reference(chunk, past_key_values=cache_state, use_cache=True, logits_to_keep=1)
            cache_state = step.past_key_values
            last = step.logits[0, -1].float()
        assert last is not None
        return last, cache_state

    def read(self, path: Path) -> dict[str, CachedStep]:
        try:
            raw = cast("dict[str, object]", json.loads(path.read_text()))
        except (OSError, ValueError, TypeError):
            return {}
        if raw.get("version") != self.VERSION or not isinstance(raw.get("steps"), dict):
            return {}
        raw_steps = cast("dict[object, object]", raw["steps"])
        steps: dict[str, CachedStep] = {}
        for key, value in raw_steps.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            entry = cast("dict[str, object]", value)
            top, threshold, ratios = entry.get("top"), entry.get("threshold"), entry.get("ratios")
            if (
                isinstance(top, int)
                and isinstance(threshold, (int, float))
                and isinstance(ratios, dict)
            ):
                ratio_map = cast("dict[object, object]", ratios)
                if all(
                    isinstance(k, str) and isinstance(v, (int, float)) for k, v in ratio_map.items()
                ):
                    steps[key] = CachedStep(
                        top=top,
                        threshold=float(threshold),
                        ratios={
                            cast("str", k): float(cast("float", v)) for k, v in ratio_map.items()
                        },
                    )
        return steps

    def save(self, path: Path, new_steps: Mapping[str, CachedStep]) -> None:
        if not new_steps:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            merged = self.read(path) | dict(new_steps)
            payload = json.dumps(
                {"version": self.VERSION, "steps": merged},
                sort_keys=True,
                separators=(",", ":"),
            )
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    tmp_path = Path(handle.name)
                    _ = handle.write(payload)
                    handle.flush()
                os.replace(tmp_path, path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    with suppress(OSError):
                        tmp_path.unlink()
        except OSError:
            return

    def check(
        self,
        steps: Mapping[str, CachedStep],
        prefix_hashes: Sequence[str],
        generated_ids: Sequence[int],
        min_ratio: float,
    ) -> bool:
        for prefix_hash, token in zip(prefix_hashes, generated_ids, strict=True):
            entry = steps.get(prefix_hash)
            if entry is None:
                return False
            token_key = str(token)
            if token_key in entry["ratios"]:
                ratio = entry["ratios"][token_key]
                assert ratio >= min_ratio, (
                    f"token {token} probability ratio {ratio:.4f} < {min_ratio} "
                    + f"(expected {entry['top']})"
                )
            elif min_ratio >= entry["threshold"]:
                raise AssertionError(
                    f"token {token} probability ratio < {entry['threshold']:.2f} < {min_ratio} "
                    + f"(expected {entry['top']})"
                )
            else:
                return False
        return True

    def verify(
        self,
        checkpoint: str,
        prompt_ids: Sequence[int],
        generated_ids: Sequence[int],
        *,
        load_reference: Callable[[], CausalReference],
        revision: str | None = None,
        config_overrides: Mapping[str, object] | None = None,
        min_ratio: float = 0.95,
        use_cache: bool = False,
        prefill_chunk_size: int | None = None,
    ) -> None:
        """Verify greedy tokens against a CPU reference, reusing atomic on-disk ratio entries."""
        assert generated_ids, "expected at least one generated token"
        assert prefill_chunk_size is None or (use_cache and prefill_chunk_size > 0)
        path = self.entry_path(
            checkpoint,
            revision,
            config_overrides,
            prompt_ids,
            prefill_chunk_size=prefill_chunk_size,
        )
        prefix_hashes = [
            self.prefix_hash(prompt_ids, generated_ids[:i]) for i in range(len(generated_ids))
        ]
        if self.check(self.read(path), prefix_hashes, generated_ids, min_ratio):
            return

        import torch

        reference = load_reference()
        tokens = torch.tensor([list(prompt_ids)])
        cache_state: object = None
        computed: dict[str, CachedStep] = {}
        try:
            with torch.inference_mode():
                for prefix_hash, token in zip(prefix_hashes, generated_ids, strict=True):
                    if use_cache:
                        if cache_state is None and prefill_chunk_size is not None:
                            expected, cache_state = self.cached_prefill(
                                reference, tokens, prefill_chunk_size
                            )
                        else:
                            step = reference(
                                tokens,
                                past_key_values=cache_state,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            expected = step.logits[0, -1].float()
                            cache_state = step.past_key_values
                        next_tokens = torch.tensor([[token]])
                    else:
                        expected = reference(tokens).logits[0, -1].float()
                        next_tokens = torch.cat([tokens, torch.tensor([[token]])], dim=-1)
                    top_val = expected.max()
                    top_id = int(expected.argmax())
                    probs = (expected - top_val).exp()
                    kept = (probs >= self.THRESHOLD).nonzero().flatten().tolist()
                    ratios = {str(int(idx)): float(probs[idx]) for idx in kept}
                    _ = ratios.setdefault(str(top_id), 1.0)
                    computed[prefix_hash] = CachedStep(
                        top=top_id, threshold=self.THRESHOLD, ratios=ratios
                    )
                    ratio = float(probs[token])
                    assert ratio >= min_ratio, (
                        f"token {token} probability ratio {ratio:.4f} < {min_ratio} "
                        + f"(expected {top_id})"
                    )
                    tokens = next_tokens
        finally:
            self.save(path, computed)
