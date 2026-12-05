"""Shared CPU reference models and greedy-token checks for framework integration tests."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    import torch
    from transformers import PretrainedConfig, PreTrainedModel

QUESTION: Final = "What is the capital of France? Answer with only the city name."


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


class _ReferenceStep(Protocol):
    @property
    def logits(self) -> torch.Tensor: ...

    @property
    def past_key_values(self) -> object: ...


class CausalReference(Protocol):
    """Minimal causal model contract for teacher-forced greedy verification."""

    def __call__(
        self,
        input_ids: torch.Tensor,
        *,
        past_key_values: object = ...,
        use_cache: bool = ...,
        logits_to_keep: int = ...,
    ) -> _ReferenceStep: ...


def render(tokenizer: ChatTokenizer, text: str) -> str:
    """The chat prompt for one user message; checkpoints without a chat template take it as is."""
    if not tokenizer.chat_template:
        return text
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(rendered, str):
        raise TypeError(f"apply_chat_template(tokenize=False) returned {type(rendered).__name__}")
    return rendered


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


def reference_model(
    checkpoint: str, config: PretrainedConfig, revision: str | None = None
) -> PreTrainedModel:
    """Evaluate checkpoint quantization with independent Torch operations."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.initialization import no_init_weights
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    from typing_extensions import override

    class Linear(torch.nn.Module):
        def __init__(
            self,
            weight: torch.Tensor,
            input_scale: torch.Tensor,
            weight_scale: torch.Tensor,
            bias: torch.Tensor | None,
        ) -> None:
            super().__init__()
            self.register_buffer("weight", weight)
            self.register_buffer("input_scale", input_scale)
            self.register_buffer("weight_scale", weight_scale)
            self.register_buffer("bias", bias)

        @override
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            limit = torch.finfo(torch.float8_e4m3fn).max
            input_scale = self.get_buffer("input_scale")
            weight = self.get_buffer("weight")
            weight_scale = self.get_buffer("weight_scale")
            quantized = (value.float() / input_scale).clamp(-limit, limit)
            quantized = quantized.to(torch.float8_e4m3fn).float()
            result = torch.nn.functional.linear(quantized, weight.float())
            result = result * input_scale * weight_scale
            bias = getattr(self, "bias", None)
            if bias is not None and isinstance(bias, torch.Tensor):
                result = result + bias.float()
            return result.to(value.dtype)

    class Nvfp4(torch.nn.Module):
        """Inputs quantized as the weights are, in NVFP4; the FP32 sum applies both tensor scales
        once."""

        def __init__(
            self,
            weight: torch.Tensor,
            input_scale: torch.Tensor,
            weight_scale_2: torch.Tensor,
            bias: torch.Tensor | None,
        ) -> None:
            super().__init__()
            self.register_buffer("weight", weight)
            self.register_buffer("input_scale", input_scale)
            self.register_buffer("weight_scale_2", weight_scale_2)
            self.register_buffer("bias", bias)

        @override
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            input_scale = self.get_buffer("input_scale")
            weight = self.get_buffer("weight")
            weight_scale_2 = self.get_buffer("weight_scale_2")
            rows = value.reshape(-1, value.shape[-1])
            codes, scales = quantize_nvfp4(rows, 1 / input_scale, group)
            quantized = codes.view(len(rows), -1, group) * scales.view(len(rows), -1, 1)
            result = torch.nn.functional.linear(quantized.view(rows.shape), weight.float())
            result = result * (input_scale * weight_scale_2)
            bias = getattr(self, "bias", None)
            if bias is not None and isinstance(bias, torch.Tensor):
                result = result + bias.float()
            return result.to(value.dtype).view(*value.shape[:-1], -1)

    if not getattr(config, "quantization_config", None):
        # A multimodal checkpoint's language model answers text alone through its image-text class.
        auto = (
            AutoModelForImageTextToText if hasattr(config, "text_config") else AutoModelForCausalLM
        )
        return auto.from_pretrained(checkpoint, revision=revision, dtype=torch.bfloat16).eval()
    directory = (
        Path(checkpoint)
        if Path(checkpoint).is_dir()
        else Path(snapshot_download(checkpoint, revision=revision))
    )
    language = config.get_text_config()
    # A language model without a causal LM class of its own runs in its multimodal class, whose
    # parameters keep the checkpoint's names.
    standalone = language.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    with no_init_weights():
        model = (
            AutoModelForCausalLM.from_config(language, dtype=torch.bfloat16)
            if standalone
            else AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
        )
    # NVFP4 stores FP4 E2M1 codes (sign bit, then magnitude) with one FP8 scale per 16 elements.
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    group = 16
    state: dict[str, torch.Tensor] = {}
    with ExitStack() as stack:
        sources = {
            name: source
            for path in sorted(directory.glob("model*.safetensors"))
            for source in [stack.enter_context(safe_open(path, framework="pt", device="cpu"))]
            for name in source.keys()
        }

        def read(name: str) -> torch.Tensor:
            return sources[name].get_tensor(name)

        for name in model.state_dict():
            if name == "lm_head.weight" and config.get_text_config().tie_word_embeddings:
                state[name] = state["model.embed_tokens.weight"]
                continue
            key = (
                name.replace("model.", "model.language_model.", 1)
                if standalone and hasattr(config, "text_config")
                else name
            )
            prefix = key.removesuffix(".weight")
            if prefix + ".weight_scale_2" in sources:
                packed = read(f"{prefix}.weight")
                codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1)
                scale = read(f"{prefix}.weight_scale").float().repeat_interleave(group, -1)
                # Codes times E4M3 scales hold at most six significant bits, exact in BF16.
                weight = (e2m1[codes.long()] * scale).to(torch.bfloat16)
                module = name.removesuffix(".weight")
                scales = {
                    part: read(f"{prefix}.{part}").float()
                    for part in ("input_scale", "weight_scale_2")
                }
                bias = getattr(model.get_submodule(module), "bias", None)
                assert bias is None or isinstance(bias, torch.Tensor)
                model.set_submodule(
                    module,
                    Nvfp4(weight, scales["input_scale"], scales["weight_scale_2"], bias),
                )
                state[name] = weight
                state |= {f"{module}.{part}": scale for part, scale in scales.items()}
                continue
            if prefix + ".weight_packed" in sources:
                packed = sources[prefix + ".weight_packed"].get_tensor(prefix + ".weight_packed")
                codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1)
                scale = sources[prefix + ".weight_scale"].get_tensor(prefix + ".weight_scale")
                global_scale = sources[prefix + ".weight_global_scale"].get_tensor(
                    prefix + ".weight_global_scale"
                )
                value = (
                    e2m1[codes.long()] * scale.float().repeat_interleave(group, -1) / global_scale
                )
            else:
                value = sources[key].get_tensor(key)
                if value.dtype == torch.float8_e4m3fn:
                    scale = sources[prefix + ".weight_scale"].get_tensor(prefix + ".weight_scale")
                    if prefix + ".input_scale" in sources:
                        input_scale = sources[prefix + ".input_scale"].get_tensor(
                            prefix + ".input_scale"
                        )
                        module = name.removesuffix(".weight")
                        bias = getattr(model.get_submodule(module), "bias", None)
                        assert bias is None or isinstance(bias, torch.Tensor)
                        model.set_submodule(module, Linear(value, input_scale, scale, bias))
                        state[name] = value
                        state[module + ".input_scale"] = input_scale
                        state[module + ".weight_scale"] = scale
                        continue
                    if scale.dim() == value.dim():
                        # Each scale covers an equal block of the weight's rows and columns.
                        for axis, count in enumerate(scale.shape):
                            scale = scale.repeat_interleave(value.shape[axis] // count, axis)
                    value = value.float() * scale.float()
            state[name] = value.to(torch.bfloat16)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def assert_greedy_matches(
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
    cache: object = None
    with torch.inference_mode():
        for token in generated_ids:
            if use_cache:
                step = reference(tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
                expected = step.logits[0, -1].float()
                cache = step.past_key_values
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
