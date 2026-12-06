"""Shared CPU reference models and greedy-token checks for framework integration tests."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, suppress
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast

if TYPE_CHECKING:
    import torch
    from transformers import PretrainedConfig, PreTrainedModel

QUESTION: Final = "What is the capital of France? Answer with only the city name."
_CACHE_VERSION: Final = 1
_CACHE_THRESHOLD: Final = 0.5


class _CachedStep(TypedDict):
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


_references_dir: Path | None = None


def set_references_dir(path: Path | None) -> None:
    """Record the active `--references` override for callers without a pytest config."""
    global _references_dir
    _references_dir = path


def default_references_dir() -> Path:
    """Default XDG cache directory for reference outputs."""
    base = Path(xdg) if (xdg := os.environ.get("XDG_CACHE_HOME")) else Path.home() / ".cache"
    return base / "furiosa-opt-models" / "references"


def references_dir() -> Path:
    """Configured `--references` directory, or the XDG cache default."""
    return _references_dir if _references_dir is not None else default_references_dir()


def reference_cache_dir() -> Path:
    """Shared on-disk cache directory for CPU greedy reference logits."""
    return references_dir() / "greedy-cache"


@cache
def _quant_code_hash() -> str:
    source = inspect.getsource(quantize_nvfp4) + "\n" + inspect.getsource(reference_model)
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def _prefix_hash(prompt_ids: Sequence[int], generated_prefix: Sequence[int]) -> str:
    payload = ",".join(map(str, (*prompt_ids, *generated_prefix))).encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def _cache_key(
    checkpoint: str,
    revision: str | None,
    config_overrides: Mapping[str, object] | None,
    prompt_ids: Sequence[int],
) -> str:
    prompt_hash = _prefix_hash(prompt_ids, ())
    payload = json.dumps(
        {
            "version": _CACHE_VERSION,
            "checkpoint": checkpoint,
            "revision": revision,
            "overrides": config_overrides,
            "prompt": prompt_hash,
            "code": _quant_code_hash(),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()[:32]


def _read_cache(path: Path) -> dict[str, _CachedStep]:
    try:
        raw = cast("dict[str, object]", json.loads(path.read_text()))
    except (OSError, ValueError, TypeError):
        return {}
    if raw.get("version") != _CACHE_VERSION or not isinstance(raw.get("steps"), dict):
        return {}
    raw_steps = cast("dict[object, object]", raw["steps"])
    steps: dict[str, _CachedStep] = {}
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
                steps[key] = _CachedStep(
                    top=top,
                    threshold=float(threshold),
                    ratios={cast("str", k): float(cast("float", v)) for k, v in ratio_map.items()},
                )
    return steps


def _save_cache(path: Path, new_steps: Mapping[str, _CachedStep]) -> None:
    if not new_steps:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        merged = _read_cache(path) | dict(new_steps)
        payload = json.dumps(
            {"version": _CACHE_VERSION, "steps": merged},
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


def _verify_cached_steps(
    steps: Mapping[str, _CachedStep],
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


def assert_greedy_matches_cached(
    checkpoint: str,
    prompt_ids: Sequence[int],
    generated_ids: Sequence[int],
    *,
    load_reference: Callable[[], CausalReference],
    revision: str | None = None,
    config_overrides: Mapping[str, object] | None = None,
    min_ratio: float = 0.95,
    use_cache: bool = False,
    cache_dir: Path | None = None,
) -> None:
    """Verify greedy tokens against a CPU reference, reusing atomic on-disk top-ratio entries."""
    assert generated_ids, "expected at least one generated token"
    directory = cache_dir if cache_dir is not None else reference_cache_dir()
    path = directory / f"{_cache_key(checkpoint, revision, config_overrides, prompt_ids)}.json"
    prefix_hashes = [_prefix_hash(prompt_ids, generated_ids[:i]) for i in range(len(generated_ids))]
    if _verify_cached_steps(_read_cache(path), prefix_hashes, generated_ids, min_ratio):
        return

    import torch

    reference = load_reference()
    tokens = torch.tensor([list(prompt_ids)])
    cache_state: object = None
    computed: dict[str, _CachedStep] = {}
    try:
        with torch.inference_mode():
            for prefix_hash, token in zip(prefix_hashes, generated_ids, strict=True):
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
                top_val = expected.max()
                top_id = int(expected.argmax())
                probs = (expected - top_val).exp()
                kept = (probs >= _CACHE_THRESHOLD).nonzero().flatten().tolist()
                ratios = {str(int(idx)): float(probs[idx]) for idx in kept}
                _ = ratios.setdefault(str(top_id), 1.0)
                computed[prefix_hash] = _CachedStep(
                    top=top_id, threshold=_CACHE_THRESHOLD, ratios=ratios
                )
                ratio = float(probs[token])
                assert ratio >= min_ratio, (
                    f"token {token} probability ratio {ratio:.4f} < {min_ratio} "
                    + f"(expected {top_id})"
                )
                tokens = next_tokens
    finally:
        _save_cache(path, computed)
