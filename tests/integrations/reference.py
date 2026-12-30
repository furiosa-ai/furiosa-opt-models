"""Shared CPU reference models and greedy-token checks for framework integration tests."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    TypedDict,
    cast,
    final,
)

from tests.integrations.conftest import Session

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
    def far_drafts(
        reference: CausalReference,
        known: Sequence[int],
        drafts: Sequence[int],
        *,
        mask: int,
        min_ratio: float = 0.95,
    ) -> list[tuple[int, int, float]]:
        """Each of `drafts` below `min_ratio` of the reference's top probability, with its index and
        ratio, in one forward of `known` and `mask` at every later position, as parallel drafting
        reads it. An FP32 reference tells ties a BF16 engine rounds apart."""
        import torch

        later = [mask] * (len(drafts) - 1)
        with torch.inference_mode():
            logits = reference(torch.tensor([[*known, *later]])).logits[0, len(known) - 1 :]
        scores = logits.float()
        chosen = scores.gather(1, torch.tensor(list(drafts))[:, None])[:, 0]
        ratios = (chosen - scores.max(dim=-1).values).exp().tolist()
        return [
            (at, token, ratio)
            for at, (token, ratio) in enumerate(zip(drafts, ratios, strict=True))
            if not (math.isfinite(ratio) and ratio >= min_ratio)
        ]

    @staticmethod
    def verify_drafts(
        reference: CausalReference,
        known: Sequence[int],
        drafts: Sequence[int],
        *,
        mask: int,
        min_ratio: float = 0.95,
    ) -> None:
        """Assert each of `drafts` is a greedy token where `far_drafts` reads it."""
        assert drafts, "expected at least one draft"
        far = Reference.far_drafts(reference, known, drafts, mask=mask, min_ratio=min_ratio)
        assert not far, f"drafts below {min_ratio} of the top probability: {far}"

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
            scale = read(f"{prefix}.weight_scale")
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
    ) -> Path:
        payload = json.dumps(
            {
                "version": self.VERSION,
                "checkpoint": checkpoint,
                "revision": revision,
                "overrides": config_overrides,
                "prompt": self.prefix_hash(prompt_ids, ()),
                "code": self.code_hash(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return self.root / f"{hashlib.sha256(payload).hexdigest()[:32]}.json"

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
    ) -> None:
        """Verify greedy tokens against a CPU reference, reusing atomic on-disk ratio entries."""
        assert generated_ids, "expected at least one generated token"
        path = self.entry_path(checkpoint, revision, config_overrides, prompt_ids)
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
                    # `max` carries NaN, whose ratios compare to nothing: such a step has no top
                    # token to store.
                    assert math.isfinite(top_val), f"reference scores peak at {float(top_val)}"
                    probs = (expected - top_val).exp()
                    kept = (probs >= self.THRESHOLD).nonzero().flatten().tolist()
                    ratios = {str(int(idx)): float(probs[idx]) for idx in kept}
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


SCORE_TOLERANCE: Final = 2**-7
"""How far an engine score may differ from its reference, relative to the most its hidden values
can move it: one BF16 ULP of each hidden value, as the engine and the reference round their
backbones independently. RNGD scores of the pinned checkpoint and synthetic heads needed at most
0.93 * 2**-8."""


class ScoreReference(NamedTuple):
    """A score head's reference as the engine runs it: the backbone in BF16, the projection in
    FP32."""

    model: PreTrainedModel
    weight: torch.Tensor
    bias: torch.Tensor | None = None

    @classmethod
    def load(cls, checkpoint: str, revision: str | None) -> ScoreReference:
        """`checkpoint`'s sequence classifier at `revision` with its score head."""
        import torch
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, revision=revision, dtype=torch.float32
        )
        model.base_model.to(dtype=torch.bfloat16)
        model.eval()
        return cls(model, model.score.weight, model.score.bias)

    def rows(
        self, sequences: list[list[int]], side: Literal["right", "left"] = "right"
    ) -> list[torch.Tensor]:
        """The BF16 hidden rows for each sequence, padded on `side` for one batched call."""
        import torch

        width = max(map(len, sequences))
        ids = torch.full((len(sequences), width), self.model.config.pad_token_id)
        mask = torch.zeros_like(ids)
        spans = [
            slice(0, len(tokens)) if side == "right" else slice(width - len(tokens), width)
            for tokens in sequences
        ]
        for row, (tokens, span) in enumerate(zip(sequences, spans, strict=True)):
            ids[row, span] = torch.tensor(tokens)
            mask[row, span] = 1
        with torch.inference_mode():
            hidden = self.model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
        return [hidden[row, span] for row, span in enumerate(spans)]

    def check(self, actual: torch.Tensor, rows: torch.Tensor) -> None:
        """Check `actual` against the projection of `rows`: the engine and the reference round
        their BF16 backbones independently, so a score may move by `SCORE_TOLERANCE` of each hidden
        value's weighted magnitude. The bias is an exact shared FP32 addend."""
        import torch

        expected = self.scores(rows)
        projection = torch.nn.functional.linear(rows.float().abs(), self.weight.float().abs())
        bound = SCORE_TOLERANCE * projection
        assert actual.shape == expected.shape
        assert ((actual - expected).abs() <= bound).all(), (actual, expected, bound)

    def scores(self, rows: torch.Tensor) -> torch.Tensor:
        """The checkpoint's FP32 projection of hidden rows from the BF16 backbone."""
        import torch

        bias = self.bias.float() if self.bias is not None else None
        return torch.nn.functional.linear(rows.float(), self.weight.float(), bias)
