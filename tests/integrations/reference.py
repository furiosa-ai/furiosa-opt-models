"""CPU reference models and teacher-forced checks of greedy tokens and drafts."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, final

from tests.integrations.quantization import load_parameter

if TYPE_CHECKING:
    import torch
    from transformers import PretrainedConfig, PreTrainedModel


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
    """CPU reference model loading and teacher-forced greedy checks."""

    QUESTION: Final = "What is the capital of France? Answer with only the city name."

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
                load_parameter(model, state, sources, name, key)
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()

    @staticmethod
    def forced(
        reference: CausalReference,
        prompt_ids: Sequence[int],
        generated_ids: Sequence[int],
        *,
        use_cache: bool,
    ) -> Iterator[torch.Tensor]:
        """The FP32 scores `reference` selects each of `generated_ids` from, after the prompt and
        the tokens before it."""
        import torch

        tokens = torch.tensor([list(prompt_ids)])
        cache: object = None
        for token in generated_ids:
            with torch.inference_mode():
                if use_cache:
                    step = reference(
                        tokens, past_key_values=cache, use_cache=True, logits_to_keep=1
                    )
                    cache, tokens = step.past_key_values, torch.tensor([[token]])
                else:
                    step = reference(tokens)
                    tokens = torch.cat([tokens, torch.tensor([[token]])], dim=-1)
                scores = step.logits[0, -1].float()
            yield scores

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
        steps = Reference.forced(reference, prompt_ids, generated_ids, use_cache=use_cache)
        for token, scores in zip(generated_ids, steps, strict=True):
            # BF16 rounding can tie the two highest scores; compare the probability ratio.
            ratio = float((scores[token] - scores.max()).exp())
            assert ratio >= min_ratio, (
                f"token {token} probability ratio {ratio:.4f} < {min_ratio} "
                f"(expected {int(scores.argmax())})"
            )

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
