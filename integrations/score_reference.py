"""Numerical reference for the FP32 score projection over a BF16 model backbone."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel

SCORE_ABS_TOLERANCE = 0.01
SCORE_REL_TOLERANCE = 0.02


class ScoreReference(NamedTuple):
    """A model with a BF16 backbone and its FP32 score projection."""

    model: PreTrainedModel
    weight: torch.Tensor
    bias: torch.Tensor | None = None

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
        """Check the FP32 projection with the serving tests' BF16 score tolerance."""
        import torch

        hidden = rows.float()
        weight = self.weight.float()
        expected = self.scores(rows)
        # The pinned BF16 reference and the engine round their backbones independently. Bias is
        # an exact shared FP32 addend, so it does not enlarge the projection's error bound.
        projection = torch.nn.functional.linear(hidden.abs(), weight.abs())
        bound = SCORE_ABS_TOLERANCE + SCORE_REL_TOLERANCE * projection
        assert actual.shape == expected.shape
        assert ((actual - expected).abs() <= bound).all(), (actual, expected, bound)

    def scores(self, rows: torch.Tensor) -> torch.Tensor:
        """Apply the checkpoint's FP32 projection to hidden rows from the BF16 backbone."""
        import torch

        bias = self.bias.float() if self.bias is not None else None
        return torch.nn.functional.linear(rows.float(), self.weight.float(), bias)
