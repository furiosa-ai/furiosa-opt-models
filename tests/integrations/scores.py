"""Check a score head against its Transformers reference."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, NamedTuple

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


SCORE_TOLERANCE: Final = 2**-7
"""How far an engine score may differ from its reference, relative to the most its hidden values
can move it: one BF16 ULP of each hidden value, as the engine and the reference round their
backbones independently."""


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
