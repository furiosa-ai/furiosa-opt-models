"""Route vLLM-Omni's MiniMax H3 transformer calls through the engine boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

from furiosa_opt_engine.minimax_h3_inputs import (
    prepare_transformer as _prepare_transformer,
)
from furiosa_opt_engine.minimax_h3_inputs import (
    transformer_inputs,
)

if TYPE_CHECKING:
    import furiosa_opt_engine as engine


def prepare_transformer(
    component: engine.minimax_h3.Transformer, *args: object, **kwargs: object
) -> engine.minimax_h3.PreparedStep:
    return _prepare_transformer(component, *args, **kwargs)


__all__ = ["prepare_transformer", "transformer_inputs"]
