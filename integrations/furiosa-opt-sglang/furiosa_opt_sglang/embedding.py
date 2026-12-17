"""Pool hidden rows while preserving SGLang's tensor-valued transport."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from sglang.srt.layers.pooler import EmbeddingPoolerOutput, pool_hidden_states

import furiosa_opt_engine as engine
from furiosa_opt_sglang.batch import ScheduledBatch
from furiosa_opt_sglang.generation import integers, sequence

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    from furiosa_opt_sglang.generation.model import Model
    from furiosa_opt_sglang.runner import Runner


def pool(
    runner: Runner, model: Model, batch: ScheduleBatch, forward_batch: ForwardBatch
) -> EmbeddingPoolerOutput:
    """Every prompt row's hidden state, pooled."""
    lengths = batch.extend_lens
    snapshot = ScheduledBatch.parse(batch.input_ids, lengths, integers(batch.seq_lens))
    hidden = sequence.forward(runner, batch, snapshot, keep_all_rows=True, feed={})
    outputs = engine.decoder.read_outputs([submission for _, submission in hidden])
    rows = torch.cat([torch.as_tensor(output) for output in outputs])
    pooled = pool_hidden_states(model.pooler.pooling_type, rows, forward_batch)
    expected_rows = len(batch.reqs)
    row_dimensions = _row_dimensions(forward_batch, expected_rows)
    embeddings = _finalize_rows(pooled, row_dimensions, model.pooler.normalize)
    return EmbeddingPoolerOutput(
        embeddings=embeddings,
        pooled_hidden_states=(pooled if forward_batch.return_pooled_hidden_states else None),
    )


def _row_dimensions(forward_batch: ForwardBatch, rows: int) -> list[int | None]:
    dimensions = forward_batch.dimensions
    if dimensions is None:
        return [None] * rows
    if isinstance(dimensions, int):
        return [dimensions] * rows
    return [None if dimension is None else int(dimension) for dimension in dimensions]


def _finalize_rows(
    pooled: torch.Tensor,
    dimensions: list[int | None],
    normalize: bool,
) -> torch.Tensor | list[torch.Tensor]:
    """Apply the shared Rust dimension and normalization contract to pooled rows."""
    finalized = engine.embedding.finalize_embedding_rows(
        pooled.detach().to(dtype=torch.float32).contiguous().numpy(),
        dimensions,
        [normalize] * len(dimensions),
    )
    rows = [torch.from_numpy(row).to(dtype=pooled.dtype, device=pooled.device) for row in finalized]
    return torch.stack(rows) if len(set(dimensions)) <= 1 else rows
