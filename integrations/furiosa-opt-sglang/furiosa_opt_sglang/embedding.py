"""Pool model rows while preserving SGLang's tensor-valued transport."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from sglang.srt.layers.pooler import EmbeddingPoolerOutput, pool_hidden_states

from furiosa_opt_sglang.generation import integers, sequence
from furiosa_opt_sglang.generation.inputs import Inputs

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    from furiosa_opt_sglang.generation.model import Model
    from furiosa_opt_sglang.runner import Runner


def pool(
    runner: Runner, model: Model, batch: ScheduleBatch, forward_batch: ForwardBatch
) -> EmbeddingPoolerOutput:
    """Pool hidden rows for embeddings and only the last score for each sequence."""
    num_labels = model.core.num_labels
    score_head = num_labels is not None
    lengths = batch.extend_lens
    snapshot = Inputs.parse(integers(batch.input_ids), lengths, integers(batch.seq_lens))
    model_rows = sequence.forward(runner, batch, snapshot, every=not score_head, feed={})
    parts = []
    for _, block in model_rows:
        part = torch.as_tensor(block.to_host(model.core.device).numpy())
        if num_labels is not None:
            part = part[:, :num_labels]
        parts.append(part)
    rows = torch.cat(parts)
    # Score-head calls already keep one score row per sequence. Pooling those rows again with
    # LAST would select from the score batch as though it contained every token's hidden state.
    output = (
        EmbeddingPoolerOutput(embeddings=rows)
        if score_head
        else model.pooler.forward(rows, forward_batch)
    )
    if forward_batch.return_pooled_hidden_states:
        output.pooled_hidden_states = pool_hidden_states(
            model.pooler.pooling_type, rows, forward_batch
        )
    return output
