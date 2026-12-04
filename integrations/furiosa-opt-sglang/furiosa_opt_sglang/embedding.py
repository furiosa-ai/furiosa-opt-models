"""Pool model rows while preserving SGLang's tensor-valued transport."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from sglang.srt.layers.pooler import EmbeddingPoolerOutput, pool_hidden_states

import furiosa_opt_engine as engine
from furiosa_opt_sglang.batch import Batch
from furiosa_opt_sglang.generation import integers, sequence

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    from furiosa_opt_sglang.generation.model import Model
    from furiosa_opt_sglang.runner import Runner


def pool(
    runner: Runner, model: Model, batch: ScheduleBatch, forward_batch: ForwardBatch
) -> EmbeddingPoolerOutput:
    """Pool hidden rows for embeddings and only the last score for each sequence."""
    decoder = model.core.model
    score_head = decoder is not None and decoder.output == engine.decoder.Output.SCORES
    num_labels = decoder.num_labels if score_head else None
    if score_head and num_labels is None:
        raise RuntimeError("a score output has no label count")
    lengths = batch.extend_lens
    snapshot = Batch.parse(integers(batch.input_ids), lengths, integers(batch.seq_lens))
    model_rows = sequence.forward(runner, batch, snapshot, every=not score_head, feed={})
    parts = []
    for _, block in model_rows:
        part = torch.as_tensor(block.to_host().numpy())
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
