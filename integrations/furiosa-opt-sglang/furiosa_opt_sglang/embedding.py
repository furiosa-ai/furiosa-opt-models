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
    score_head = (
        model.core.model is not None and model.core.model.output == engine.decoder.Output.SCORES
    )
    if score_head and forward_batch.dimensions is not None:
        raise ValueError("a score head does not support embedding dimensions")
    if score_head and forward_batch.return_pooled_hidden_states:
        raise ValueError("a score head does not return pooled hidden states")
    lengths = batch.extend_lens
    snapshot = Batch.parse(integers(batch.input_ids), lengths, integers(batch.seq_lens))
    model_rows = sequence.forward(runner, batch, snapshot, every=not score_head, feed={})
    rows = torch.cat([torch.as_tensor(block.to_host().numpy()) for _, block in model_rows])
    output = model.pooler.forward(rows, forward_batch)
    if forward_batch.return_pooled_hidden_states:
        output.pooled_hidden_states = pool_hidden_states(
            model.pooler.pooling_type, rows, forward_batch
        )
    return output
