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
    output = model.pooler.forward(rows, forward_batch)
    if forward_batch.return_pooled_hidden_states:
        output.pooled_hidden_states = pool_hidden_states(
            model.pooler.pooling_type, rows, forward_batch
        )
    return output
