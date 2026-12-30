"""Pool a decoder's hidden rows, or keep a classifier's one score row a sequence."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

import torch
from sglang.srt.layers.pooler import EmbeddingPoolerOutput, Pooler, PoolingType, pool_hidden_states
from typing_extensions import override

from furiosa_opt_sglang.decoder.inputs import Inputs, forward
from furiosa_opt_sglang.decoder.runner import Runner

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


@final
class Pooling(Runner):
    """Pools a decoder's hidden rows, or keeps a classifier's one score row a sequence."""

    @override
    def initialize(self) -> None:
        super().initialize()
        self.pooler = Pooler(PoolingType.LAST, normalize=True)

    def pool(self, batch: ScheduleBatch, forward_batch: ForwardBatch) -> EmbeddingPoolerOutput:
        """Pool hidden rows for embeddings and only the last score for each sequence."""
        decoder = self.model.decoder
        labels = decoder.num_labels
        steps = forward(self, batch, Inputs.scheduled(batch), every=labels is None, feed={})
        # A classifier's columns past its labels are unspecified; `:None` keeps every hidden value.
        rows = torch.cat(
            [
                torch.as_tensor(output.to_host(decoder.device).numpy())[:, :labels]
                for _, output in steps
            ]
        )
        # Pooling score rows again with LAST would select from the score batch as though it held
        # every token's hidden state.
        output = (
            self.pooler.forward(rows, forward_batch)
            if labels is None
            else EmbeddingPoolerOutput(embeddings=rows)
        )
        if forward_batch.return_pooled_hidden_states:
            output.pooled_hidden_states = pool_hidden_states(
                self.pooler.pooling_type, rows, forward_batch
            )
        return output
