"""Pool a decoder's hidden rows, or label scores as vLLM converts a sequence classifier: one score
head for sequences and tokens."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NoReturn, cast, final

import numpy as np
import torch
from typing_extensions import override
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.v1.outputs import ModelRunnerOutput

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.inputs import Step
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.runner import Runner

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.pooler.abstract import Pooler
    from vllm.tasks import PoolingTask
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.outputs import PoolerOutput


TASKS: Final[tuple[PoolingTask, ...]] = ("embed", "classify", "token_embed", "token_classify")


@final
class Pooling(Runner):
    """Pool the hidden rows or label scores a decoder's calls return."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__(vllm_config)
        config = vllm_config.model_config
        if config.pooler_config is None:
            raise ValueError("a pooling model requires a pooler configuration")
        self.classifies: bool = config.convert_type == "classify" or config.get_pooling_task(
            TASKS
        ) in ("classify", "token_classify")
        settings = config.hf_text_config.to_dict()
        # The engine converts these tokens' vocabulary rows to a score head, but this adapter does
        # not route vLLM's vocabulary-classifier contract to it.
        if settings.get("method") is not None or (
            self.classifies and settings.get("classifier_from_token")
        ):
            raise NotImplementedError(
                "the Furiosa vLLM adapter does not expose classifier_from_token scores"
            )
        if self.classifies and config.head_dtype != torch.float32:
            raise ValueError(f"a score head computes in float32, not {config.head_dtype}")
        with set_current_vllm_config(vllm_config):
            pooler = DispatchPooler.for_seq_cls if self.classifies else DispatchPooler.for_embedding
            self.pooler: Pooler = pooler(config.pooler_config)

    @override
    def check(self, decoder: Decoder) -> None:
        scores = decoder.model.spec.num_labels is not None
        if self.classifies and not scores:
            architectures = self.vllm_config.model_config.architectures
            raise ValueError(f"{architectures} has no score head to classify with")
        if scores and not self.classifies:
            raise ValueError("a sequence score head requires vLLM classification conversion")
        if isinstance(decoder.model, engine.CausalLM):
            raise NotImplementedError(
                "vLLM pools hidden rows, which the calls of a causal model do not return"
            )

    @override
    def forward(self, step: Step) -> ModelRunnerOutput:
        decoder, batch, scheduled = step.decoder, step.state.batch, step.scheduler
        # The columns of a call's rows: a classifier's labels, or every hidden value.
        width = decoder.model.spec.num_labels
        features: dict[str, list[torch.Tensor]] = {}
        rows = step.rows()
        if rows.ids:
            output = step.run(rows, [True] * len(rows.ids))
            values = torch.as_tensor(output.to_host(decoder.device).numpy())[:, :width]
            for req_id, row in zip(rows.ids, values, strict=True):
                features.setdefault(req_id, []).append(row)
        ids, metadata = list(batch.req_ids), batch.get_pooling_metadata()
        lengths = torch.tensor([step.state.requests[req_id].num_computed_tokens for req_id in ids])
        metadata.build_pooling_cursor(
            np.array([scheduled.num_scheduled_tokens[req_id] for req_id in ids], dtype=np.int32),
            lengths,
            device=torch.device("cpu"),
        )
        hidden = torch.stack([row for req_id in ids for row in features[req_id]])
        # nn.Module.__call__ erases the pooler's declared forward result type.
        pooled = cast("PoolerOutput", self.pooler(hidden, metadata))
        return ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={req_id: index for index, req_id in enumerate(ids)},
            pooler_output=[
                pooled[index] if lengths[index] == metadata.prompt_lens[index] else None
                for index in range(len(ids))
            ],
        )

    def sample_tokens(self, _grammar: GrammarOutput | None) -> NoReturn:
        raise RuntimeError("a pooling step samples nothing")
