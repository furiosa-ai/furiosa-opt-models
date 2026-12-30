"""Generate with a causal language model, whose calls select each row's token on the device."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from furiosa_opt_sglang.decoder.inputs import Inputs, Sampled, Token, forward
from furiosa_opt_sglang.decoder.runner import Runner

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo


@final
class Causal(Runner):
    """Generates with a causal language model, whose calls select each row's token on the device."""

    def issue(self, batch: ScheduleBatch) -> Sampled:
        """Submit the step's engine calls and return its result without waiting for them."""
        sampling = batch.sampling_info
        # SGLang fills the step's grammars as it builds a ForwardBatch, which the engine call skips.
        sampling.grammars = (
            [request.grammar for request in batch.reqs] if batch.has_grammar else None
        )
        # SGLang's overlap loop hands the step a copy that holds its penalties; its other loop hands
        # its own, which keeps changing.
        if sampling.penalizer_orchestrator is not None:
            sampling = sampling.copy_for_forward()
        if batch.return_logprob or not greedy(sampling):
            raise NotImplementedError(
                "sampling and scoring read scores the engine's calls do not return"
            )
        slots = batch.req_pool_indices.tolist()
        # A decoding request's one row is the token its last step selected.
        decode, running = batch.forward_mode.is_decode(), set(batch.decoding_reqs or ())
        feed = {
            i: token
            for i, request in enumerate(batch.reqs)
            if (decode or request in running) and (token := self.selected.get(slots[i])) is not None
        }
        steps = forward(self, batch, Inputs.scheduled(batch), every=False, feed=feed)
        calls = tuple((kept, tokens) for kept, tokens in steps if kept)
        for kept, tokens in calls:
            self.selected.update((slots[i], Token(tokens, row)) for row, (i, _) in enumerate(kept))
        return Sampled(calls, len(slots), self.model.decoder.device)


def greedy(sampling: SamplingBatchInfo) -> bool:
    """Whether the device's argmax selects the tokens SGLang's sampler would: a greedy step without
    penalties, grammar, logit bias or sampling masks."""
    return (
        sampling.is_all_greedy
        and not sampling.grammars
        and sampling.logit_bias is None
        and sampling.acc_additive_penalties is None
        and sampling.acc_scaling_penalties is None
        and sampling.sampling_mask_batch_indices is None
        and not sampling.has_custom_logit_processor
        and not sampling.has_watermark_candidates
    )
