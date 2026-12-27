"""Hand the vocabulary scores of a step's rows to SGLang's own logits processor and sampler."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import accumulate
from typing import TYPE_CHECKING, cast, final

import torch
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    import furiosa_opt_engine as engine

    # Each call's scores, with the (request, row) pair each holds.
    Calls = Iterator[tuple[list[tuple[int, int]], engine.HbmTensor]]

# PyTorch erases element types from integer tensor list conversion.
integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


@final
class Rows:
    """The scores of a step's kept rows, read from the device one call at a time: a prompt whose
    every row is scored would otherwise hold the whole prompt's scores at once."""

    def __init__(self, calls: Calls, lengths: Sequence[int], vocabulary: int) -> None:
        self.calls = calls
        self.starts = (0, *accumulate(lengths))
        # The compiled vocabulary pads the checkpoint's.
        self.vocabulary = vocabulary
        # The last call's rows by their index in the step, and their scores.
        self.held: dict[int, int] = {}
        self.scores = torch.empty(0, vocabulary)

    def read(self, wanted: Sequence[int]) -> torch.Tensor:
        """The scores `[row, vocabulary]` of the step's rows `wanted`, which ascend and follow
        those of the read before."""
        scores = torch.empty(len(wanted), self.vocabulary)
        done = 0
        while done < len(wanted):
            taken = done
            while taken < len(wanted) and wanted[taken] in self.held:
                taken += 1
            if taken > done:
                scores[done:taken] = self.scores[[self.held[row] for row in wanted[done:taken]]]
                done = taken
                continue
            kept, output = next(self.calls)
            self.held = {self.starts[i] + offset: row for row, (i, offset) in enumerate(kept)}
            if kept:
                host = torch.as_tensor(output.to_host().numpy())
                self.scores = host[: len(kept), : self.vocabulary]
        return scores

    def finish(self) -> None:
        """Run the calls whose scores nothing read, which write the cache."""
        for _ in self.calls:
            pass


@final
class Processor(LogitsProcessor):
    """SGLang's logits processor over scores the engine computed: it chooses the rows to sample and
    the prompt rows to report logprobs of, and `Rows` stands in for the head it would run."""

    def __init__(self, config: object) -> None:
        super().__init__(config)
        # Read a long prompt's scores in chunks.
        self.input_logprob_processor.enable_logprobs_chunk = True

    @override
    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: Rows,
        logits_metadata: object,
        embedding_bias: torch.Tensor | None = None,
        use_logits_buffer: bool = True,
    ) -> torch.Tensor:
        return lm_head.read(integers(hidden_states))

    def process(self, rows: Rows, forward: ForwardBatch) -> LogitsProcessorOutput:
        """SGLang's logits output of the step whose kept rows' scores `rows` reads."""
        # The step's row indices stand in for the hidden rows SGLang selects from.
        output = self(forward.input_ids, torch.arange(rows.starts[-1]), rows, forward)
        rows.finish()
        return output


def every(starts: Sequence[int], lengths: Sequence[int]) -> bool:
    """Whether SGLang reads logprobs of a prompt row before the last, which it always reads."""
    return any(start < length - 1 for start, length in zip(starts, lengths, strict=True))
