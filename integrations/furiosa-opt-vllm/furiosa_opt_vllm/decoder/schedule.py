"""vLLM's schedulers for a decoder with recurrent state, which runs a prompt fast only in long
chunks: they schedule a prompt's next chunk whole or leave it to a later step."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

from typing_extensions import override
from vllm.v1.core.sched import async_scheduler, scheduler

if TYPE_CHECKING:
    from vllm.v1.request import Request


class Scheduler(scheduler.Scheduler):
    """Takes chunks of `long_prefill_token_threshold` tokens, which the platform sets to a call's
    rows."""

    @override
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        # vLLM asks the hook below for a chunk's length only under this flag.
        self.need_mamba_block_aligned_split = True

    @override
    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        """`num_new_tokens`, or none when the step's budget cut the chunk short."""
        chunk = min(
            self.scheduler_config.long_prefill_token_threshold, self.max_num_scheduled_tokens
        )
        left = request.num_tokens - request.num_computed_tokens
        return num_new_tokens if num_new_tokens >= min(left, chunk) else 0


@final
class AsyncScheduler(Scheduler, async_scheduler.AsyncScheduler):
    """The same for steps that overlap."""
