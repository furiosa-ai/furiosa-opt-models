"""H3 native startup options; no model execution or framework scheduling lives here."""

from __future__ import annotations

from typing import cast

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload

import furiosa_opt_engine as engine


def validate_config(config: OmniDiffusionConfig) -> None:
    if config.streaming_output:
        raise NotImplementedError("H3 step execution does not support progressive streaming output")
    if config.step_execution:
        if config.max_num_seqs != 1:
            raise NotImplementedError("H3 step execution requires max_num_seqs=1")
        if config.cache_backend not in (None, "none"):
            raise NotImplementedError("native Omni step execution does not support cache_backend")
    revision = cast(engine.diffusion.H3Profile, engine.diffusion.Model.H3.profile).revision
    if config.revision not in (None, revision):
        raise NotImplementedError(f"H3 requires revision={revision}")
    config.revision = revision
    if resolve_offload(config).strategy is not OffloadStrategy.NONE:
        raise NotImplementedError(
            "the H3 engine owns encoder streaming and resident decoder weights"
        )
    if config.cache_backend not in (None, "none", "tea_cache"):
        raise NotImplementedError(f"H3 cache backend {config.cache_backend!r} is not implemented")
