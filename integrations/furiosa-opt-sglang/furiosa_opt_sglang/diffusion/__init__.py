"""SGLang external model package for the engine's supported diffusion families."""

from furiosa_opt_sglang.minimax_h3 import FuriosaMiniMaxH3Pipeline
from furiosa_opt_sglang.wan import FuriosaWanPipeline

__all__ = ["FuriosaMiniMaxH3Pipeline", "FuriosaWanPipeline"]
