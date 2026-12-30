"""SGLang's external registration entry point for the diffusion pipeline the engine computes."""

from sglang.multimodal_gen.registry import register_pipeline

from . import bindings
from .config import PipelineConfig
from .runner import Pipeline

__all__ = ["Pipeline", "PipelineConfig", "register"]


def register() -> None:
    """Replace SGLang's own pipeline of the checkpoint, which its registry keys by pipeline name."""
    register_pipeline(
        Pipeline,
        sampling_param_cls=bindings.Sampling,
        pipeline_config_cls=PipelineConfig,
        hf_model_paths=list(bindings.REPOSITORIES),
        model_detectors=[bindings.detect],
        overwrite=True,
    )


# SGLang imports external pipeline packages for their registration side effect.
register()
