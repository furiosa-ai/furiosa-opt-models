"""Diffusion pipelines served by vLLM-Omni."""


def register() -> str:
    return "furiosa_opt_vllm.diffusion.platform.Platform"
