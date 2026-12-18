"""SGLang Diffusion (`sglang.multimodal_gen`) discovers the platform and pipelines through package
entry points, apart from the language-model runtime's."""


def activate() -> str:
    """Return the platform class path for the `sglang.multimodal_gen.platforms` entry point."""
    return "furiosa_opt_sglang.diffusion.platform.Platform"


def register() -> None:
    """Serve the pipelines the engine computes in place of SGLang's own, at SGLang startup."""
    from furiosa_opt_sglang.diffusion import flux

    flux.register()
