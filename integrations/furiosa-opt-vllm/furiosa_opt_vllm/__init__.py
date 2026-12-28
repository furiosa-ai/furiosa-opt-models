"""vLLM and vLLM-Omni platform plugin entry points, and the refusal startup and requests raise."""

from typing import final

from typing_extensions import override


@final
class Refused(ValueError):
    """An option the plugin cannot honor, and the requirement it violates."""

    # A plain exception: context managers and pickling set and read exception attributes.
    def __init__(self, option: str, requirement: str) -> None:
        super().__init__(option, requirement)
        self.option = option
        self.requirement = requirement

    @override
    def __str__(self) -> str:
        return f"furiosa-opt-vllm {self.requirement}"


def register() -> str:
    # vLLM imports this entry point during initialization, so importing vLLM here can cycle.
    return "furiosa_opt_vllm.platform.FuriosaPlatform"


def register_omni() -> str:
    return "furiosa_opt_vllm.diffusion.platform.Platform"
