"""SGLang discovers the platform and worker through package entry points."""

from collections.abc import Iterator
from contextlib import contextmanager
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
        return f"furiosa-opt-sglang {self.requirement}"


@contextmanager
def refusing(option: str) -> Iterator[None]:
    """Refuse `option` for the reason the engine or a check states in this context."""
    try:
        yield
    except Refused:
        raise
    except (NotImplementedError, ValueError) as error:
        raise Refused(option, str(error)) from None


def activate() -> str:
    """Return the platform class path for the `sglang.srt.platforms` entry point."""
    return "furiosa_opt_sglang.platform.Platform"


def register() -> None:
    """Install the plugin's hooks at SGLang startup."""
    from furiosa_opt_sglang.hooks import register

    register()
