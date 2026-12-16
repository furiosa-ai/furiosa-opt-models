"""Shared option-refusal errors for serving-framework adapters."""

from typing import ClassVar


class OptionRefused(ValueError):
    """Identify an unsupported option and the requirement that refused it."""

    framework: ClassVar[str]

    def __init__(self, option: str, requirement: str) -> None:
        super().__init__(option, requirement)
        self.option = option
        self.requirement = requirement

    def __str__(self) -> str:
        return f"{self.framework} {self.requirement}"
