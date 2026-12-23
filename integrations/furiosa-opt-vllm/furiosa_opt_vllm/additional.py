"""The plugin's section of vLLM's `additional_config`: the options under its `furiosa` key."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    import furiosa_opt_engine as engine

# A chip or PE index, which no bool or float stands for.
Index = Annotated[int, Field(strict=True, ge=0)]


class Placement(BaseModel):
    """Physical chips, in rank order, and the half-open range `pes` of the PEs used on each."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chips: tuple[Index, ...]
    pes: tuple[Index, Index]

    @model_validator(mode="after")
    def placed(self) -> Placement:
        """The engine's placement decides which chips and PEs place a model."""
        try:
            _ = self.engine()
        except (ValueError, OverflowError) as error:
            raise PydanticCustomError("placement", str(error)) from None
        return self

    def engine(self) -> engine.Placement:
        """These chips and PEs as the engine's placement."""
        import furiosa_opt_engine as engine

        return engine.Placement(list(self.chips), range(*self.pes))


class Section(BaseModel):
    """The plugin's options, each at its default unless `additional_config["furiosa"]` sets it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    # Where the draft model loads; by default on the target's chips.
    draft_placement: Placement | None = None

    @classmethod
    def parse(cls, config: VllmConfig) -> Section:
        """The section of `config`'s `additional_config`, at its defaults without a `furiosa`
        key."""
        return Config.model_validate(config.additional_config).furiosa


class Config(BaseModel):
    """vLLM's `additional_config`, of which the plugin reads only the `furiosa` key."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    furiosa: Section = Section()
