"""The plugin's section of vLLM's `additional_config`: the options under its `furiosa` key."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# A chip or PE index, which no bool or float stands for.
Index = Annotated[int, Field(strict=True, ge=0)]


class Placement(BaseModel):
    """Physical chips, in rank order, and the half-open range `pes` of the PEs used on each."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chips: tuple[Index, ...]
    pes: tuple[Index, Index]

    @field_validator("chips")
    @classmethod
    def distinct(cls, chips: tuple[int, ...]) -> tuple[int, ...]:
        if not chips or len(set(chips)) < len(chips):
            raise PydanticCustomError("distinct", "Input should be one or more distinct chips")
        return chips

    @field_validator("pes")
    @classmethod
    def ascending(cls, pes: tuple[int, int]) -> tuple[int, int]:
        if pes[0] >= pes[1]:
            raise PydanticCustomError("ascending", "Input should be a nonempty half-open range")
        return pes


class Borrow(BaseModel):
    """Total fresh rows per chip at or below a maximum decode width."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")
    rows: Annotated[int, Field(strict=True, ge=1)]
    decode: Annotated[int, Field(strict=True, ge=1)]


class Section(BaseModel):
    """The plugin's options, each at its default unless `additional_config["furiosa"]` sets it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    # Where the draft model loads; by default on the chips the target leaves free.
    draft_placement: Placement | None = None
    balance_launches: bool | Literal["chip_batches"] = False
    sampling_threads: Annotated[int, Field(strict=True, ge=1)] = 16
    # What draws a row whose candidates hold its top-k but cannot certify vLLM's kernel:
    # its whole row through the kernel, or the candidates by exact arithmetic.
    rounding: Literal["kernel", "exact"] = "kernel"
    # What draws a sampled row of a decoder that draws on the device: the device, by exact
    # top-k and top-p, the engine deciding a row the device flags; the device alone from the
    # row's candidates, the next call queued behind the draw; or the host from the row's scores.
    draw: Literal["device", "chained", "host"] = "device"
    # The fewest prompt rows left at which a request resuming a cached prefix runs on every
    # chip, its history copied there; none keeps such a request on its owner.
    prefix_spread: Annotated[int, Field(strict=True, ge=2)] | None = None
    # Whether a prompt without a cached prefix runs its rows on every chip.
    spread: bool = True
    # The order a chip evicts cached blocks in: vLLM's, least recently used first; or `resume`,
    # which keeps a finished request's resume tails as long as its history and evicts first the
    # tails a resumed request passed and the blocks past its last resume position.
    eviction: Literal["lru", "resume"] = "lru"
    # The most rows a request counts toward its chip's load when the scheduler places it: its rows
    # a step on a decode server; none counts its whole uncomputed prompt.
    owner_rows: Annotated[int, Field(strict=True, ge=1)] | None = None
    # When a chip's share of a step's rows (--max-num-scheduled-tokens / chips) binds: while
    # decode runs, a chip's prompt rows taking at least `floor`; or `always`, as a prefill server's
    # worker cuts a chunk past it into a second launch.
    cap: Literal["decode", "always"] = "decode"
    # The prompt rows a chip still takes a step while its decode rows reach its share.
    floor: Annotated[int, Field(strict=True, ge=0)] = 32
    # The most prompt rows a chip takes a step while decode runs; none caps them by its share alone.
    pieces: Annotated[int, Field(strict=True, ge=1)] | None = None
    borrow: Borrow | None = None
    # Steps a new request waits for the chip that holds its prefix before another chip restores
    # it; none waits until that chip has room.
    holder: Annotated[int, Field(strict=True, ge=0)] | None = None
    # Steps a placed hand-off waits for its chip's blocks before another chip takes it; none waits
    # until its chip frees them.
    replace: Annotated[int, Field(strict=True, ge=0)] | None = None
    # Whether hand-offs and prompts of few rows left go ahead of longer prompts, a decode
    # server's order.
    tails: bool = False
    # The collections a step runs once its launches are submitted, in place of Python's own: the
    # youngest generation each step (`young`), and also the next one every <n> steps; none keeps
    # Python's own.
    collect: Literal["young"] | Annotated[int, Field(strict=True, ge=1)] | None = "young"
    # The directory the plugin's traces write to, one per server; none writes no trace.
    trace: Path | None = None
    # Native launch and completion timing, independent of the scheduler and KV evidence.
    host_trace: Path | None = None
    # Whether each load logs its blocks' bytes into `check-<pid>.log` of the trace directory, and
    # each step launch checks that it leaves the cache bytes it reads unchanged.
    check: bool = False

    @field_validator("trace", "host_trace")
    @classmethod
    def made(cls, trace: Path | None) -> Path | None:
        """Creates the trace directory each writer appends its file to."""
        if trace is not None:
            trace.mkdir(parents=True, exist_ok=True)
        return trace

    @model_validator(mode="after")
    def traced(self) -> Section:
        if self.check and self.trace is None:
            raise PydanticCustomError("traced", "Input should name a trace directory for the check")
        return self

    @classmethod
    def parse(cls, config: VllmConfig) -> Section:
        """The section of `config`'s `additional_config`, at its defaults without a `furiosa`
        key."""
        return Config.model_validate(config.additional_config).furiosa


class Config(BaseModel):
    """vLLM's `additional_config`, of which the plugin reads only the `furiosa` key."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    furiosa: Section = Section()
