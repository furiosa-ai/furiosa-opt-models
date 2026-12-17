"""Origin-grouped physical conservation diffs between adjacent IR representations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import Each, Run, ScheduleIr, SsaSchedule, Step, to_schedule_ir
from ..ir.schedule import method as sm
from ..ir.visa import VisaIr
from ..machine import Compiler, Machine
from ..result import Err
from ..structures.graph import reachable

__all__ = [
    "BarrierExcess",
    "CodeOverflow",
    "HbmExcess",
    "StructuralDiff",
    "TransferChange",
    "diff",
]


@dataclass(frozen=True, slots=True)
class HbmExcess:
    """Extra HBM transfer volume attributed to one origin in the lower IR."""

    origin: str
    bytes: int


@dataclass(frozen=True, slots=True)
class BarrierExcess:
    """Synchronization edge in the lower IR not implied by upper-IR dependencies."""

    origin: str
    kind: str


@dataclass(frozen=True, slots=True)
class TransferChange:
    """Transfer engine mismatch for one origin between upper and lower IRs."""

    origin: str
    upper: str
    lower: str


@dataclass(frozen=True, slots=True)
class CodeOverflow:
    """PE code-size budget overrun detected in lowered RLIR text sections."""

    pe: int
    actual: int
    limit: int


@dataclass(frozen=True, slots=True)
class StructuralDiff:
    """Conservation violations attributed by origin across adjacent IR stages."""

    extra_hbm: tuple[HbmExcess, ...] = ()
    extra_barriers: tuple[BarrierExcess, ...] = ()
    transfer_changes: tuple[TransferChange, ...] = ()
    overflow_pes: tuple[CodeOverflow, ...] = ()

    @property
    def has_drift(self) -> bool:
        """Returns `True` when any conservation check found drift."""
        return any((self.extra_hbm, self.extra_barriers, self.transfer_changes, self.overflow_pes))

    def combine(self, other: StructuralDiff) -> StructuralDiff:
        """Monoid combination accumulating structural drift across multiple stages."""
        return StructuralDiff(
            self.extra_hbm + other.extra_hbm,
            self.extra_barriers + other.extra_barriers,
            self.transfer_changes + other.transfer_changes,
            self.overflow_pes + other.overflow_pes,
        )


def diff(
    upper: ScheduleIr | SsaSchedule | VisaIr,
    lower: VisaIr | RlIr,
    machine: Machine,
    *,
    compiler: Compiler | None = None,
) -> StructuralDiff:
    """Finds extra HBM spills, non-dependent barriers, transfer downgrades, and PE code overflow."""
    if isinstance(upper, SsaSchedule):
        upper = to_schedule_ir(upper)
    if isinstance(lower, RlIr) and isinstance(checked := lower.require_complete(), Err):
        sample = "; ".join(checked.error[:3])
        raise ValueError(
            f"incomplete RLIR ({len(lower.unsupported)} unsupported command(s)): {sample}"
        )

    def summarize_graph(
        graph: work.Graph,
    ) -> tuple[dict[str, int], dict[str, frozenset[str]]]:
        hbm_volume: dict[str, int] = defaultdict(int)
        engines: dict[str, set[str]] = defaultdict(set)
        for item in graph.items:
            if isinstance(item, work.Hbm):
                hbm_volume[item.origin] += item.bytes_count
                engines[item.origin].add(item.channel)
            elif isinstance(item, work.Link):
                engines[item.origin].add(item.kind)
        return dict(hbm_volume), {orig: frozenset(engs) for orig, engs in engines.items()}

    def collect_runs(steps: tuple[Step, ...]) -> tuple[Run, ...]:
        return tuple(
            run
            for step in steps
            for run in (
                (step,)
                if isinstance(step, Run)
                else collect_runs(step.body)
                if isinstance(step, Each)
                else (*collect_runs(step.then_body), *collect_runs(step.else_body))
            )
        )

    def reachability_map(edges: tuple[tuple[str, str], ...]) -> dict[str, frozenset[str]]:
        sources = frozenset(src for src, _ in edges)
        return {src: reachable((src,), edges) for src in sources}

    if isinstance(upper, VisaIr):
        upper_hbm, upper_engines = summarize_graph(upper.graph)
        upper_reach = reachability_map(
            tuple((edge.source, edge.target) for edge in upper.graph.edges)
        )
    else:
        sched_engines: dict[str, set[str]] = defaultdict(set)
        producers: dict[str, str] = {}
        edges_list: list[tuple[str, str]] = []
        for run in collect_runs(upper.body):
            match run.method:
                case sm.TdmaMethod() | sm.HbmMulticastMethod() | sm.ClusterSwapMethod():
                    sched_engines[run.named].add(work.Engine.TDMA)
                case sm.PdmaMethod():
                    sched_engines[run.named].add(work.Engine.PDMA)
                case sm.DirectMethod() | sm.SwitchMethod():
                    pass
            edges_list.extend(
                (prod, run.named)
                for operand in run.operands
                if (prod := producers.get(operand.name)) is not None and prod != run.named
            )
            for out_name in run.all_outputs():
                producers[out_name] = run.named
        upper_hbm = {}
        upper_engines = {orig: frozenset(engs) for orig, engs in sched_engines.items()}
        upper_reach = reachability_map(tuple(edges_list))

    lower_hbm, lower_engines = summarize_graph(lower.graph)

    extra_hbm = (
        tuple(
            HbmExcess(origin, delta)
            for origin in sorted(lower_hbm)
            if (delta := lower_hbm[origin] - upper_hbm.get(origin, 0)) > 0
        )
        if isinstance(upper, VisaIr)
        else ()
    )
    extra_barriers = tuple(
        BarrierExcess(edge.target, edge.reason)
        for edge in lower.graph.edges
        if edge.source != edge.target
        and edge.target not in upper_reach.get(edge.source, frozenset())
    )
    transfer_changes = tuple(
        TransferChange(
            origin,
            ",".join(sorted(upper_engines[origin])),
            ",".join(sorted(lower_engines[origin])),
        )
        for origin in sorted(upper_engines.keys() & lower_engines.keys())
        if upper_engines[origin] != lower_engines[origin]
    )
    _ = compiler
    pe = machine.chip.cluster.pe
    limit = pe.slices * pe.sram.dm
    overflow_pes = (
        tuple(
            CodeOverflow(pe_idx, text_size, limit)
            for pe_idx, text_size in enumerate(lower.pe_text)
            if text_size > limit
        )
        if isinstance(lower, RlIr)
        else ()
    )
    return StructuralDiff(
        extra_hbm=extra_hbm,
        extra_barriers=extra_barriers,
        transfer_changes=transfer_changes,
        overflow_pes=overflow_pes,
    )
