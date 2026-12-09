"""FetchTopology DFA, validated DM<->HBM/TU/Collective bridge pricing, and deduplication."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache

from ...cost.timeline import TimelineStep
from ...ir.program import AxisCut, Engine, FetchTopology, Op, ShapeTemplate, Space, TensorSpec
from ...machine.laws import chip_reduce, custom_broadcast, gather, pcie_p2p, store, transpose
from ...machine.spec import Machine


@dataclass(frozen=True, slots=True)
class BridgeCost:
    topology: FetchTopology
    steps: tuple[TimelineStep, ...]
    sram_pages: int = 0

    @property
    def total_us(self) -> float:
        return sum(s.us for s in self.steps)

    @property
    def cp_us(self) -> float:
        return sum(s.us for s in self.steps)

    def engine_us(self, engine: Engine) -> float:
        return sum(s.us for s in self.steps if s.engine == engine)


def tensor_sram_pages(template: ShapeTemplate, machine: Machine) -> int:
    if template.space != Space.DM or template.nbytes <= 0:
        return 0
    slices = max(1, min(template.active_slices, machine.slices_per_chip))
    per_slice = math.ceil(template.nbytes / slices)
    return max(1, math.ceil(per_slice / machine.sram_page_bytes))


_TOPO_AXES = frozenset({"TP4", "TP2Pair", "EP4"})


def _cuts_by_level(cuts: tuple[AxisCut, ...], level: str) -> tuple[AxisCut, ...]:
    return tuple(c for c in cuts if c.level == level)


def _topo_tag(cuts: tuple[AxisCut, ...]) -> tuple[AxisCut, ...]:
    return tuple(c for c in cuts if c.level == "chip" and c.axis in _TOPO_AXES)


def classify_fetch_topology(src: ShapeTemplate, dst: ShapeTemplate) -> FetchTopology:
    """Deterministic finite automaton classifying producer-to-consumer layout transitions."""
    bad = (Space.UNKNOWN, Space.TRF, Space.VRF)
    if src.space in bad or dst.space in bad or src.active_slices < 1 or dst.active_slices < 1:
        return FetchTopology.INVALID
    if _topo_tag(src.cuts) != _topo_tag(dst.cuts):
        return FetchTopology.INVALID
    if _cuts_by_level(src.cuts, "time") != _cuts_by_level(dst.cuts, "time"):
        return FetchTopology.INVALID
    if src.space == dst.space and src.cuts == dst.cuts and src.active_slices == dst.active_slices:
        return FetchTopology.NOOP
    if _cuts_by_level(src.cuts, "chip") != _cuts_by_level(dst.cuts, "chip"):
        return FetchTopology.COLLECTIVE
    if src.space != dst.space:
        return (
            FetchTopology.DMA_TRANSFER
            if {src.space, dst.space} == {Space.HBM, Space.DM}
            else FetchTopology.INVALID
        )
    if src.space == Space.HBM:
        return FetchTopology.NOOP
    for lvl in ("cluster", "pe", "slice"):
        if _cuts_by_level(src.cuts, lvl) != _cuts_by_level(dst.cuts, lvl):
            return FetchTopology.SLICE_SWITCH
    return FetchTopology.DIRECT_TU


@lru_cache(maxsize=65536)
def _price_bridge_default(
    src: ShapeTemplate, dst: ShapeTemplate, machine: Machine
) -> BridgeCost | None:
    topo = classify_fetch_topology(src, dst)
    if topo == FetchTopology.INVALID:
        return None
    if topo == FetchTopology.NOOP:
        return BridgeCost(topo, (), 0)
    nbytes = max(src.nbytes, dst.nbytes)
    if topo == FetchTopology.DIRECT_TU:
        per_slice = max(32, math.ceil(nbytes / max(1, dst.active_slices)))
        flits = max(1, math.ceil(per_slice / 32.0))
        us = transpose(machine, flits, 1, 1)
        return BridgeCost(topo, (TimelineStep("bridge", Engine.MAIN, us),), 0)
    if topo == FetchTopology.SLICE_SWITCH:
        per_slice = max(32, math.ceil(nbytes / max(1, dst.active_slices)))
        cross_cl = _cuts_by_level(src.cuts, "cluster") != _cuts_by_level(dst.cuts, "cluster")
        us = custom_broadcast(machine, per_slice, ring_size=256 if cross_cl else 64)
        if cross_cl:
            us += machine.sync_us
        return BridgeCost(topo, (TimelineStep("bridge", Engine.MAIN, us),), 0)
    if topo == FetchTopology.DMA_TRANSFER:
        if src.space == Space.HBM and dst.space == Space.DM:
            us = gather(machine, nbytes, trusted=True) if nbytes > 0 else 0.0
            pages = tensor_sram_pages(dst, machine)
            return BridgeCost(
                topo, (TimelineStep("bridge", Engine.DMA, us, hbm_bytes=nbytes),), pages
            )
        us = (
            store(machine, nbytes, src.run_bytes, active_slices=src.active_slices)
            if nbytes > 0
            else 0.0
        )
        return BridgeCost(topo, (TimelineStep("bridge", Engine.DMA, us, hbm_bytes=nbytes),), 0)
    if machine.chips >= 4:
        us = chip_reduce(machine, nbytes, 2, 2, scatter=False)
    else:
        us = pcie_p2p(machine, nbytes, to_hbm=(dst.space == Space.HBM))
    return BridgeCost(topo, (TimelineStep("bridge", Engine.COLLECTIVE, us, pcie_bytes=nbytes),), 0)


def price_bridge(
    src: ShapeTemplate, dst: ShapeTemplate, machine: Machine, *, name: str = "bridge"
) -> BridgeCost | None:
    """Price legal transition between ShapeTemplates; returns None on FetchTopology.INVALID."""
    bc = _price_bridge_default(src, dst, machine)
    if bc is None or name == "bridge" or not bc.steps:
        return bc
    renamed = tuple(
        TimelineStep(
            name, s.engine, s.us, s.deps, s.pcie_bytes, s.hbm_bytes, s.sram_pages, s.op_index
        )
        for s in bc.steps
    )
    return BridgeCost(bc.topology, renamed, bc.sram_pages)


def external_template(ts: TensorSpec | None) -> ShapeTemplate:
    if ts is None:
        return ShapeTemplate(Space.HBM, "bf16", (), (), 512, 256)
    dims = tuple(ts.axes.items())
    return ShapeTemplate(
        space=ts.space,
        dtype=ts.dtype,
        dims=dims,
        cuts=(),
        active_slices=512,
        run_bytes=256,
        nbytes_override=ts.nbytes if ts.nbytes > 0 else None,
    )


def dedup_external_input_bridges(
    op: Op,
    in_cuts: tuple[ShapeTemplate, ...],
    internal_vids: set[int],
    tensors: Mapping[int, TensorSpec],
    machine: Machine,
) -> tuple[tuple[int, int, BridgeCost], ...] | None:
    """Return deduplicated (port_idx, vid, BridgeCost) for external inputs; None if any invalid."""
    seen: set[tuple[int, tuple[object, ...]]] = set()
    out: list[tuple[int, int, BridgeCost]] = []
    for port, vid in enumerate(op.inputs):
        if vid in internal_vids or port >= len(in_cuts):
            continue
        dst = in_cuts[port]
        key = (vid, dst.canonical_key())
        if key in seen:
            continue
        seen.add(key)
        src = external_template(tensors.get(vid))
        bc = price_bridge(src, dst, machine, name=f"ext_in:{op.name}:{vid}")
        if bc is None:
            return None
        if bc.steps:
            out.append((port, vid, bc))
    return tuple(out)


def dedup_external_output_bridges(
    op: Op,
    out_cuts: tuple[ShapeTemplate, ...],
    external_outputs: Iterable[int],
    tensors: Mapping[int, TensorSpec],
    machine: Machine,
) -> tuple[tuple[int, int, BridgeCost], ...] | None:
    """Return deduplicated (port_idx, vid, BridgeCost) for external outputs; None if any invalid."""
    ext_set = set(external_outputs)
    seen: set[tuple[int, tuple[object, ...]]] = set()
    out: list[tuple[int, int, BridgeCost]] = []
    for port, vid in enumerate(op.outputs):
        if vid not in ext_set or port >= len(out_cuts):
            continue
        src = out_cuts[port]
        key = (vid, src.canonical_key())
        if key in seen:
            continue
        seen.add(key)
        dst = external_template(tensors.get(vid))
        bc = price_bridge(src, dst, machine, name=f"ext_out:{op.name}:{vid}")
        if bc is None:
            return None
        if bc.steps:
            out.append((port, vid, bc))
    return tuple(out)
