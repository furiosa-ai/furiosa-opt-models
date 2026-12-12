"""Multi-path hardware translayout algebra enumerating all legal (src, dst) transitions."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

from ...cost.timeline import TimelineStep
from ...ir.program import AxisCut, Engine, FetchTopology, ShapeTemplate, Space
from ...machine import laws
from ...machine.pdma_fifo_laws import sram_pe_bcast_us
from ...machine.spec import Machine

TOPO_AXES = frozenset({"TP4", "TP2Pair", "EP4"})
PIPE_TIME_AXES = frozenset({"TilePipe", "CrossStage", "CrossHoist", "WavePreland"})


@dataclass(frozen=True, slots=True)
class TranslayoutOption:
    mode: str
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

    def with_name(self, name: str) -> TranslayoutOption:
        if not self.steps or name == "bridge":
            return self
        one = len(self.steps) == 1
        ren = tuple(replace(s, name=f"{name}:{self.mode if one else s.name}") for s in self.steps)
        return TranslayoutOption(self.mode, self.topology, ren, self.sram_pages)


def tensor_sram_pages(tpl: ShapeTemplate, m: Machine) -> int:
    if tpl.space != Space.DM or tpl.nbytes <= 0:
        return 0
    ps = math.ceil(tpl.nbytes / max(1, min(tpl.active_slices, m.slices_per_chip)))
    return max(1, math.ceil(ps / m.sram_page_bytes))


def cuts_by_level(cuts: tuple[AxisCut, ...], lvl: str) -> tuple[AxisCut, ...]:
    return tuple(c for c in cuts if c.level == lvl)


def dm_repl_factor(tpl: ShapeTemplate) -> int:
    spatial = [c.factor for c in tpl.cuts if c.level in ("cluster", "pe", "slice")]
    return 1 if not spatial else max(1, tpl.active_slices // max(1, math.prod(spatial)))


def dm_fanout(src: ShapeTemplate, dst: ShapeTemplate) -> int:
    """Cross-cluster/PE broadcast fanout when source (cluster, pe) cuts leave those levels."""
    src_cl, dst_cl = cuts_by_level(src.cuts, "cluster"), cuts_by_level(dst.cuts, "cluster")
    if src_cl == dst_cl:
        return 1
    repl = dm_repl_factor(dst)
    src_pe, dst_pe = cuts_by_level(src.cuts, "pe"), cuts_by_level(dst.cuts, "pe")
    if src_pe != dst_pe:
        return max(repl, math.prod(c.factor for c in (*src_cl, *src_pe)))
    if src_cl and dst_cl:
        return max(repl, math.prod(c.factor for c in src_cl))
    return repl


def topo_tag(cuts: tuple[AxisCut, ...]) -> tuple[AxisCut, ...]:
    return tuple(c for c in cuts if c.level == "chip" and c.axis in TOPO_AXES)


def classify_fetch_topology(src: ShapeTemplate, dst: ShapeTemplate) -> FetchTopology:
    if Space.UNKNOWN in (src.space, dst.space) or min(src.active_slices, dst.active_slices) < 1:
        return FetchTopology.INVALID
    if src.space in (Space.TRF, Space.VRF) or dst.space in (Space.TRF, Space.VRF):
        return FetchTopology.NOOP if src.space == dst.space else FetchTopology.INVALID
    if topo_tag(src.cuts) != topo_tag(dst.cuts):
        return FetchTopology.INVALID
    s_p = tuple(c for c in src.cuts if c.level == "time" and c.axis in PIPE_TIME_AXES)
    d_p = tuple(c for c in dst.cuts if c.level == "time" and c.axis in PIPE_TIME_AXES)
    if s_p != d_p:
        return FetchTopology.INVALID
    if src.space == dst.space and src.cuts == dst.cuts and src.active_slices == dst.active_slices:
        return FetchTopology.NOOP
    if cuts_by_level(src.cuts, "chip") != cuts_by_level(dst.cuts, "chip"):
        return FetchTopology.COLLECTIVE
    if src.space != dst.space:
        ok = {src.space, dst.space} == {Space.HBM, Space.DM}
        return FetchTopology.DMA_TRANSFER if ok else FetchTopology.INVALID
    if src.space == Space.HBM:
        return FetchTopology.NOOP
    for lvl in ("cluster", "pe", "slice"):
        if cuts_by_level(src.cuts, lvl) != cuts_by_level(dst.cuts, lvl):
            return FetchTopology.SLICE_SWITCH
    return FetchTopology.DIRECT_TU


def switch_main_us(m: Machine, ps: int, cross: bool, s0: int, fb: int) -> float:
    sf, fl = max(1, math.ceil(m.flit_bytes / fb)), max(1, math.ceil(ps / m.flit_bytes))
    base = laws.custom_broadcast(m, ps * sf, ring_size=256 if cross else 64)
    if s0 >= 32:
        base = max(base, laws.inter_transpose(m, max(1, (fl * sf) // 8), 8, s0))
    return base + (m.sync_us if cross else 0.0)


def strided_shatter_us(m: Machine, nb: int, run_bytes: int, launch_us: float) -> float:
    """Price sub-256B strided HBM<->DM burst shatter (~3.5 GB/s at 32 B inner run)."""
    eff_tbps = 0.0035 * (max(1, min(256, run_bytes)) / 32.0) * (m.stream_tbps / 1.40)
    return launch_us + nb / (eff_tbps * 1e6)


@lru_cache(maxsize=65536)
def options(src: ShapeTemplate, dst: ShapeTemplate, m: Machine) -> tuple[TranslayoutOption, ...]:
    topo = classify_fetch_topology(src, dst)
    if topo == FetchTopology.INVALID:
        return ()
    if topo == FetchTopology.NOOP:
        return (TranslayoutOption("noop", topo, ()),)

    def one(
        md: str,
        eng: Engine,
        us: float,
        hbm: int = 0,
        pcie: int = 0,
        pg: int = 0,
        sw: bool = False,
    ) -> TranslayoutOption:
        return TranslayoutOption(
            md, topo, (TimelineStep(md, eng, us, (), pcie, hbm, 0, -1, sw),), pg
        )

    nb = max(src.nbytes, dst.nbytes)
    ps = max(m.flit_bytes, math.ceil(nb / max(1, dst.active_slices)))
    if topo == FetchTopology.DIRECT_TU:
        tu = laws.transpose(m, max(1, math.ceil(ps / m.flit_bytes)), 1, 1)
        out = [
            one("direct_tu", Engine.MAIN, tu),
            one("switch_sub", Engine.SUB, tu * m.local_to_trf_main_speedup),
        ]
        if nb > 0:
            out.append(one("sram_tdma", Engine.DMA, laws.sram_tdma_copy(m, nb)))
        return tuple(out)

    if topo == FetchTopology.SLICE_SWITCH:
        src_cl, dst_cl = cuts_by_level(src.cuts, "cluster"), cuts_by_level(dst.cuts, "cluster")
        cross = src_cl != dst_cl
        repl = dm_fanout(src, dst) if cross else 1
        ssl, dsl = cuts_by_level(src.cuts, "slice"), cuts_by_level(dst.cuts, "slice")
        diff = [c.factor for c in ssl if c not in dsl and c.factor <= 64]
        diff += [c.factor for c in dsl if c not in ssl and c.factor <= 64]
        s0, fb = max(diff, default=1), min(m.flit_bytes, max(1, min(src.run_bytes, dst.run_bytes)))
        mu = switch_main_us(m, ps, cross, s0, fb)
        opts = [
            one("switch_main", Engine.MAIN, mu, sw=True),
            one("switch_sub", Engine.SUB, mu * m.sub_switch_parity, sw=True),
        ]
        if fb < m.flit_bytes:
            p2 = laws.ve(m, max(1, ps // 2)) + switch_main_us(
                m, ps, cross, s0, min(m.flit_bytes, fb * 2)
            )
            opts.append(one("packed_p2", Engine.MAIN, p2, sw=True))
        if nb > 0:
            st_u = laws.store(m, nb, src.run_bytes, active_slices=src.active_slices)
            if math.gcd(src.run_bytes, 256) < 256:
                al_st = laws.sram_tdma_copy(m, nb) + laws.store(
                    m, nb, 256, active_slices=src.active_slices
                )
                st_u = min(st_u, al_st)
            ga_b = nb * repl if (cross and not dst_cl and repl >= 4) else nb
            ga_u = laws.gather(m, ga_b, trusted=True)
            s_st, s_ga = (
                TimelineStep("repack_store", Engine.DMA, st_u, (), 0, nb),
                TimelineStep("repack_gather", Engine.DMA, ga_u, (0,), 0, ga_b),
            )
            opts.append(TranslayoutOption("hbm_repack", topo, (s_st, s_ga)))
            chunk_b = min(src.run_bytes, dst.run_bytes)
            xc_atom = math.gcd(src.run_bytes, dst.run_bytes, 256)
            if src.active_slices <= 8 and dst.active_slices >= 64:
                tdma_u = sram_pe_bcast_us(m, nb, src_pes=1, cross_cluster=cross)
            elif cross and xc_atom < 256:
                tdma_u = laws.dm_strided_transpose_us(
                    m, nb, chunk_bytes=xc_atom, cross_cluster=True
                )
            elif not cross and ssl != dsl and chunk_b <= 256:
                tdma_u = laws.dm_strided_transpose_us(
                    m, nb, chunk_bytes=chunk_b, cross_cluster=False
                )
            else:
                tdma_u = laws.sram_tdma_copy(m, nb, cross_cluster=cross, repl_factor=repl)
            if ssl != dsl:
                tdma_u = max(tdma_u, 6.5 * (2.0 / m.clock_ghz))
            opts.append(one("sram_tdma", Engine.DMA, tdma_u))
        if cross and ssl != dsl:
            sf = max(1, math.ceil(m.flit_bytes / fb))
            u1 = laws.custom_broadcast(m, ps * sf, ring_size=64)
            u2 = laws.custom_broadcast(m, ps, ring_size=64) + m.sync_us
            s1 = TimelineStep("switch_intra", Engine.MAIN, u1, (), 0, 0, 0, -1, True)
            s2 = TimelineStep("switch_cross", Engine.MAIN, u2, (0,), 0, 0, 0, -1, True)
            opts.append(TranslayoutOption("two_step_switch", topo, (s1, s2)))
        return tuple(opts)

    if topo == FetchTopology.DMA_TRANSFER:
        if src.space == Space.HBM and dst.space == Space.DM:
            pg = tensor_sram_pages(dst, m)
            if 0 < nb <= 4096 and dst.active_slices >= 256:
                ch = laws.small_broadcast_choice(m, nb, active_slices=dst.active_slices)
                s_ld = TimelineStep("load_1sl", Engine.DMA, m.one_slice_load_us, (), 0, nb, pg)
                s_bc = TimelineStep(
                    "sub_bcast_256", Engine.SUB, ch.sub_bcast_us, (0,), 0, 0, pg, -1, True
                )
                return (
                    TranslayoutOption("one_slice_sub_bcast", topo, (s_ld, s_bc), pg),
                    one("tdma_broadcast", Engine.DMA, ch.tdma_us, nb, 0, pg),
                )
            u = laws.gather(m, nb, trusted=True) if nb > 0 else 0.0
            has_dst_stride = any(c.level in ("cluster", "pe", "slice") for c in dst.cuts)
            if nb > 0 and dst.run_bytes < 256 and has_dst_stride:
                u = max(u, strided_shatter_us(m, nb, dst.run_bytes, m.gather_start_us))
            return (one("dma_gather", Engine.DMA, u, nb, 0, pg),)
        if nb > 0 and src.run_bytes == 128 and nb <= 131_072 and not src.cuts:
            u = laws.strided_view_transfer_us(
                m, nb, slice_stride_bytes=128, is_store=True
            ).latency_us
            return (one("dma_store", Engine.DMA, u, nb),)
        u = laws.store(m, nb, src.run_bytes, active_slices=src.active_slices) if nb > 0 else 0.0
        has_stride = any(c.level in ("cluster", "pe", "slice") for c in src.cuts)
        if nb > 0 and math.gcd(src.run_bytes, 256) < 256 and has_stride:
            if src.run_bytes < 256:
                u = max(u, strided_shatter_us(m, nb, src.run_bytes, m.store_launch_us))
            src_ps = max(m.flit_bytes, math.ceil(nb / max(1, src.active_slices)))
            sw_u = laws.inter_transpose(m, max(1, math.ceil(src_ps / m.flit_bytes) // 8), 8, 8)
            al_u = laws.store(m, nb, 256, active_slices=src.active_slices)
            s_sw = TimelineStep("regroup_switch", Engine.MAIN, sw_u, (), 0, 0, 0, -1, True)
            s_st = TimelineStep("aligned_store", Engine.DMA, al_u, (0,), 0, nb)
            return (
                one("dma_store", Engine.DMA, u, nb),
                TranslayoutOption("switch_regroup_store", topo, (s_sw, s_st)),
            )
        return (one("dma_store", Engine.DMA, u, nb),)

    u = (
        laws.chip_reduce(m, nb, 2, 2, scatter=False)
        if m.chips >= 4
        else laws.pcie_p2p(m, nb, to_hbm=(dst.space == Space.HBM))
    )
    return (one("collective", Engine.COLLECTIVE, u, 0, nb),)


def resolve(
    src: ShapeTemplate,
    dst: ShapeTemplate,
    m: Machine,
    *,
    mode: str | None = None,
    name: str = "bridge",
) -> TranslayoutOption | None:
    legal = options(src, dst, m)
    if not legal:
        return None
    if mode is not None:
        hit = next((o for o in legal if o.mode == mode), None)
        return hit.with_name(name) if hit is not None else None
    if len(legal) == 1:
        return legal[0].with_name(name)
    mains = [o for o in legal if o.steps and o.steps[0].engine == Engine.MAIN]
    best_m = min(mains, key=lambda o: o.total_us) if mains else None
    repack = next((o for o in legal if o.mode == "hbm_repack"), None)
    if best_m is None:
        pick = min(legal, key=lambda o: (o.total_us, o.mode))
    elif repack is not None and repack.total_us < best_m.total_us * 0.5:
        pick = repack
    else:
        pick = best_m
    return pick.with_name(name)
