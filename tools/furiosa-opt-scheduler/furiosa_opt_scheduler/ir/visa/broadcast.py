"""Broadcast-kind and SRAM/HBM occupancy extraction for VISA lowering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

from pydantic import Field

from ..mapping import At, Broadcast, Mapping, Modulo, Padding, Pair, Resize, Shift, Stride, Symbol
from ..schema import InputModel
from .ve import RawVauArgs

if TYPE_CHECKING:
    from .schema import RawVisaShape

__all__ = [
    "ParsedBroadcast", "Placement", "RawBroadcastBody", "RawBroadcastSpec",
    "RawContractionArgs", "RawSpecialFetchOption", "RawTableLookup", "RawTableLookupEntry",
    "RawTransposeArgs", "RawVeArgs", "RawVeSignature", "RawVruArgs", "RawVruNode",
    "RawVruOperand", "RemapLayout", "parse_broadcast",
]  # fmt: skip

SLICES_PER_PE = 64
SLICES_PER_CLUSTER = 256
PES_PER_CLUSTER = 4
CHIP_CLUSTERS = 2
BROADCAST_LABELS: dict[str, tuple[str, bool]] = {
    "Broadcast1": ("Broadcast1", True),
    "Dim1Broadcast": ("Broadcast1", True),
    "TransposedBroadcast1": ("TransposedBroadcast1", True),
    "TransposedDim1Broadcast": ("TransposedBroadcast1", True),
    "Broadcast01": ("Broadcast01", True),
    "Dim0Broadcast": ("Broadcast01", True),
    "Transpose": ("Transpose", False),
    "InterTranspose": ("InterTranspose", True),
    "CustomBroadcast": ("CustomBroadcast", False),
}


@dataclass(frozen=True, slots=True)
class ParsedBroadcast:
    """Resolved switch broadcast kind, ring size, and optional `(slice0, slice1)` dims."""

    label: str
    ring_size: int
    slice0: int | None = None
    slice1: int | None = None


class RawBroadcastBody(InputModel):
    """Parameter body for externally-tagged VISA `broadcast_kind` variants."""

    slice0: int | None = None
    slice1: int | None = None
    ring_size: int | None = None
    dim0_volume: int | None = None
    dim1_volume: int | None = None

    def resolve(self, label: str, *, use_slice0: bool) -> ParsedBroadcast:
        s0 = self.slice0 if self.slice0 is not None else self.dim0_volume
        s1 = self.slice1 if self.slice1 is not None else self.dim1_volume
        if self.ring_size is not None:
            ring = max(1, self.ring_size)
        elif s0 is not None and s1 is not None:
            ring = max(1, s0 * s1)
        elif use_slice0 and s0 is not None:
            ring = max(1, s0)
        else:
            ring = max(1, s0 or s1 or 1)
        out_s0 = max(1, s0) if (use_slice0 and s0 is not None) else None
        return ParsedBroadcast(label, ring, out_s0, max(1, s1) if s1 is not None else None)


class RawBroadcastSpec(InputModel):
    """Externally- or internally-tagged VISA `broadcast_kind` JSON payload."""

    broadcast1: RawBroadcastBody | None = Field(default=None, alias="Broadcast1")
    transposed_b1: RawBroadcastBody | None = Field(default=None, alias="TransposedBroadcast1")
    broadcast01: RawBroadcastBody | None = Field(default=None, alias="Broadcast01")
    transpose: RawBroadcastBody | None = Field(default=None, alias="Transpose")
    inter_transpose: RawBroadcastBody | None = Field(default=None, alias="InterTranspose")
    custom: RawBroadcastBody | None = Field(default=None, alias="CustomBroadcast")
    dim1: RawBroadcastBody | None = Field(default=None, alias="Dim1Broadcast")
    transposed_dim1: RawBroadcastBody | None = Field(default=None, alias="TransposedDim1Broadcast")
    dim0: RawBroadcastBody | None = Field(default=None, alias="Dim0Broadcast")
    kind: str | None = None
    slice0: int | None = None
    slice1: int | None = None
    ring_size: int | None = None
    dim0_volume: int | None = None
    dim1_volume: int | None = None

    def resolve(self) -> ParsedBroadcast:
        tagged: tuple[tuple[str, RawBroadcastBody | None, bool], ...] = (
            ("Broadcast1", self.broadcast1, True),
            ("TransposedBroadcast1", self.transposed_b1, True),
            ("Broadcast1", self.dim1, True),
            ("TransposedBroadcast1", self.transposed_dim1, True),
            ("Broadcast01", self.broadcast01, True),
            ("Broadcast01", self.dim0, True),
            ("Transpose", self.transpose, False),
            ("InterTranspose", self.inter_transpose, True),
            ("CustomBroadcast", self.custom, False),
        )
        for label, body, use_s0 in tagged:
            if body is not None:
                return body.resolve(label, use_slice0=use_s0)
        raw_kind = self.kind or "Switch"
        label, use_s0 = BROADCAST_LABELS.get(
            raw_kind, (raw_kind, "Broadcast" in raw_kind and "Custom" not in raw_kind)
        )
        flat = RawBroadcastBody(
            slice0=self.slice0, slice1=self.slice1, ring_size=self.ring_size,
            dim0_volume=self.dim0_volume, dim1_volume=self.dim1_volume,
        )  # fmt: skip
        return flat.resolve(label, use_slice0=use_s0)


def parse_broadcast(raw: str | RawBroadcastSpec) -> ParsedBroadcast:
    """Parses string or structured `broadcast_kind` into canonical `ParsedBroadcast`."""
    if isinstance(raw, RawBroadcastSpec):
        return raw.resolve()
    text = str(raw)
    label, _ = BROADCAST_LABELS.get(text, (text, False))
    return ParsedBroadcast(label, 1, None)


@dataclass(frozen=True, slots=True)
class Placement:
    """Active cluster, PE, and slice occupancy extracted from a VISA shape's mappings."""

    clusters: int | None = None
    pes: int | None = None
    slices: int | None = None
    pe_mask: int = 0

    @classmethod
    def of(cls, shape: RawVisaShape | None) -> Placement:
        if shape is None or not shape.mappings:
            return cls()
        cl_map = shape.mappings.get("Cluster")
        part_maps = tuple(m for ax, m in shape.mappings.items() if ax in ("Partitioning", "Slice"))
        if cl_map is None and not part_maps:
            return cls()
        part_sl = math.prod(max(m.active_size(), 1) for m in part_maps) if part_maps else None

        def positions(node: Mapping) -> range | list[int]:
            match node:
                case Padding(inner=inner):
                    return positions(inner)
                case Pair(left=a, right=b):
                    stride = b.allocated()
                    right = positions(b)
                    return [i * stride + j for i in positions(a) for j in right]
                case At() | Broadcast() | Modulo() | Resize() | Shift() | Stride() | Symbol():
                    return range(node.active_size())
            assert_never(node)

        # Occupancy counts full PE equivalents; exclusion needs the actual padded addresses.
        mask = 0
        width = SLICES_PER_CLUSTER * (1 if cl_map else CHIP_CLUSTERS)
        if (not cl_map or cl_map.allocated() <= CHIP_CLUSTERS) and math.prod(
            m.allocated() for m in part_maps
        ) <= width:
            slots = [0]
            for mapping in part_maps:
                digit = positions(mapping)
                stride = mapping.allocated()
                slots = [s * stride + d for s in slots for d in digit]
            for c in positions(cl_map) if cl_map else range(1):
                for slot in slots:
                    mask |= 1 << (c * PES_PER_CLUSTER + slot // SLICES_PER_PE)
        if cl_map is not None:
            clusters = min(CHIP_CLUSTERS, max(1, cl_map.active_size()))
            per_cl = part_sl if part_sl is not None else 1
            pes = clusters * min(
                PES_PER_CLUSTER, max(1, (per_cl + SLICES_PER_PE - 1) // SLICES_PER_PE)
            )
            return cls(clusters, pes, clusters * per_cl, mask)
        assert part_sl is not None
        clusters = min(
            CHIP_CLUSTERS, max(1, (part_sl + SLICES_PER_CLUSTER - 1) // SLICES_PER_CLUSTER)
        )
        per_cl = (part_sl + clusters - 1) // clusters
        pes = clusters * min(PES_PER_CLUSTER, max(1, (per_cl + SLICES_PER_PE - 1) // SLICES_PER_PE))
        return cls(clusters, pes, part_sl, mask)


@dataclass(frozen=True, slots=True)
class RemapLayout:
    """Cross-cluster and cross-PE classification for an on-chip `Sram -> Sram` DMA."""

    pes: int
    slices: int | None
    cross_cluster: bool
    cross_pe: bool

    @classmethod
    def between(cls, src: RawVisaShape | None, dst: RawVisaShape | None) -> RemapLayout:
        in_pl, out_pl = Placement.of(src), Placement.of(dst)
        in_cl = src.mappings.get("Cluster") if src else None
        out_cl = dst.mappings.get("Cluster") if dst else None
        in_part = (
            tuple((ax, src.mappings[ax]) for ax in ("Partitioning", "Slice") if ax in src.mappings)
            if src
            else ()
        )
        out_part = (
            tuple((ax, dst.mappings[ax]) for ax in ("Partitioning", "Slice") if ax in dst.mappings)
            if dst
            else ()
        )
        max_cl = max(in_pl.clusters or 1, out_pl.clusters or 1)
        max_sl = max(in_pl.slices or 0, out_pl.slices or 0)
        cross_cl = (in_cl != out_cl and max_cl > 1) or (
            in_pl.clusters is not None
            and out_pl.clusters is not None
            and in_pl.clusters != out_pl.clusters
        )
        cross_pe = not cross_cl and in_part != out_part and max_sl > SLICES_PER_PE
        pes = in_pl.pes if in_pl.pes is not None else (out_pl.pes or 8)
        sl = in_pl.slices if in_pl.slices is not None else out_pl.slices
        return cls(pes, sl, cross_cl, cross_pe)


class RawVruOperand(InputModel):
    """One branch operand inside a VISA VRU reduction node."""

    rhs: str | InputModel | None = None


class RawVruNode(InputModel):
    """One node inside a VISA VRU reduction graph."""

    operands_per_branch: tuple[RawVruOperand, ...] = ()


class RawVruArgs(InputModel):
    """VRU reduction arguments carrying inter-slice adjacency operands."""

    nodes: tuple[RawVruNode, ...] = ()

    @property
    def has_inter_slice(self) -> bool:
        return any(
            ob.rhs == "AdjacentSlice" for node in self.nodes for ob in node.operands_per_branch
        )


class RawTableLookupEntry(InputModel):
    value_type: str = ""


class RawTableLookup(InputModel):
    value_type: str = ""
    paired_nibble: RawTableLookupEntry | None = Field(default=None, alias="PairedNibble")
    single_nibble: RawTableLookupEntry | None = Field(default=None, alias="SingleNibble")

    def output_dtype(self) -> str:
        if self.value_type:
            return self.value_type
        for entry in (self.paired_nibble, self.single_nibble):
            if entry is not None and entry.value_type:
                return entry.value_type
        return ""


class RawSpecialFetchOption(InputModel):
    table_lookup: RawTableLookup | str | None = None


class RawContractionArgs(InputModel):
    input_shape: RawVisaShape | None = None
    computation_shape: RawVisaShape | None = None
    output_shape: RawVisaShape | None = None
    trf_shape: RawVisaShape | None = None
    input_element_type: str = "Int8"
    trf_element_type: str = ""


class RawTransposeArgs(InputModel):
    input_shape: RawVisaShape | None = None
    te_input_shape: RawVisaShape | None = None
    element_type: str = ""


class RawVeSignature(InputModel):
    input_shape: RawVisaShape | None = None


class RawVeArgs(InputModel):
    execution_order: str = ""
    signature: RawVeSignature | None = None
    vau: RawVauArgs | None = None
    vru: RawVruArgs | None = None
    inter_slice: bool = False

    def is_inter_slice(self) -> bool:
        return self.inter_slice or (self.vru is not None and self.vru.has_inter_slice)
