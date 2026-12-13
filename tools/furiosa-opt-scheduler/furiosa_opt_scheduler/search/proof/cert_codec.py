"""Strict Pydantic v2 JSON codec for frozen proof certificates (TCB: zero solver imports)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, RootModel, ValidationError

from ...ir.program import FrozenMapping, SsaError
from ...machine.spec import format_pydantic_error
from ..space.cuts import DominanceWitness
from .cert import (
    DualProof,
    HierarchicalCertificate,
    LeafRecord,
    ProofCertificate,
    RegionCertificate,
)

CERT_CFG = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)


class DominanceSchema(BaseModel):
    model_config = CERT_CFG
    op_name: str
    loser: str
    winner: str
    step_map: list[int]


class DualSchema(BaseModel):
    model_config = CERT_CFG
    mode: str
    claimed_lb_us: float
    potentials: list[tuple[str, str, dict[str, float]]] = []
    path_ops: list[str] = []
    path_ports: list[tuple[int, int]] = []


class LeafSchema(BaseModel):
    model_config = CERT_CFG
    prefix: list[tuple[str, str]]
    lb_us: float
    status: str


class CertBaseSchema(BaseModel):
    model_config = CERT_CFG
    program_name: str
    chosen: dict[str, str]
    lower_bound_us: float
    upper_bound_us: float
    dominance_witnesses: list[DominanceSchema] = []
    domain_bounded: bool = False
    chips: int = 1
    op_order: list[str] | None = None
    order_mode: Literal["dag", "fixed"] = "dag"
    edge_bridges: dict[str, str] | None = None
    active_lower_bound_us: float = 0.0

    def tail_fields(
        self,
    ) -> tuple[
        tuple[DominanceWitness, ...],
        bool,
        int,
        tuple[str, ...] | None,
        str,
        FrozenMapping[str, str] | None,
    ]:
        wits = tuple(
            DominanceWitness(w.op_name, w.loser, w.winner, tuple(w.step_map))
            for w in self.dominance_witnesses
        )
        return (
            wits,
            self.domain_bounded,
            self.chips,
            None if self.op_order is None else tuple(self.op_order),
            self.order_mode,
            None if self.edge_bridges is None else FrozenMapping(self.edge_bridges),
        )


def base_kwargs(c: ProofCertificate | HierarchicalCertificate) -> dict[str, object]:
    return dict(
        program_name=c.program_name,
        chosen=c.chosen.to_dict(),
        lower_bound_us=c.lower_bound_us,
        upper_bound_us=c.upper_bound_us,
        dominance_witnesses=[
            DominanceSchema(
                op_name=w.op_name, loser=w.loser, winner=w.winner, step_map=list(w.step_map)
            )
            for w in c.dominance_witnesses
        ],
        domain_bounded=c.domain_bounded,
        chips=c.chips,
        op_order=None if c.op_order is None else list(c.op_order),
        order_mode="fixed" if c.order_mode == "fixed" else "dag",
        edge_bridges=None if c.edge_bridges is None else c.edge_bridges.to_dict(),
        active_lower_bound_us=c.active_lower_bound_us,
    )


class FlatCertSchema(CertBaseSchema):
    kind: Literal["flat"] = "flat"
    engine_lbs: dict[str, float]
    dual_proofs: list[DualSchema] = []
    leaves: list[LeafSchema] = []

    def to_cert(self) -> ProofCertificate:
        duals = tuple(
            DualProof(
                d.mode,
                d.claimed_lb_us,
                tuple((u, v, FrozenMapping(mp)) for u, v, mp in d.potentials),
                tuple(d.path_ops),
                tuple(d.path_ports),
            )
            for d in self.dual_proofs
        )
        lvs = tuple(LeafRecord(tuple(lf.prefix), lf.lb_us, lf.status) for lf in self.leaves)
        return ProofCertificate(
            self.program_name,
            FrozenMapping(self.chosen),
            self.lower_bound_us,
            self.upper_bound_us,
            FrozenMapping(self.engine_lbs),
            duals,
            lvs,
            *self.tail_fields(),
            active_lower_bound_us=self.active_lower_bound_us,
        )

    @classmethod
    def from_cert(cls, c: ProofCertificate) -> FlatCertSchema:
        return cls.model_validate(
            base_kwargs(c)
            | dict(
                engine_lbs=c.engine_lbs.to_dict(),
                dual_proofs=[
                    DualSchema(
                        mode=d.mode,
                        claimed_lb_us=d.claimed_lb_us,
                        potentials=[(u, v, mp.to_dict()) for u, v, mp in d.potentials],
                        path_ops=list(d.path_ops),
                        path_ports=list(d.path_ports),
                    )
                    for d in c.dual_proofs
                ],
                leaves=[
                    LeafSchema(prefix=list(lf.prefix), lb_us=lf.lb_us, status=lf.status)
                    for lf in c.leaves
                ],
            )
        )


class RegionSchema(BaseModel):
    model_config = CERT_CFG
    region_name: str
    kind: str
    count: int
    active_arm: int | None = None
    cert: FlatCertSchema


class HierCertSchema(CertBaseSchema):
    kind: Literal["hierarchical"]
    outer_engine_lbs: dict[str, float]
    regions: list[RegionSchema] = []

    def to_cert(self) -> HierarchicalCertificate:
        regs = tuple(
            RegionCertificate(r.region_name, r.kind, r.count, r.active_arm, r.cert.to_cert())
            for r in self.regions
        )
        return HierarchicalCertificate(
            self.program_name,
            FrozenMapping(self.chosen),
            self.lower_bound_us,
            self.upper_bound_us,
            FrozenMapping(self.outer_engine_lbs),
            regs,
            *self.tail_fields(),
            active_lower_bound_us=self.active_lower_bound_us,
        )

    @classmethod
    def from_cert(cls, c: HierarchicalCertificate) -> HierCertSchema:
        return cls.model_validate(
            base_kwargs(c)
            | dict(
                kind="hierarchical",
                outer_engine_lbs=c.outer_engine_lbs.to_dict(),
                regions=[
                    RegionSchema(
                        region_name=r.region_name,
                        kind=r.kind,
                        count=r.count,
                        active_arm=r.active_arm,
                        cert=FlatCertSchema.from_cert(r.cert),
                    )
                    for r in c.regions
                ],
            )
        )


class CertEnvelope(RootModel[FlatCertSchema | HierCertSchema]):
    pass


def certificate_to_json(cert: ProofCertificate | HierarchicalCertificate) -> str:
    schema = (
        FlatCertSchema.from_cert(cert)
        if isinstance(cert, ProofCertificate)
        else HierCertSchema.from_cert(cert)
    )
    return schema.model_dump_json(indent=2)


def certificate_from_json(text: str) -> ProofCertificate | HierarchicalCertificate:
    try:
        return CertEnvelope.model_validate_json(text).root.to_cert()
    except ValidationError as exc:
        raise SsaError(format_pydantic_error(exc)) from exc
