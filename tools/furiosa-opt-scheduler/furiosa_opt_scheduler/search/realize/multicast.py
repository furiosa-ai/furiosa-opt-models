"""Realization verifier for 2- and 3-step `HbmMulticast` transfer expansions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir import schedule as sc
from ...ir.schedule.layout import DmTensor, HbmTensor, Tensor
from .collect import RealizedRun, Violation

__all__ = ["verify_hbm_multicast"]


def verify_hbm_multicast(
    named: str,
    matched: Sequence[RealizedRun],
    realized: Sequence[RealizedRun],
    tensors: Mapping[str, Tensor],
    dst_is_reg: bool,
) -> tuple[list[Violation], set[int], dict[str, tuple[sc.Operand, ...]]]:
    """Verifies exact `HbmMulticast` helper chain (`Tdma` + `HbmTensor` [+ `DmTensor`])."""
    site = f"realization.multicast.{named}"
    viols: list[Violation] = []
    hbm_idx = [i for i, e in enumerate(realized) if e.run.named == f"{named}_hbm"]
    dm_idx = (
        [i for i, e in enumerate(realized) if e.run.named == f"{named}_dm"] if dst_is_reg else []
    )
    by_hbm = {
        (realized[i].loops, realized[i].guards, realized[i].run.position): realized[i]
        for i in hbm_idx
    }
    by_dm = {
        (realized[i].loops, realized[i].guards, realized[i].run.position): realized[i]
        for i in dm_idx
    }
    if len(hbm_idx) != len(matched):
        viols.append(Violation(f"HbmMulticast write count mismatch for {named!r}", site))
    if dst_is_reg and len(dm_idx) != len(matched):
        viols.append(Violation(f"HbmMulticast DM read count mismatch for {named!r}", site))
    mc_ops: dict[str, tuple[sc.Operand, ...]] = {}
    for entry in matched:
        key = (entry.loops, entry.guards, entry.run.position)
        hbm_e = by_hbm.get(key)
        if hbm_e is None:
            viols.append(Violation(f"missing HbmMulticast HBM write for {named!r}", site))
            continue
        if hbm_e.run.method != sc.TdmaMethod():
            viols.append(Violation(f"HbmMulticast write must use Tdma for {named!r}", site))
        hbm_key = hbm_e.run.dst_tensor or hbm_e.run.output
        if not isinstance(tensors.get(hbm_key), HbmTensor):
            viols.append(Violation(f"HbmMulticast missing HbmTensor {hbm_key!r}", site))
        mc_ops[entry.run.bind] = hbm_e.run.operands
        if dst_is_reg:
            dm_e = by_dm.get(key)
            if dm_e is None:
                viols.append(Violation(f"missing HbmMulticast DM read for {named!r}", site))
                continue
            if dm_e.run.method != sc.TdmaMethod():
                viols.append(Violation(f"HbmMulticast DM read must use Tdma for {named!r}", site))
            dm_key = dm_e.run.dst_tensor or dm_e.run.output
            if not isinstance(tensors.get(dm_key), DmTensor):
                viols.append(Violation(f"HbmMulticast missing DmTensor {dm_key!r}", site))
            if dm_e.run.operands != (sc.Operand(name=hbm_e.run.bind),):
                viols.append(
                    Violation(f"HbmMulticast DM read operand mismatch for {named!r}", site)
                )
            if entry.run.operands != (sc.Operand(name=dm_e.run.bind),):
                viols.append(Violation(f"HbmMulticast final operand mismatch for {named!r}", site))
        elif entry.run.operands != (sc.Operand(name=hbm_e.run.bind),):
            viols.append(Violation(f"HbmMulticast final operand mismatch for {named!r}", site))
    return viols, set(hbm_idx) | set(dm_idx), mc_ops
