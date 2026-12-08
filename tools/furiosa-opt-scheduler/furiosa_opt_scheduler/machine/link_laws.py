"""Multi-chip PCIe link and collective topology physics laws."""

from __future__ import annotations

import math
from typing import Literal, NoReturn

from .spec import Machine


def _assert_never(val: NoReturn) -> NoReturn:
    raise AssertionError(f"unhandled variant: {val!r}")


def _check_nonneg(*vals: float) -> None:
    if any(v < 0 for v in vals):
        raise ValueError("law argument must be nonnegative")


def pcie_pair(m: Machine, size: int) -> float:
    _check_nonneg(size)
    return 5.0 + m.pcie_bidir_us_per_mib * size / 1_048_576.0


def pcie_p2p(m: Machine, size: int, *, to_hbm: bool = True) -> float:
    _check_nonneg(size)
    rate = 37.45 if to_hbm else m.pcie_bidir_us_per_mib * 7.5
    return 0.0 if size == 0 else 5.0 + rate * size / 1_048_576.0


def pcie_cross_pair(m: Machine, size: int, sharing: int) -> float:
    _check_nonneg(size, sharing - 1)
    up = 5.0 + m.pcie_upstream_us_per_mib * size * sharing / 1_048_576.0
    return max(pcie_pair(m, size), up)


def chip_reduce(machine: Machine, size: int, inner: int, outer: int, *, scatter: bool) -> float:
    _check_nonneg(size, inner - 1, outer - 1)
    stages = 1 if scatter else 2
    cost = pcie_pair(machine, math.ceil(stages * size * (inner - 1) / inner)) if inner > 1 else 0.0
    if outer > 1:
        cross = math.ceil(stages * size * (outer - 1) / (outer * inner))
        cost += pcie_cross_pair(machine, cross, machine.pair_chips)
    return cost


def collective_topology_us(
    machine: Machine,
    payload_bytes: int,
    topology: Literal["TP4", "2xTP2", "EP4"],
    *,
    top_k: int = 8,
    to_hbm: bool = True,
) -> float:
    """Price 4-chip collective under dual-switch 45.90 GB/s PCIe upstream bisection."""
    _check_nonneg(payload_bytes, top_k - 1)
    if payload_bytes == 0:
        return 0.0
    if not to_hbm:
        return pcie_p2p(machine, payload_bytes * 2, to_hbm=False)
    if topology == "TP4":
        mib = payload_bytes / 1_048_576.0
        lo = min(1.0, max(0.0, (mib - 0.5) * 2.0))
        hi = min(1.0, max(0.0, mib - 1.0))
        gbps = 22.3 + 6.2 * lo + 6.6 * hi
        return 5.0 + (3.0 * payload_bytes) / (gbps * 1000.0)
    if topology == "2xTP2":
        return pcie_pair(machine, payload_bytes)
    if topology == "EP4":
        c_b, l_b = math.ceil(payload_bytes * top_k * 0.5), math.ceil(payload_bytes * top_k * 0.25)
        return pcie_cross_pair(machine, c_b, machine.pair_chips) + pcie_pair(machine, l_b)
    _assert_never(topology)
