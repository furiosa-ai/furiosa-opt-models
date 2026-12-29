from __future__ import annotations

from functools import reduce
from operator import and_
from typing import TYPE_CHECKING, Literal, NamedTuple

from ortools.sat.python import cp_model as cp

from .modulo import TICK, enforce_if

if TYPE_CHECKING:
    from .joint_modulo import Joint

__all__ = ["Launch"]


class Launch(NamedTuple):
    trips: int
    outer: int = 1
    boundary: Literal["Drain", "Pipeline"] | None = None

    def overlap(self, joint: Joint) -> int:
        return self.outer * sum(max(a.before for a, _ in row) for row in joint.rows.values())

    def objective(self, joint: Joint) -> cp.IntVar:
        model = joint.master.model
        boundary = sum(max(a.before + a.after for a, _ in row) for row in joint.rows.values())
        horizon = (joint.depth + 2 + self.trips) * joint.upper * TICK + boundary
        ceiling = 2 * horizon * self.outer
        before = sum(a.before * p for row in joint.rows.values() for a, p in row)
        alternatives = [pair for row in joint.rows.values() for pair in row]
        drain = model.new_bool_var("drain")
        if self.boundary or self.outer == 1:
            model.add(drain == int(self.boundary == "Drain"))
        endpoints: list[cp.IntVar] = []
        for index in range(2):
            finish = model.new_int_var(0, ceiling, "finish")
            endpoints.append(finish)
            ends: dict[str, cp.IntVar] = {}
            stores: dict[int, list[cp.IntVar]] = {}
            lengths: dict[int, list[cp.LinearExpr | int]] = {}
            period = joint.ii * TICK
            trips = self.trips * self.outer
            for task in joint.tasks:
                row = joint.rows[task.name]
                if task.name not in joint.starts and not (
                    task.tail and any(a.after for a, _ in row)
                ):
                    continue
                end = ends[task.name] = model.new_int_var(0, ceiling, task.name)
                length = sum(
                    (a.endpoints[index] if a.endpoints else a.ps or a.after) * p for a, p in row
                )
                if task.name in joint.starts:
                    start = joint.starts[task.name] * TICK
                    model.add(end >= start + length)
                    if index:
                        delay = length - period
                        enforce_if(model.add(end >= start + period + self.trips * delay), drain)
                        enforce_if(
                            model.add(end >= start + period + trips * delay), drain.negated()
                        )
                for src in task.tail:
                    model.add(end >= ends[src] + length)
                if task.name not in joint.starts:
                    mask = reduce(and_, (a.locks for a, _ in row))
                    if mask:
                        ready = model.new_int_var(0, ceiling, "ready")
                        model.add_max_equality(ready, [ends[src] for src in task.tail])
                        stores.setdefault(mask, []).append(ready)
                        lengths.setdefault(mask, []).append(length)
                one = before + end + (self.trips - 1) * period
                enforce_if(model.add(finish >= one * self.outer), drain)
                full = before + end + (trips - 1) * period
                enforce_if(model.add(finish >= full), drain.negated())
            for mask, releases in stores.items():
                if len(releases) > 1:
                    first = model.new_int_var(0, ceiling, "first")
                    model.add_min_equality(first, releases)
                    last = before + first + sum(lengths[mask])
                    one = last + (self.trips - 1) * period
                    enforce_if(model.add(finish >= one * self.outer), drain)
                    enforce_if(model.add(finish >= last + (trips - 1) * period), drain.negated())
            for group, release in zip(joint.locks, joint.releases, strict=True):
                load = sum(
                    (a.endpoints[index] if a.endpoints else a.ps) * pick
                    for a, pick in (alternatives[i] for i in group)
                )
                start = before + release * TICK
                model.add(finish >= start + load * trips)
                enforce_if(model.add(finish >= (start + load * self.trips) * self.outer), drain)
                if index and len(group) > 1:
                    self.backlog(joint, group, release, ends, drain)
        cost = model.new_int_var(0, ceiling, "midpoint")
        model.add(2 * cost + 1 >= sum(endpoints))
        return cost

    def backlog(
        self,
        joint: Joint,
        group: list[int],
        release: cp.IntVar,
        ends: dict[str, cp.IntVar],
        drain: cp.IntVar,
    ) -> None:
        model = joint.master.model
        rows = [(n, a, p) for n, row in joint.rows.items() for a, p in row]
        owners = {rows[i][0] for i in group}
        lengths = {
            i: rows[i][1].endpoints[1] if rows[i][1].endpoints else rows[i][1].ps for i in group
        }
        load = sum(lengths[i] * rows[i][2] for i in group)
        period = joint.ii * TICK
        for target in sorted(owners):
            selected = [rows[i][2] for i in group if rows[i][0] == target]
            if len(selected) != len(joint.rows[target]):
                continue
            # Only copies ordered after the last target may be absent from its serialized prefix.
            missing: list[cp.LinearExpr] = []
            for k in range(joint.depth + 1):
                for src in sorted(owners - {target}):
                    order = joint.orders.get((target, src, -k))
                    late = order if order is not None else joint.orders[src, target, k].negated()
                    maximum = max(lengths[i] for i in group if rows[i][0] == src)
                    missing.append(maximum * late)
            for trips, mode in ((self.trips, drain), (self.trips * self.outer, drain.negated())):
                loss = sum(missing[: trips * (len(owners) - 1)])
                end = release * TICK + trips * load - loss - (trips - 1) * period
                enforce_if(model.add(ends[target] >= end), mode)
