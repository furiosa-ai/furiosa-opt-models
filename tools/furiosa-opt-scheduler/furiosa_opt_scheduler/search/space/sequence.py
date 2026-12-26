from collections.abc import Iterator
from dataclasses import replace
from itertools import product

from ...ir import mapping as mp
from ...ir.plan import Kind, Method
from ...ir.work import Engine
from .tiles import Rows

__all__ = ["sequences"]


def sequences(groups: list[Rows]) -> Iterator[Rows]:
    classes = {Kind.CONTRACT, Kind.TRANSFER}
    variable = sorted(
        {
            g[0].op.kind if g[0].op.kind in classes else Kind.POINTWISE
            for g in groups
            if len({r.op.method for r in g}) > 1
        }
    )
    for units in product((Engine.MAIN, Engine.SUB), repeat=len(variable)):
        assignment = dict(zip(variable, units, strict=True))
        selected: list[Rows] = []
        for group in groups:
            kind = group[0].op.kind
            unit = assignment.get(kind if kind in classes else Kind.POINTWISE)
            methods = {r.op.method for r in group}
            if len(methods) > 1 and unit:
                target = {Method(unit.value), Method(f"Switch<{unit.value}>")}
                if not methods & target:
                    target = {Method.TDMA if unit == Engine.MAIN else Method.PDMA}
                group = tuple(r for r in group if r.op.method in target)
            selected.append(group)
        if not all(selected):
            continue
        for rows in product(
            *(tuple(r for r in g if isinstance(r.op.sequence, mp.At)) for g in selected)
        ):
            yield rows
            advanced = list(rows)
            deferred = {
                i: replace(
                    row,
                    op=row.op.model_copy(
                        update={"sequence": mp.Shift(axis=mp.At(index=i), offset=1)}
                    ),
                )
                for i, row in enumerate(rows)
                if row.op.phase == "before"
            }
            for i, (row, group) in enumerate(zip(rows, selected, strict=True)):
                if row.op.phase != "body" or row.op.kind == Kind.VIEW:
                    continue
                shifted = next(
                    (
                        r
                        for r in group
                        if isinstance(r.op.sequence, mp.Shift)
                        and r.op.method == row.op.method
                        and r.op.routes == row.op.routes
                    ),
                    None,
                )
                if shifted:
                    advanced[i] = shifted
                    yield tuple(advanced)
                    if deferred:
                        yield tuple(deferred.get(j, r) for j, r in enumerate(advanced))
