"""Exact sweep-line DM-feasible tile, hoist, and shift warm-start choice selection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from ...ir.work import ComputeUnit
from ...structures import DemandSpan, peak_load
from .. import program as pg

__all__ = ["choose_hints"]


def choose_hints(program: pg.Program) -> tuple[int, ...]:
    """Selects DM-feasible largest-tile, greedily hoisted, shift-ready hint choices."""
    params = program.parameters
    n = len(params.operations)
    if n == 0:
        return ()

    allowed_ids: list[set[int] | None] = [None] * n
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    carry_groups: dict[int, set[int]] = defaultdict(set)
    for entry in program.laws:
        if not isinstance(entry, pg.law.Allowed):
            continue
        if len(entry.operations) == 1 and entry.tuples:
            op = entry.operations[0]
            ids = {tup[0] for tup in entry.tuples}
            prev = allowed_ids[op]
            allowed_ids[op] = ids if prev is None else (prev & ids)
        elif len(entry.operations) == 2 and entry.kind in (
            pg.AllowedKind.TILE_LOCK,
            pg.AllowedKind.CARRY_HOIST,
        ):
            ra, rb = find(entry.operations[0]), find(entry.operations[1])
            if ra != rb:
                parent[rb] = ra
            if entry.kind == pg.AllowedKind.CARRY_HOIST:
                carry_groups[find(entry.operations[0])].update(entry.operations)

    eff = [
        [c for c in chs if (al := allowed_ids[i]) is None or int(c.id) in al] or list(chs)
        for i, chs in enumerate(params.choices)
    ]

    preds: dict[int, set[int]] = {i: set() for i in range(n)}
    succs: dict[int, set[int]] = {i: set() for i in range(n)}
    for entry in program.laws:
        if (
            isinstance(entry, pg.law.Precedence)
            and entry.shape == 0
            and entry.distance == 0
            and entry.producer != entry.consumer
        ):
            preds[entry.consumer].add(entry.producer)
            succs[entry.producer].add(entry.consumer)
    is_load = {
        i
        for i in range(n)
        if succs[i]
        and all(
            int(params.tensors[int(u.tensor)].producer) < 0 for u in params.operations[i].inputs
        )
    }
    indeg = [len(preds[i]) for i in range(n)]
    ready_comp = {i for i in range(n) if indeg[i] == 0 and i not in is_load}
    ready_load = {i for i in range(n) if indeg[i] == 0 and i in is_load}
    order, done = list[int](), set[int]()

    def emit(x: int) -> None:
        done.add(x)
        order.append(x)
        for v in succs[x]:
            indeg[v] -= 1
            if indeg[v] == 0 and v not in done:
                (ready_load if v in is_load else ready_comp).add(v)

    while ready_comp or ready_load:
        if ready_comp:
            u = min(ready_comp)
            ready_comp.remove(u)
            emit(u)
            continue
        unblock = [
            (len(preds[c] - done), c)
            for c in range(n)
            if c not in done and c not in is_load and (preds[c] - done) <= ready_load
        ]
        if unblock:
            _, target_c = min(unblock)
            for ld in sorted(preds[target_c] - done):
                ready_load.discard(ld)
                emit(ld)
        else:
            ld = min(ready_load)
            ready_load.remove(ld)
            emit(ld)
    order.extend(i for i in range(n) if i not in done)
    pos = {op: idx for idx, op in enumerate(order)}

    mem_caps = [
        entry
        for entry in program.laws
        if isinstance(entry, pg.law.Capacity)
        and entry.resource
        in (
            pg.ResourceId.DM,
            pg.ResourceId.DM_PPN,
            pg.ResourceId.SLICE_DM,
            pg.ResourceId.TRF,
            pg.ResourceId.VRF,
        )
    ]

    def cap_margin(picks: Sequence[int]) -> int:
        worst = 1 << 60
        for cap in mem_caps:
            stat = 0
            spans: list[DemandSpan] = []
            for d in cap.demands:
                ow = d.owner
                if d.choice is not None and ow is not None and picks[ow] != d.choice:
                    continue
                if d.begin is None and not d.begins and not d.ends:
                    stat += d.amount
                    continue
                b = (
                    min(pos[k] for k in d.begins)
                    if d.begins
                    else (0 if d.begin is None else pos[d.begin])
                )
                e = n if not d.ends else max(pos[k] for k in d.ends) + 1
                if e > b and d.amount > 0:
                    spans.append(DemandSpan(b, e, d.amount))
            margin = cap.limit - (stat + peak_load(spans))
            if margin < worst:
                worst = margin
                if worst < 0:
                    return worst
        return worst

    axis_cap = {axis.name: axis.capacity for axis in params.axes}
    solo = next(iter(axis_cap.values()), 1) if len(axis_cap) == 1 else 1
    dom_ext = {frozenset(d): axis_cap.get(ax, solo) for ax, d in program.variables.tile_domains}
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    def best_choice(op: int, tile: int, hoisted: bool) -> int:
        cands = [c for c in eff[op] if c.tile == tile] or eff[op]
        hc = [c for c in cands if c.hoisted == hoisted] or cands
        min_d = min((c.costs[-1].duration.upper.nanoseconds for c in hc if c.costs), default=0.0)
        near = [
            c
            for c in hc
            if not c.costs or c.costs[-1].duration.upper.nanoseconds <= min_d * 1.01 + 1.0
        ]
        sc = [c for c in near if c.shift_max > 0] or near
        chosen = min(sc, key=lambda c: (
            c.costs[-1].duration.upper.nanoseconds if c.costs else 0.0,
            int(c.unit is ComputeUnit.MAIN),
        ))  # fmt: skip
        return int(chosen.id)

    grp_tiles: dict[int, list[int]] = {}
    grp_idx: dict[int, int] = {}
    grp_ext: dict[int, int] = {}
    picks = [int(eff[i][0].id) for i in range(n)]
    for root, members in groups.items():
        common_set: set[int] = {c.tile for c in eff[members[0]]}
        for i in members[1:]:
            common_set &= {c.tile for c in eff[i]}
        common = sorted(common_set)
        if not common:
            for i in members:
                picks[i] = best_choice(i, eff[i][0].tile, False)
            continue
        max_ext = dom_ext.get(frozenset(common), max(axis_cap.values(), default=1))
        cap_t = next((t for t in common if t >= max_ext), common[-1])
        cands_t = [t for t in reversed(common) if t <= cap_t]
        grp_tiles[root], grp_idx[root], grp_ext[root] = cands_t, 0, max_ext
        for i in members:
            picks[i] = best_choice(i, cands_t[0], False)

    while cap_margin(picks) < 0:
        shrinkable = [r for r, ts in grp_tiles.items() if grp_idx[r] + 1 < len(ts)]
        if not shrinkable:
            break
        best_r = max(
            shrinkable,
            key=lambda r: (
                grp_tiles[r][grp_idx[r]],
                max(
                    (
                        params.choices[i][picks[i]].costs[0].out_dm
                        + params.choices[i][picks[i]].costs[0].scratch_dm
                        for i in groups[r]
                        if params.choices[i][picks[i]].costs
                    ),
                    default=0,
                ),
            ),
        )
        grp_idx[best_r] += 1
        nt = grp_tiles[best_r][grp_idx[best_r]]
        for i in groups[best_r]:
            picks[i] = best_choice(i, nt, False)

    for root, ops_set in carry_groups.items():
        if root not in grp_tiles or grp_ext[root] > grp_tiles[root][grp_idx[root]]:
            continue
        cur_t = grp_tiles[root][grp_idx[root]]
        trial = list(picks)
        for i in ops_set:
            trial[i] = best_choice(i, cur_t, True)
        if cap_margin(trial) >= 0:
            picks = trial

    hoist_cands: list[tuple[float, int, int]] = []
    for i in range(n):
        if params.operations[i].inputs or params.choices[i][picks[i]].hoisted:
            continue
        cur_t = params.choices[i][picks[i]].tile
        h_id = best_choice(i, cur_t, True)
        if not params.choices[i][h_id].hoisted:
            continue
        cur_c, h_c = params.choices[i][picks[i]], params.choices[i][h_id]
        d_cur = cur_c.costs[-1].duration.upper.nanoseconds if cur_c.costs else 0.0
        d_h = h_c.costs[-1].duration.upper.nanoseconds if h_c.costs else d_cur
        if d_h < d_cur:
            dm_b = max(1, h_c.costs[0].out_dm if h_c.costs else 1)
            hoist_cands.append(((d_cur - d_h) / dm_b, i, h_id))

    hoist_cands.sort(key=lambda r: r[0], reverse=True)
    for _, op, h_id in hoist_cands:
        old = picks[op]
        picks[op] = h_id
        if cap_margin(picks) < 0:
            picks[op] = old
    return tuple(picks)
