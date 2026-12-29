from ortools.sat.python import cp_model

from ...structures.cycle import Cycle, PlanError

__all__ = ["Unresolved", "separate"]


class Unresolved(PlanError):
    pass


def separate(cycle: Cycle, paths: dict[str, dict[str, int]], ii: int) -> dict[str, int] | None:
    """Decide which periodic copies are adjacent before choosing individual starts."""
    jobs = cycle.jobs
    names = list(jobs)
    horizon = (cycle.depth + 1) * ii
    pairs = [
        (a, b) for i, a in enumerate(names) for b in names[:i] if jobs[a].locks & jobs[b].locks
    ]
    model = cp_model.CpModel()
    starts = {n: model.new_int_var(0, horizon - 1, n) for n in names}
    for src, distances in paths.items():
        for dst, delay in distances.items():
            if src != dst:
                model.add(starts[dst] >= starts[src] + delay)
    # Each start must lie between the end of one conflicting copy and the next copy's start.
    gaps: list[cp_model.IntVar] = []
    for a, b in pairs:
        gap = model.new_int_var(-cycle.depth - 1, cycle.depth, "")
        gaps.append(gap)
        model.add_linear_constraint(
            starts[a] - starts[b] - gap * ii, jobs[b].duration, ii - jobs[a].duration
        )
    slots: dict[str, cp_model.IntVar] = {}
    for n in names:
        if not any(n in pool.sizes for pool in cycle.pools):
            continue
        users = {m: max(j.deps[n], int(n in j.previous)) for m, j in jobs.items() if n in j.deps}
        limit = cycle.depth + 2 + max(users.values(), default=0)
        copies = model.new_int_var(1, limit, n)
        slots[n] = copies
        for m, d in users.items():
            model.add(starts[m] + jobs[m].duration <= starts[n] + (copies - d) * ii)
    for pool in cycle.pools:
        if pool.sizes:
            model.add(sum(slots[n] * size for n, size in pool.sizes.items()) <= pool.capacity)
    model.add_decision_strategy(gaps, cp_model.CHOOSE_MIN_DOMAIN_SIZE, cp_model.SELECT_MEDIAN_VALUE)
    model.add_decision_strategy(
        list(slots.values()), cp_model.CHOOSE_FIRST, cp_model.SELECT_MIN_VALUE
    )
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_deterministic_time = 10
    solver.parameters.cp_model_presolve = False
    solver.parameters.linearization_level = 0
    solver.parameters.search_branching = cp_model.FIXED_SEARCH
    status = solver.solve(model)
    if status == cp_model.OPTIMAL:
        return {n: solver.value(s) for n, s in starts.items()}
    if status == cp_model.INFEASIBLE:
        return None
    pending = [paths]
    for _ in range(1 << 16):
        if not pending:
            return None
        dist = pending.pop()
        times = {n: max(p.get(n, 0) for p in dist.values()) for n in names}
        if max(times.values()) >= horizon:
            continue
        copies = dict.fromkeys(names, 1)
        readers: dict[str, str] = {}
        for n, j in jobs.items():
            for src, d in j.deps.items():
                duration = dist[src][n] + j.duration
                count = (duration + ii - 1) // ii + max(d, int(src in j.previous))
                copies[src] = max(copies[src], count)
        if not all(pool.fits(copies) for pool in cycle.pools):
            continue
        choices: list[tuple[str, str, int]] = []
        for a, b in pairs:
            k, offset = divmod(times[b] - times[a], ii)
            if offset < jobs[a].duration or offset + jobs[b].duration > ii:
                k += int(offset >= jobs[a].duration)
                choices = [(b, a, jobs[b].duration - k * ii), (a, b, jobs[a].duration + k * ii)]
                break
        else:
            for n, j in jobs.items():
                for src, d in j.deps.items():
                    duration = times[n] + j.duration - times[src]
                    count = (duration + ii - 1) // ii + max(d, int(src in j.previous))
                    if count > copies[src]:
                        copies[src], readers[src] = count, n
            if all(pool.fits(copies) for pool in cycle.pools):
                return times
            # At least one allocation must shrink; its last reader must finish one period sooner.
            for src, dst in readers.items():
                job = jobs[dst]
                distance = max(job.deps[src], int(src in job.previous))
                choices.append((dst, src, job.duration - (copies[src] - 1 - distance) * ii))
        for src, dst, delay in choices:
            if dist[dst].get(src, -horizon) + delay > 0:
                continue
            following = dist.copy()
            for n, prefix in dist.items():
                if src not in prefix:
                    continue
                following[n] = prefix.copy()
                for m, suffix in dist[dst].items():
                    candidate = prefix[src] + delay + suffix
                    if candidate > prefix.get(m, -horizon):
                        following[n][m] = candidate
            pending.append(following)
    raise Unresolved("cyclic separation budget exhausted")
