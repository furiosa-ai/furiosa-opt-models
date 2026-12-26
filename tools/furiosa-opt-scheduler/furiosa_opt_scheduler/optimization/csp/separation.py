from ...structures.cycle import Cycle, PlanError

__all__ = ["Unresolved", "separate"]


class Unresolved(PlanError):
    pass


def separate(cycle: Cycle, paths: dict[str, dict[str, int]], ii: int) -> dict[str, int] | None:
    """Split a violated cyclic interval into the two possible precedence constraints."""
    jobs = cycle.jobs
    names = list(jobs)
    horizon = (cycle.depth + 1) * ii
    pairs = [
        (a, b) for i, a in enumerate(names) for b in names[:i] if jobs[a].locks & jobs[b].locks
    ]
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
