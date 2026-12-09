"""Fast single-pass streaming parser for profiler spans.tsv and spans.jsonl."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from .program import FrozenMapping, SsaError


class TimeSpan(NamedTuple):
    begin: int
    end: int


TraceRow = tuple[int, str, str, int, int, int, bool, int | None, int, int]


@dataclass(frozen=True, slots=True)
class TraceData:
    path: str
    selected_call: int | None
    selected_cell: str | None
    kernel: str
    task_us: float
    recorded: int
    attempted: int
    lost_hits: int
    truncated: bool
    cluster_union_us: FrozenMapping[int, float]
    cluster_skew_us: float
    index_hits: FrozenMapping[int, int]
    index_us: FrozenMapping[int, float]
    span_count: int


def union_duration_ns(spans: list[TimeSpan]) -> int:
    if not spans:
        return 0
    ordered = sorted(spans)
    tot, cs, ce = 0, ordered[0].begin, ordered[0].end
    for sp in ordered[1:]:
        if sp.begin <= ce:
            ce = max(ce, sp.end)
        else:
            tot, cs, ce = tot + ce - cs, sp.begin, sp.end
    return tot + ce - cs


def iter_trace_rows(p: Path) -> Iterator[TraceRow]:
    if p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not (s := line.strip()):
                    continue
                o = json.loads(s)
                ri = o.get("index", o.get("instruction_index"))
                ix = int(ri) if ri is not None and str(ri).isdigit() else None
                it = o.get("kind") == "task" or o.get("name") == "Task"
                yield (
                    int(o.get("call", o.get("launch", 0))),
                    str(o.get("cell") or ""),
                    str(o.get("kernel") or ""),
                    int(o.get("tid", 0)),
                    int(o.get("begin", 0)),
                    int(o.get("dur", 0)),
                    it,
                    ix,
                    int(o.get("recorded", 0) or 0),
                    int(o.get("attempted", 0) or 0),
                )
        return
    with p.open("r", encoding="utf-8", buffering=1 << 20) as fh:
        if not (hdr := fh.readline()):
            raise SsaError(f"empty trace file: {p}")
        cols = {nm: i for i, nm in enumerate(hdr.rstrip("\r\n").split("\t"))}
        g = cols.get
        ic, it, ib, idu = g("call", g("launch", -1)), g("tid", -1), g("begin", -1), g("dur", -1)
        inm, iix = g("name", -1), g("index", g("instruction_index", -1))
        ik, ikd, ice, irec, iatt = (
            g("kernel", -1),
            g("kind", -1),
            g("cell", -1),
            g("recorded", -1),
            g("attempted", -1),
        )
        if min(ib, idu) < 0:
            raise SsaError(f"trace TSV missing begin/dur columns: {p}")
        for line in fh:
            if not line or line == "\n":
                continue
            ps = line.rstrip("\r\n").split("\t")
            np = len(ps)
            s_ic = ps[ic] if 0 <= ic < np else ""
            cv = int(s_ic) if s_ic else 0
            s_kd = ps[ikd] if 0 <= ikd < np else ""
            s_nm = ps[inm] if 0 <= inm < np else ""
            is_t = s_kd == "task" or s_nm == "Task"
            rx = ps[iix] if 0 <= iix < np else ""
            s_it = ps[it] if 0 <= it < np else ""
            s_rec = ps[irec] if is_t and 0 <= irec < np else ""
            s_att = ps[iatt] if is_t and 0 <= iatt < np else ""
            yield (
                cv,
                ps[ice] if 0 <= ice < np else "",
                ps[ik] if 0 <= ik < np else "",
                int(s_it) if s_it else 0,
                int(ps[ib]),
                int(ps[idu]),
                is_t,
                int(rx) if rx.isdigit() else None,
                int(s_rec) if s_rec else 0,
                int(s_att) if s_att else 0,
            )


def load_trace(
    path: str | Path,
    *,
    launch: int | None = None,
    cell: str | None = None,
    kernel: str | None = None,
    clock_ghz: float = 2.0,
) -> TraceData:
    if clock_ghz <= 0.0:
        raise SsaError(f"clock_ghz must be positive, got {clock_ghz}")
    p = Path(path)
    if not p.exists():
        raise SsaError(f"trace file not found: {p}")
    by_tid: dict[int, list[TimeSpan]] = {}
    starts: dict[int, int] = {}
    hits: dict[int, int] = {}
    idx_ns: dict[int, int] = {}
    sel_call, sel_cell, sel_k = launch, cell, kernel or ""
    task_ns = rec_t = att_t = count = 0
    for cv, cl, kn, tid, beg, dur, is_t, ix, rec, att in iter_trace_rows(p):
        if (
            (launch is not None and cv != launch)
            or (cell and cl != cell)
            or (kernel and kn != kernel)
        ):
            continue
        if sel_call is None:
            sel_call = cv
        elif cv != sel_call:
            continue
        if sel_cell is None and cl:
            sel_cell = cl
        if not sel_k and kn:
            sel_k = kn
        if is_t:
            task_ns, rec_t, att_t = max(task_ns, dur), max(rec_t, rec), max(att_t, att)
            continue
        by_tid.setdefault(tid, []).append(TimeSpan(beg, beg + dur))
        starts[tid] = min(starts.get(tid, beg), beg)
        count += 1
        if ix is not None:
            hits[ix] = hits.get(ix, 0) + 1
            idx_ns[ix] = idx_ns.get(ix, 0) + dur
    lost = max(0, att_t - rec_t)
    by_cl: dict[int, list[TimeSpan]] = {}
    cl_st: dict[int, int] = {}
    div8 = bool(by_tid) and max(by_tid) >= 2
    for tid, spans in by_tid.items():
        cid = tid // 8 if div8 else tid
        by_cl.setdefault(cid, []).extend(spans)
        cl_st[cid] = min(cl_st.get(cid, starts[tid]), starts[tid])
    ticks_per_us = clock_ghz * 1000.0
    u_us = {c: union_duration_ns(iv) / ticks_per_us for c, iv in by_cl.items()}
    st = list(cl_st.values())
    skew = (max(st) - min(st)) / ticks_per_us if len(st) >= 2 else 0.0
    if task_ns <= 0 and by_tid:
        all_iv = [iv for spans in by_tid.values() for iv in spans]
        task_ns = max(s.end for s in all_iv) - min(s.begin for s in all_iv)
    head = (str(p), sel_call, sel_cell, sel_k, task_ns / ticks_per_us, rec_t, att_t, lost, lost > 0)
    ix_us = FrozenMapping({k: v / ticks_per_us for k, v in idx_ns.items()})
    return TraceData(*head, FrozenMapping(u_us), skew, FrozenMapping(hits), ix_us, count)
