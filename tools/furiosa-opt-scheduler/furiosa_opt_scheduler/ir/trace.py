"""Fast single-pass streaming parser for profiler spans.tsv and spans.jsonl."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .program import FrozenMapping, SsaError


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


def _union_ns(ivs: list[tuple[int, int]]) -> int:
    if not ivs:
        return 0
    ivs.sort()
    tot, cs, ce = 0, ivs[0][0], ivs[0][1]
    for s, e in ivs[1:]:
        if s <= ce:
            ce = e if e > ce else ce
        else:
            tot += ce - cs
            cs, ce = s, e
    return tot + (ce - cs)


class _Acc:
    __slots__ = (
        "by_tid",
        "starts",
        "hits",
        "idx_ns",
        "call",
        "cell",
        "kernel",
        "task_ns",
        "rec",
        "att",
        "n",
    )

    def __init__(self, call: int | None, cell: str | None, kernel: str | None) -> None:
        self.by_tid: dict[int, list[tuple[int, int]]] = {}
        self.starts: dict[int, int] = {}
        self.hits: dict[int, int] = {}
        self.idx_ns: dict[int, int] = {}
        self.call, self.cell, self.kernel = call, cell, kernel or ""
        self.task_ns = self.rec = self.att = self.n = 0

    def add(
        self, tid: int, beg: int, dur: int, is_task: bool, idx: int | None, rec: int, att: int
    ) -> None:
        if is_task:
            self.task_ns = max(self.task_ns, dur)
            self.rec = max(self.rec, rec)
            self.att = max(self.att, att)
            return
        self.by_tid.setdefault(tid, []).append((beg, beg + dur))
        if tid not in self.starts or beg < self.starts[tid]:
            self.starts[tid] = beg
        self.n += 1
        if idx is not None:
            self.hits[idx] = self.hits.get(idx, 0) + 1
            self.idx_ns[idx] = self.idx_ns.get(idx, 0) + dur

    def build(self, path: str) -> TraceData:
        lost = max(0, self.att - self.rec)
        by_cl: dict[int, list[tuple[int, int]]] = {}
        cl_starts: dict[int, int] = {}
        use_div8 = bool(self.by_tid) and max(self.by_tid) >= 2
        for tid, ivs in self.by_tid.items():
            cid = tid // 8 if use_div8 else tid
            by_cl.setdefault(cid, []).extend(ivs)
            st_t = self.starts[tid]
            if cid not in cl_starts or st_t < cl_starts[cid]:
                cl_starts[cid] = st_t
        u_us = {c: _union_ns(iv) / 1000.0 for c, iv in by_cl.items()}
        st = list(cl_starts.values())
        skew = (max(st) - min(st)) / 1000.0 if len(st) >= 2 else 0.0
        tns = self.task_ns
        if tns <= 0 and self.by_tid:
            all_iv = [iv for ivs in self.by_tid.values() for iv in ivs]
            tns = max(e for _, e in all_iv) - min(s for s, _ in all_iv)
        return TraceData(
            path,
            self.call,
            self.cell,
            self.kernel,
            tns / 1000.0,
            self.rec,
            self.att,
            lost,
            lost > 0,
            FrozenMapping(u_us),
            skew,
            FrozenMapping(self.hits),
            FrozenMapping({k: v / 1000.0 for k, v in self.idx_ns.items()}),
            self.n,
        )


def load_trace(
    path: str | Path,
    *,
    launch: int | None = None,
    cell: str | None = None,
    kernel: str | None = None,
) -> TraceData:
    """Stream spans.tsv or spans.jsonl in one pass with optional launch/cell/kernel filters."""
    p = Path(path)
    if not p.exists():
        raise SsaError(f"trace file not found: {p}")
    acc = _Acc(launch, cell, kernel)
    if p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                cv = int(obj.get("call", obj.get("launch", 0)))
                if (launch is not None and cv != launch) or (cell and obj.get("cell") != cell):
                    continue
                if kernel and obj.get("kernel") != kernel:
                    continue
                if acc.call is None:
                    acc.call = cv
                elif cv != acc.call:
                    continue
                if not acc.kernel and obj.get("kernel"):
                    acc.kernel = str(obj["kernel"])
                raw_i = obj.get("index", obj.get("instruction_index"))
                is_t = obj.get("kind") == "task" or obj.get("name") == "Task"
                idx_v = int(raw_i) if (raw_i is not None and str(raw_i).isdigit()) else None
                acc.add(
                    int(obj.get("tid", 0)),
                    int(obj.get("begin", 0)),
                    int(obj.get("dur", 0)),
                    is_t,
                    idx_v,
                    int(obj.get("recorded", 0) or 0),
                    int(obj.get("attempted", 0) or 0),
                )
        return acc.build(str(p))

    l_str = str(launch) if launch is not None else None
    with p.open("r", encoding="utf-8", buffering=1 << 20) as fh:
        hdr = fh.readline()
        if not hdr:
            raise SsaError(f"empty trace file: {p}")
        cols = {nm: i for i, nm in enumerate(hdr.rstrip("\r\n").split("\t"))}
        ic = cols.get("call", cols.get("launch", -1))
        it, ib, idu = cols.get("tid", -1), cols.get("begin", -1), cols.get("dur", -1)
        inm, iix = cols.get("name", -1), cols.get("index", cols.get("instruction_index", -1))
        ik, ikd, ice = cols.get("kernel", -1), cols.get("kind", -1), cols.get("cell", -1)
        irec, iatt = cols.get("recorded", -1), cols.get("attempted", -1)
        if min(ib, idu) < 0:
            raise SsaError(f"trace TSV missing begin/dur columns: {p}")
        for line in fh:
            if not line or line == "\n":
                continue
            parts = line.rstrip("\r\n").split("\t")
            np = len(parts)
            if l_str is not None and 0 <= ic < np and parts[ic] != l_str:
                continue
            if cell is not None and 0 <= ice < np and parts[ice] != cell:
                continue
            if kernel is not None and 0 <= ik < np and parts[ik] != kernel:
                continue
            cv = int(parts[ic]) if (0 <= ic < np and parts[ic]) else 0
            if acc.call is None:
                acc.call, l_str = cv, str(cv)
            elif cv != acc.call:
                continue
            if acc.cell is None and 0 <= ice < np and parts[ice]:
                acc.cell = parts[ice]
            if not acc.kernel and 0 <= ik < np and parts[ik]:
                acc.kernel = parts[ik]
            is_t = (0 <= ikd < np and parts[ikd] == "task") or (
                0 <= inm < np and parts[inm] == "Task"
            )
            tid = int(parts[it]) if (0 <= it < np and parts[it]) else 0
            raw_ix = parts[iix] if 0 <= iix < np else ""
            idx_v = int(raw_ix) if raw_ix.isdigit() else None
            rec = int(parts[irec]) if (is_t and 0 <= irec < np and parts[irec]) else 0
            att = int(parts[iatt]) if (is_t and 0 <= iatt < np and parts[iatt]) else 0
            acc.add(tid, int(parts[ib]), int(parts[idu]), is_t, idx_v, rec, att)
    return acc.build(str(p))
