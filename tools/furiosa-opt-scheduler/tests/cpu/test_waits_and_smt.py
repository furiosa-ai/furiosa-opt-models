"""Unit tests for scoped wait-elision checker (S5) and optional test-time Z3 SMT cross-checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from furiosa_opt_scheduler.ir.rlir import load_rlir
from furiosa_opt_scheduler.search.proof.cert import WaitStatus
from furiosa_opt_scheduler.search.proof.waits import intervals_overlap, verify_wait_elision

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_wait_elision_v2_returns_incomplete_cleanly_s5() -> None:
    raw = {
        "schema": "rlir-structure/v2",
        "commands": [
            {"path": "root/0", "kind": "DmaCommand", "context": "dma", "begin": 0, "end": 1000},
            {
                "path": "root/1",
                "kind": "RenegadeCommand",
                "context": "main",
                "begin": 0,
                "end": 1000,
            },
        ],
    }
    wv = verify_wait_elision(load_rlir(raw))
    assert wv.status == WaitStatus.INCOMPLETE
    assert wv.races == ()


def test_wait_elision_v3_safe_race_cycle_duplicate_and_missing_io() -> None:
    g_safe = load_rlir(FIXTURES / "decoder_layer.rlir.json")
    wv = verify_wait_elision(g_safe)
    assert wv.status == WaitStatus.SAFE and wv.checked_pairs >= 2

    # Dropping deps on root/1 exposes a RAW race between root/0 (dma write) and root/1 (main read).
    raw_race = {
        "schema": "rlir-structure/v3",
        "commands": [
            {
                "path": "root/0",
                "kind": "Dma",
                "context": "dma",
                "reads": [{"space": "hbm", "range": [0, 64]}],
                "writes": [{"space": "dm", "pages": [[0, 0, 64]]}],
            },
            {
                "path": "root/1",
                "kind": "Tu",
                "context": "main",
                "reads": [{"space": "dm", "pages": [[0, 0, 64]]}],
                "writes": [{"space": "dm", "pages": [[1, 0, 64]]}],
            },
        ],
    }
    wv_race = verify_wait_elision(load_rlir(raw_race))
    assert wv_race.status == WaitStatus.RACE and len(wv_race.races) == 1

    # Cycle rejected as INVALID_GRAPH.
    raw_cyc = {
        "schema": "rlir-structure/v3",
        "commands": [
            {
                "path": "root/0",
                "kind": "Dma",
                "context": "dma",
                "deps": ["root/1"],
                "reads": [{"space": "hbm", "range": [0, 64]}],
                "writes": [],
            },
            {
                "path": "root/1",
                "kind": "Tu",
                "context": "main",
                "deps": ["root/0"],
                "reads": [],
                "writes": [{"space": "dm", "pages": [[0, 0, 64]]}],
            },
        ],
    }
    assert verify_wait_elision(load_rlir(raw_cyc)).status == WaitStatus.INVALID_GRAPH

    # Duplicate path rejected.
    raw_dup = {
        "schema": "rlir-structure/v3",
        "commands": [
            {
                "path": "root/0",
                "kind": "Dma",
                "context": "dma",
                "reads": [{"space": "hbm", "range": [0, 64]}],
                "writes": [],
            },
            {
                "path": "root/0",
                "kind": "Dma",
                "context": "dma",
                "reads": [{"space": "hbm", "range": [0, 64]}],
                "writes": [],
            },
        ],
    }
    assert verify_wait_elision(load_rlir(raw_dup)).status == WaitStatus.INVALID_GRAPH

    # Missing directional reads/writes on data command rejected.
    raw_miss = {
        "schema": "rlir-structure/v3",
        "commands": [
            {"path": "root/0", "kind": "Dma", "context": "dma", "reads": [], "writes": []}
        ],
    }
    assert verify_wait_elision(load_rlir(raw_miss)).status == WaitStatus.INVALID_GRAPH


def test_z3_cut_bijection_and_interval_overlap_crosscheck() -> None:
    """Optional test-time SMT proof of cut-index bijection and interval overlap soundness."""
    z3 = pytest.importorskip("z3")

    # 1. Prove (s, r) <-> s * tile + r is a bijection on [0, tiles) x [0, tile).
    tiles, tile = 8, 64
    s1, r1, s2, r2 = z3.Ints("s1 r1 s2 r2")
    solver = z3.Solver()
    solver.add(0 <= s1, s1 < tiles, 0 <= r1, r1 < tile)
    solver.add(0 <= s2, s2 < tiles, 0 <= r2, r2 < tile)
    solver.add(s1 * tile + r1 == s2 * tile + r2)
    solver.add(z3.Or(s1 != s2, r1 != r2))
    assert solver.check() == z3.unsat

    # 2. Cross-check half-open interval overlap predicate against Z3 existence of witness x.
    a = [("dm", 0, 100, 200)]
    b = [("dm", 0, 150, 250)]
    c = [("dm", 0, 200, 300)]
    assert intervals_overlap(a, b) is not None
    assert intervals_overlap(a, c) is None
    x = z3.Int("x")
    s_ov = z3.Solver()
    s_ov.add(100 <= x, x < 200, 150 <= x, x < 250)
    assert s_ov.check() == z3.sat
    s_disj = z3.Solver()
    s_disj.add(100 <= x, x < 200, 200 <= x, x < 300)
    assert s_disj.check() == z3.unsat
