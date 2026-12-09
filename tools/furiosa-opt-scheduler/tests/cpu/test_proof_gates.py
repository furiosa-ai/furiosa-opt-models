"""Tests for phase diagnosis, Amdahl gate, TCB compilability, ranking ratchet, and corpus."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from furiosa_opt_scheduler import (
    ActionKind,
    AdmissionStatus,
    BroadcastOpSpec,
    CampaignStatus,
    CompilabilityRule,
    Interval,
    LiveTensorSlot,
    Machine,
    MeasuredCell,
    PhaseDecomposition,
    PhaseEvidence,
    RankingCheck,
    RankingPair,
    RankingStatus,
    ScatterOpSpec,
    SearchSpec,
    SpanCheck,
    TargetCellSpec,
    WindowSample,
    admit_proposal,
    diagnose_phase,
    diagnose_step,
    grade_campaign,
    prove_interval_bounds,
    solve,
    verify_compilability,
    verify_corpus,
)
from furiosa_opt_scheduler.cli import main as cli_main
from furiosa_opt_scheduler.ir.program import FrozenMapping, Op, OpRole, Program, Space, TensorSpec
from furiosa_opt_scheduler.machine import engine_laws as el, kernel_laws as kl, laws

CORPUS_PATH = Path(__file__).resolve().parents[1] / "calibration" / "corpus.json"


def eval_interval(m: Machine, fn: Callable[[Machine], float]) -> Interval:
    iv = m.interval_pair()
    lo, hi = fn(iv.lo), fn(iv.hi)
    return Interval(min(lo, hi), max(lo, hi))


def eval_span_law(m: Machine, law: str, params: Mapping[str, Any]) -> Interval:
    if law == "grouped_weight_us":
        return eval_interval(
            m,
            lambda x: kl.grouped_weight_us(
                x,
                int(params["wdb0"]),
                groups=int(params["groups"]),
                kc=int(params["kc"]),
                nc=int(params["nc"]),
                web=float(params["web"]),
            ),
        )
    if law == "laws_gather":
        return eval_interval(m, lambda x: laws.gather(x, int(params["nbytes"])))
    raise AssertionError(f"unknown span law: {law}")


def eval_window_law(m: Machine, law: str, params: Mapping[str, Any]) -> Interval:
    if law == "compact_grouped_total":
        return eval_interval(
            m,
            lambda x: (
                kl.moe_dynamic_routing_us(
                    x,
                    int(params["total_rows"]),
                    int(params["groups"]),
                    int(params["out_dim"]),
                    per_slice_scatter_bytes=int(params["per_slice_scatter_bytes"]),
                    tile_k_bytes=int(params["tile_k_bytes"]),
                    expert_inner_dim=int(params["expert_inner_dim"]),
                ).total_us
                + kl.grouped_weight_us(
                    x,
                    int(params["wdb0"]),
                    groups=int(params["groups"]),
                    kc=int(params["kc"]),
                    nc=int(params["nc"]),
                    web=float(params["web"]),
                )
            ),
        )
    if law == "solve_attend_p256":
        rows, q_dim, ctx, kv_dim = (
            int(params["rows"]),
            int(params["q_dim"]),
            int(params["ctx"]),
            int(params["kv_dim"]),
        )
        ts = {
            0: TensorSpec(
                0,
                "q",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "Q": q_dim}),
                rows * q_dim * 2,
            ),
            1: TensorSpec(
                1,
                "kv",
                Space.HBM,
                "bf16",
                FrozenMapping({"Rows": rows, "Ctx": ctx, "KV": kv_dim}),
                int(params["kv_bytes"]),
            ),
            2: TensorSpec(
                2,
                "o",
                Space.DM,
                "bf16",
                FrozenMapping({"Rows": rows, "O": q_dim}),
                rows * q_dim * 2,
            ),
        }
        prog = Program(
            "attend_p256",
            (0, 1),
            (2,),
            (Op("attn", "attend", OpRole.ATTEND, (0, 1), (2,)),),
            FrozenMapping(ts),
        )
        sol = solve(prog, SearchSpec(machine=m))
        ib = prove_interval_bounds(prog, sol, m)
        return Interval(ib.l_phys_us, ib.u_phys_us)
    if law == "solve_recurrent_decode":
        b, v, k, d = (
            int(params["batch"]),
            int(params["v_heads"]),
            int(params["k_dim"]),
            int(params["d_dim"]),
        )
        ts = {
            0: TensorSpec(
                0, "q", Space.DM, "bf16", FrozenMapping({"Rows": b, "H": 1024}), b * 1024 * 2
            ),
            1: TensorSpec(
                1,
                "state",
                Space.HBM,
                "bf16",
                FrozenMapping({"B": b, "V": v, "K": k, "D": d}),
                b * v * k * d * 2,
            ),
            2: TensorSpec(
                2, "o", Space.DM, "bf16", FrozenMapping({"Rows": b, "H": 1024}), b * 1024 * 2
            ),
        }
        prog = Program(
            f"recurrent_b{b}",
            (0, 1),
            (2,),
            (Op("rec", "gdn_decode", OpRole.WY, (0, 1), (2,)),),
            FrozenMapping(ts),
        )
        sol = solve(prog, SearchSpec(machine=m))
        ib = prove_interval_bounds(prog, sol, m)
        return Interval(ib.l_phys_us, ib.u_phys_us)
    raise AssertionError(f"unknown window law: {law}")


def eval_ranking_arm(m: Machine, law: str, params: Mapping[str, Any], is_winner: bool) -> float:
    if law == "reduction_axis_placement":
        return kl.reduction_axis_placement_us(
            m,
            int(params["payload_bytes"]),
            int(params["reduce_slices"]),
            outer_stride=int(params["outer_stride"]),
            waves=int(params["waves"]),
        )
    if law == "sram_slot_feasibility_cost":
        chk = kl.sram_page_slots(
            m,
            tuple(int(x) for x in params["rotating_bytes"]),
            buffering=int(params["buffering"]),
            static_per_slice_bytes=tuple(int(x) for x in params["static_bytes"]),
            back_edge_pages=int(params["back_edge_pages"]),
        )
        base = laws.gather(m, int(params["tile_bytes"]))
        if chk.fits:
            return base
        overflow_bytes = (chk.total_pages - chk.limit_pages) * m.sram_page_bytes * m.slices_per_chip
        return base + laws.gather(m, overflow_bytes)
    if law == "moe_scatter_alignment":
        return kl.moe_dynamic_routing_us(
            m,
            int(params["total_rows"]),
            int(params["groups"]),
            int(params["out_dim"]),
            per_slice_scatter_bytes=int(params["per_slice_scatter_bytes"]),
        ).total_us
    if law == "dmn_bcast_vs_tdma_repl":
        if is_winner:
            return kl.dmn_broadcast_us(
                m,
                int(params["payload_bytes"]),
                int(params["span_slices"]),
                tiles=int(params["tiles"]),
            )
        return kl.tdma_slice_repl_read_us(m, int(params["nbytes"]), int(params["repl_factor"]))
    if law == "gqa_dm_vs_hbm_spill":
        kv_us = kl.grouped_weight_us(
            m, int(params["kv_bytes"]), groups=32, kc=1024, nc=2048, web=1.0
        )
        soft_us = kl.attend_softmax_bcast_us(
            m,
            int(params["rows"]),
            int(params["q_dim"]),
            int(params["ctx"]),
            int(params["kv_dim"]),
            4,
        )
        spill = int(params["spill_bytes"])
        return kv_us + soft_us + (laws.gather(m, spill) if spill > 0 else 0.0)
    if law == "chunked_out_hoist_vs_serial":
        out_b = int(params["out_bytes"])
        chunks = int(params["chunks"])
        per_chunk = out_b / chunks
        store_us = chunks * (m.store_launch_us + per_chunk / (m.stream_tbps * 1e6) + m.sync_us)
        xp_us = (
            el.dm_strided_transpose_us(m, out_b, chunk_bytes=256, cross_cluster=False)
            if bool(params["extra_dm_transpose"])
            else 0.0
        )
        return store_us + xp_us
    raise AssertionError(f"unknown ranking law: {law}")


def test_diagnose_telescoping_priority_branches_and_amdahl_gate() -> None:
    """Four-term telescoping decomposes exactly to zero residual and blocks Amdahl violations."""
    ev_patch = PhaseEvidence("proj", 100.0, 110.0, 160.0, 165.0, 168.0, noise_us=2.0)
    ev_mre = PhaseEvidence("sync_phase", 100.0, 110.0, 115.0, 185.0, 190.0, noise_us=2.0)
    ev_cal = PhaseEvidence("law_phase", 100.0, 110.0, 120.0, 125.0, 210.0, noise_us=2.0)
    ev_stop = PhaseEvidence("tight_phase", 100.0, 102.0, 103.0, 104.0, 104.5, noise_us=2.0)
    ev_floor = PhaseEvidence("bad_floor", 200.0, 210.0, 220.0, 225.0, 180.0, noise_us=2.0)
    ev_untrusted = PhaseEvidence("noisy_phase", 100.0, 110.0, 160.0, 165.0, 168.0, trusted=False)

    for ev in (ev_patch, ev_mre, ev_cal, ev_stop, ev_floor, ev_untrusted):
        dec = PhaseDecomposition.from_evidence(ev)
        assert dec.telescoping_residual_us(ev) == pytest.approx(0.0, abs=1e-9)

    assert diagnose_phase(ev_patch).action == ActionKind.PATCH_KERNEL
    assert diagnose_phase(ev_mre).action == ActionKind.FILE_COMPILER_MRE
    assert diagnose_phase(ev_cal).action == ActionKind.CALIBRATE_SCHEDULER
    assert diagnose_phase(ev_stop).action == ActionKind.STOP_NO_HEADROOM
    assert diagnose_phase(ev_floor).action == ActionKind.FLOOR_CONTRADICTED
    assert diagnose_phase(ev_untrusted).action == ActionKind.UNTRUSTED_TRACE

    # Amdahl conservation gate: 4.1 ms front (floor 2.0 ms -> max 2.1 ms saving) rejects -8.0 ms.
    front = PhaseEvidence("front_stage", 2000.0, 2100.0, 3900.0, 4000.0, 4100.0, noise_us=20.0)
    tail = PhaseEvidence("tail_stage", 5000.0, 5100.0, 5100.0, 5100.0, 5100.0, noise_us=10.0)
    untrusted = PhaseEvidence("drop_stage", 100.0, 120.0, 300.0, 310.0, 320.0, trusted=False)
    step = diagnose_step((front, tail, untrusted))
    assert step.ranked_targets[0].phase == "front_stage"
    assert step.has_contradiction

    rej = admit_proposal(step, ("front_stage",), 8000.0)
    assert not rej.admitted and rej.status == AdmissionStatus.REJECTED_AMDAHL
    assert rej.max_physical_saving_us == pytest.approx(2100.0)

    # Duplicate phase names cannot inflate the Amdahl ceiling.
    dup_rej = admit_proposal(step, ("front_stage", "front_stage", "front_stage"), 3000.0)
    assert dup_rej.status == AdmissionStatus.REJECTED_AMDAHL
    assert dup_rej.target_phases == ("front_stage",)

    ok = admit_proposal(step, ("front_stage",), 1800.0)
    assert ok.admitted and ok.status == AdmissionStatus.ADMITTED
    assert admit_proposal(step, ("drop_stage",), 50.0).status == AdmissionStatus.REJECTED_UNTRUSTED
    assert (
        admit_proposal(step, ("missing_phase",), 50.0).status
        == AdmissionStatus.REJECTED_UNKNOWN_PHASE
    )


def test_tcb_compilability_catches_all_four_static_rejection_rules() -> None:
    """TCB liveness checker catches KillBeforeReuse, 17-slot SRAM, 640-B scatter, and DMN > 128."""
    # 1. KillBeforeReuse: new_m born at step 2 while predecessor acc_m is still read at step 3.
    bad_reuse = (
        LiveTensorSlot("acc_m", 4096, born_step=0, last_read_step=3),
        LiveTensorSlot("new_m", 4096, born_step=2, last_read_step=5, loop_carried_prev="acc_m"),
    )
    v_reuse = verify_compilability(slots=bad_reuse)
    assert not v_reuse.passed
    assert any(v.rule == CompilabilityRule.KILL_BEFORE_REUSE for v in v_reuse.violations)

    # Fixed ordering: new_m born at step 4 strictly after acc_m's last_read_step=3.
    good_reuse = (
        LiveTensorSlot("acc_m", 4096, born_step=0, last_read_step=3),
        LiveTensorSlot("new_m", 4096, born_step=4, last_read_step=6, loop_carried_prev="acc_m"),
    )
    assert verify_compilability(slots=good_reuse).passed

    # 2. SRAM_DISTINCT_SLOTS: 17 tiny 64-B live DmTensors require 17 full 32 KiB pages > 16.
    tiny_17 = tuple(LiveTensorSlot(f"t{i}", 64, born_step=0, last_read_step=2) for i in range(17))
    v_sram = verify_compilability(slots=tiny_17)
    assert not v_sram.passed and v_sram.peak_sram_pages == 17
    assert any(v.rule == CompilabilityRule.SRAM_DISTINCT_SLOTS for v in v_sram.violations)

    # 3. SCATTER_ALIGNMENT: 640 B fails 256-B alignment while 1280 B passes.
    v_scat = verify_compilability(scatters=(ScatterOpSpec("bad_scatter", 640),))
    assert not v_scat.passed
    assert any(v.rule == CompilabilityRule.SCATTER_ALIGNMENT for v in v_scat.violations)
    assert verify_compilability(scatters=(ScatterOpSpec("good_scatter", 1280),)).passed

    # 4. DMN_RING_LIMIT: 4 * 64 = 256 > 128 fails intra-DMN, while 32 * 4 = 128 passes.
    v_dmn = verify_compilability(broadcasts=(BroadcastOpSpec("wide_bcast", 64, 4, intra_dmn=True),))
    assert not v_dmn.passed
    assert any(v.rule == CompilabilityRule.DMN_RING_LIMIT for v in v_dmn.violations)
    assert verify_compilability(
        broadcasts=(BroadcastOpSpec("ok_bcast", 32, 4, intra_dmn=True),)
    ).passed
    assert verify_compilability(
        broadcasts=(BroadcastOpSpec("cross_dmn", 64, 4, intra_dmn=False),)
    ).passed


def test_ranking_ratchet_and_campaign_completeness_grader() -> None:
    """RankingCheck catches flipped ordering and grade_campaign enforces completeness and digest."""
    consistent = RankingPair("p1", "fast", "slow", 100.0, 150.0, 2.0, 98.0, 148.0)
    flipped = RankingPair("p2", "fast", "slow", 100.0, 150.0, 2.0, 160.0, 140.0)
    noisy = RankingPair("p3", "a", "b", 100.0, 102.0, 3.0, 110.0, 95.0)

    r_ok = RankingCheck.evaluate((consistent, noisy))
    assert r_ok.passed and r_ok.status == RankingStatus.CONSISTENT
    assert r_ok.indistinguishable_ids == ("p3",)

    r_flip = RankingCheck.evaluate((consistent, flipped))
    assert not r_flip.passed and r_flip.status == RankingStatus.RANK_FLIPPED
    assert len(r_flip.violations) == 1 and r_flip.violations[0].pair_id == "p2"

    r_indist = RankingCheck.evaluate((noisy,))
    assert r_indist.passed and r_indist.status == RankingStatus.INDISTINGUISHABLE

    specs = (
        TargetCellSpec("b1_s1", reference_ms=10.0, hardware_scale=1.0),
        TargetCellSpec("b64_s1", reference_ms=20.0, hardware_scale=0.5),
    )
    ok_meas = (
        MeasuredCell("b1_s1", measured_ms=10.0, image_sha256="sha_a"),
        MeasuredCell("b64_s1", measured_ms=32.0, image_sha256="sha_a"),
    )
    g_ok = grade_campaign(specs, ok_meas)
    assert g_ok.complete and g_ok.status == CampaignStatus.COMPLETE
    assert g_ok.grades[0].parity_ratio == pytest.approx(1.0)
    assert g_ok.grades[1].parity_ratio == pytest.approx(40.0 / 32.0)

    g_inc = grade_campaign(specs, ok_meas[:1])
    assert not g_inc.complete and g_inc.status == CampaignStatus.INCOMPLETE
    assert g_inc.missing_cells == ("b64_s1",)

    g_mis = grade_campaign(
        specs,
        (
            MeasuredCell("b1_s1", measured_ms=10.0, image_sha256="sha_a"),
            MeasuredCell("b64_s1", measured_ms=32.0, image_sha256="sha_b"),
        ),
    )
    assert not g_mis.complete and g_mis.status == CampaignStatus.IMAGE_MISMATCH
    assert g_mis.mismatched_cells == ("b64_s1",)


def test_live_silicon_calibration_corpus_ratchet_passes() -> None:
    """Live scheduler physics laws must satisfy every span, window, and ranking pair in corpus."""
    raw = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    m = Machine()

    spans = tuple(
        SpanCheck.evaluate(
            entry["name"],
            eval_span_law(m, entry["law"], entry["params"]),
            float(entry["span_us"]),
            noise_us=float(entry["noise_us"]),
            wait_free=bool(entry["wait_free"]),
        )
        for entry in raw["spans"]
    )
    windows = tuple(
        WindowSample(
            entry["name"],
            eval_window_law(m, entry["law"], entry["params"]),
            float(entry["measured_us"]),
            noise_us=float(entry["noise_us"]),
        )
        for entry in raw["windows"]
    )
    ranking_pairs = tuple(
        RankingPair(
            pair_id=entry["pair_id"],
            winner_tag=entry["winner_tag"],
            loser_tag=entry["loser_tag"],
            winner_silicon_us=float(entry["winner_silicon_us"]),
            loser_silicon_us=float(entry["loser_silicon_us"]),
            abba_noise_us=float(entry["abba_noise_us"]),
            winner_pred_us=eval_ranking_arm(m, entry["law"], entry["winner_params"], True),
            loser_pred_us=eval_ranking_arm(m, entry["law"], entry["loser_params"], False),
        )
        for entry in raw["ranking_pairs"]
    )
    verdict = verify_corpus(spans=spans, windows=windows, ranking_pairs=ranking_pairs)
    assert verdict.passed, (
        f"corpus ratchet failed: span_viols={verdict.span_violations}, "
        f"window={verdict.window_check}, ranking={verdict.ranking_check}"
    )
    assert verdict.window_check is not None and verdict.window_check.wape < 0.05
    assert verdict.ranking_check is not None and len(verdict.ranking_check.pairs) == 6


def test_cli_diagnose_and_admit_proposal_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI diagnose and admit-proposal emit JSON verdicts with exit code 0 (pass) and 2 (reject)."""
    good_diag = tmp_path / "good_diag.json"
    good_diag.write_text(
        json.dumps(
            {
                "phases": [
                    {
                        "phase": "front",
                        "floor_l_us": 2000.0,
                        "u_opt_us": 2100.0,
                        "u_cur_us": 3900.0,
                        "t_rlir_us": 4000.0,
                        "t_silicon_us": 4100.0,
                        "noise_us": 20.0,
                    }
                ],
                "target_phases": ["front"],
                "claimed_saving_us": 1500.0,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["diagnose", str(good_diag)]) == 0
    diag_out = json.loads(capsys.readouterr().out)
    assert diag_out["phases"][0]["action"] == "patch_kernel"
    assert diag_out["phases"][0]["telescoping_residual_us"] == 0.0

    assert cli_main(["admit-proposal", str(good_diag)]) == 0
    admit_out = json.loads(capsys.readouterr().out)
    assert admit_out["admitted"] is True

    assert cli_main(["admit-proposal", str(good_diag), "--claimed-saving-us", "8000"]) == 2
    rej_out = json.loads(capsys.readouterr().out)
    assert rej_out["admitted"] is False and rej_out["status"] == "rejected_amdahl"

    bad_floor = tmp_path / "bad_floor.json"
    bad_floor.write_text(
        json.dumps(
            {
                "phases": [
                    {
                        "phase": "broken",
                        "floor_l_us": 500.0,
                        "u_opt_us": 510.0,
                        "u_cur_us": 520.0,
                        "t_rlir_us": 530.0,
                        "t_silicon_us": 400.0,
                        "noise_us": 5.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["diagnose", str(bad_floor)]) == 2
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["has_contradiction"] is True
    assert bad_out["phases"][0]["action"] == "floor_contradicted"
