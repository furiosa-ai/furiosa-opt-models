"""Unit tests for 3-boundary telescoping attribution, observability envelope, and S6 guard."""

from __future__ import annotations

from pathlib import Path

from furiosa_opt_scheduler.cost.attribute import AttributionStatus, attribute_boundaries
from furiosa_opt_scheduler.ir.rlir import audit_rlir, load_rlir
from furiosa_opt_scheduler.ir.trace import load_trace
from furiosa_opt_scheduler.machine.spec import Machine

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_telescoping_identity_and_none_for_unmeasured_envelope_terms() -> None:
    m = Machine()
    rlir = load_rlir(FIXTURES / "decoder_layer.rlir.json")
    tr = load_trace(FIXTURES / "decoder_layer.trace.tsv", launch=0, clock_ghz=1.0)
    aud = audit_rlir(rlir, m, trace=tr)
    att = attribute_boundaries(floor_l_us=18.0, u_visa_us=20.0, rlir_audit=aud, trace=tr, rlir=rlir)
    assert att.status == AttributionStatus.VERIFIED
    assert att.telescoping_residual_us() < 1e-9
    # Unmeasured probe_overhead / host_gap / abba_noise must stay None (never fabricated 0.0!).
    assert att.envelope.probe_overhead_us is None
    assert att.envelope.host_gap_us is None
    assert att.envelope.abba_noise_us is None
    assert att.envelope.blind_spot_us >= 0.0
    assert 0 in att.envelope.per_cluster_blind_spot_us


def test_lost_hits_marks_trace_untrusted_and_blocks_floor_contradiction() -> None:
    m = Machine()
    rlir = load_rlir(FIXTURES / "decoder_layer.rlir.json")
    tr = load_trace(FIXTURES / "decoder_layer.trace.tsv", launch=2, clock_ghz=1.0)
    aud = audit_rlir(rlir, m, trace=tr)
    # Even when floor_l_us > t_image_us, lost_hits > 0 MUST report UNTRUSTED_TRACE.
    att = attribute_boundaries(
        floor_l_us=500.0, u_visa_us=500.0, rlir_audit=aud, trace=tr, rlir=rlir
    )
    assert att.status == AttributionStatus.UNTRUSTED_TRACE
    assert not att.envelope.trusted
    assert att.envelope.lost_hits == 98


def test_zero_percent_match_kernel_mismatch_guard_s6() -> None:
    m = Machine()
    # Verify mismatched kernel name reports KERNEL_MISMATCH rather than FLOOR_CONTRADICTED.
    rlir = load_rlir(FIXTURES / "decoder_layer.rlir.json")
    tr = load_trace(FIXTURES / "decoder_layer.trace.tsv", launch=0, clock_ghz=1.0)
    aud = audit_rlir(rlir, m, trace=tr)
    att = attribute_boundaries(
        floor_l_us=500.0,
        u_visa_us=500.0,
        rlir_audit=aud,
        trace=tr,
        rlir=rlir,
        expected_kernel="different_kernel::step",
    )
    assert att.status == AttributionStatus.KERNEL_MISMATCH
    assert att.envelope.kernel_mismatch
    assert any("kernel_mismatch" in w for w in att.warnings)
