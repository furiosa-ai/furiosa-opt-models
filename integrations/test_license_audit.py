from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_development_only_node_bundle_is_rejected_only_in_product_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Development scans retain the npm inventory without treating it as product content."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from audit_embedded_npm import npm_scope_issue

    assert npm_scope_issue("development", True, "24.19.0") is None
    assert npm_scope_issue("product", True, "24.19.0") == (
        "nodejs-wheel-binaries",
        "24.19.0",
        "Unresolved",
        "Node.js/npm is development-only and cannot be part of a product profile",
    )
    unclassified = npm_scope_issue("development", False, "24.19.0")
    assert unclassified is not None
    assert unclassified[2] == "Unresolved"
