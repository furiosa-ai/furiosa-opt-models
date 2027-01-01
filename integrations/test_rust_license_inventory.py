"""Test rendering and attribution of the generated Rust license inventory."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu


def test_rust_license_report_deduplicates_text_and_keeps_attributions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared license terms appear once while each crate's copyright notice remains visible."""
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from audit_rust_license_inventory import render

    body = "Permission is hereby granted, free of charge, to any person obtaining a copy."
    report = {
        "licenses": [
            {
                "name": "MIT License",
                "id": "MIT",
                "text": f"Copyright 2022 Example One\n\n{body}\n",
                "used_by": [
                    {
                        "crate": {
                            "name": "first-crate",
                            "version": "1.0.0",
                            "source": "registry+https://github.com/rust-lang/crates.io-index",
                        }
                    }
                ],
            },
            {
                "name": "MIT License",
                "id": "MIT",
                "text": f"Copyright 2025 Example Two\n\n{body}\n",
                "used_by": [
                    {
                        "crate": {
                            "name": "second-crate",
                            "version": "2.0.0",
                            "source": "registry+https://github.com/rust-lang/crates.io-index",
                        }
                    }
                ],
            },
        ]
    }

    markdown = render(report)

    assert markdown.count("## MIT License (`MIT`)") == 1
    assert markdown.count(body) == 1
    assert "Copyright 2022 Example One" in markdown
    assert "Copyright 2025 Example Two" in markdown
    assert "first-crate 1.0.0" in markdown
    assert "second-crate 2.0.0" in markdown
    assert " — " not in markdown
