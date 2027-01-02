"""A capture is trusted by the digests this repository pins, not by those it carries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from support.capture import CHECKPOINT, REFERENCE_WORKLOAD, read_reference


def test_rejects_replaced_reference_with_matching_manifest(tmp_path: Path) -> None:
    name = "inputs.safetensors"
    untrusted = b"replacement input"
    _ = (tmp_path / name).write_bytes(untrusted)
    _ = (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "checkpoint": CHECKPOINT,
                "workload": REFERENCE_WORKLOAD,
                "sha256": {name: hashlib.sha256(untrusted).hexdigest()},
            }
        )
    )
    with pytest.raises(pytest.fail.Exception, match=f"differs from the pinned capture: {name}"):
        _ = read_reference(tmp_path)
