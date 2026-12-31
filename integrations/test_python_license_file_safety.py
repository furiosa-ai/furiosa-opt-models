"""Regression tests for distribution-relative license evidence reads."""

from __future__ import annotations

from email.message import Message
from pathlib import Path, PurePosixPath

import pytest

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("kind", ["parent-traversal", "absolute", "windows-absolute", "symlink"])
def test_license_material_never_reads_a_canary_outside_distribution_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Untrusted RECORD paths are rejected before their external license file is read."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_python_environment import license_material

    root = tmp_path / "site-packages"
    root.mkdir()
    canary = tmp_path / "outside" / "LICENSE"
    canary.parent.mkdir()
    canary.write_bytes(b"outside license canary\n")

    if kind == "parent-traversal":
        record_path = PurePosixPath("../outside/LICENSE")
    elif kind == "absolute":
        record_path = PurePosixPath(canary.as_posix())
    elif kind == "windows-absolute":
        record_path = PurePosixPath(r"C:\outside/LICENSE")
    else:
        alias = root / "alias"
        alias.symlink_to(canary.parent, target_is_directory=True)
        record_path = PurePosixPath("alias/LICENSE")

    class Distribution:
        version = "1.0.0"
        files = [record_path]

        def __init__(self) -> None:
            self.metadata = Message()
            self.metadata["Name"] = "example"

        def locate_file(self, path) -> Path:
            if str(path) == "":
                return root
            return root / Path(str(path))

    original_read_bytes = Path.read_bytes
    reads: list[Path] = []

    def guarded_read_bytes(path: Path) -> bytes:
        if path.resolve() == canary.resolve():
            reads.append(path)
            raise AssertionError("outside license canary was read")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    material, missing, declared = license_material(Distribution())

    assert material == []
    assert missing and any(
        reason in missing[0] for reason in ("unsafe distribution file path", "escapes its root")
    )
    assert not declared
    assert reads == []
