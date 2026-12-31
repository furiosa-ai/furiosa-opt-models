"""Test integrity checks for generated Python dependency reports and notice archives."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from scripts.audit_python_artifacts import verify_license_artifacts

pytestmark = pytest.mark.cpu

PROFILE = "vllm-base-cpython-3.11-linux-x86_64"
SCOPE = "product"
LICENSE_PATH = "licenses/example-package/1.0.0/LICENSE"
LICENSE_TEXT = b"Example package license text\n"


def write_artifacts(
    directory: Path,
    *,
    bundle_path: str = LICENSE_PATH,
    license_sha256: str | None = None,
    report_packages: list[dict] | None = None,
    report_embedded_components: list[dict] | None = None,
    embedded_bundle_path: str | None = None,
    extra_member: bool = False,
) -> None:
    license_file = {
        "bundle_path": bundle_path,
        "size_bytes": len(LICENSE_TEXT),
        "sha256": license_sha256 or hashlib.sha256(LICENSE_TEXT).hexdigest(),
    }
    package = {
        "name": "example-package",
        "version": "1.0.0",
        "license_files": [license_file],
    }
    embedded_components = []
    if embedded_bundle_path is not None:
        embedded_file = {
            "bundle_path": embedded_bundle_path,
            "size_bytes": len(LICENSE_TEXT),
            "sha256": hashlib.sha256(LICENSE_TEXT).hexdigest(),
        }
        embedded_components.append(
            {
                "kind": "python-bundled",
                "name": "embedded-library",
                "parent_distribution": "example-package",
                "parent_version": "1.0.0",
                "license_expression": "MIT",
                "license_status": "SPDX match",
                "license_files": [embedded_file],
            }
        )
    manifest = {
        "profile": PROFILE,
        "scope": SCOPE,
        "packages": [package],
        "embedded_components": embedded_components,
    }
    archive_path = directory / "THIRD-PARTY-NOTICES.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr(bundle_path, LICENSE_TEXT)
        if embedded_bundle_path is not None:
            archive.writestr(embedded_bundle_path, LICENSE_TEXT)
        if extra_member:
            archive.writestr("unreferenced.txt", b"unreferenced\n")

    report = {
        "profile": PROFILE,
        "scope": SCOPE,
        "python_version": "3.11",
        "platform": {"system": "Linux", "machine": "x86_64"},
        "packages": report_packages if report_packages is not None else [package],
        "embedded_components": (
            report_embedded_components
            if report_embedded_components is not None
            else embedded_components
        ),
        "notices_archive": {
            "size_bytes": archive_path.stat().st_size,
            "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        },
    }
    (directory / "dependencies.json").write_text(json.dumps(report))


def test_matching_report_and_notices_archive_pass(tmp_path: Path) -> None:
    write_artifacts(
        tmp_path,
        embedded_bundle_path="licenses/example-package/1.0.0/third_party/LICENSE",
    )

    verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_report_and_manifest_package_inventories_must_match(tmp_path: Path) -> None:
    write_artifacts(
        tmp_path,
        report_packages=[{"name": "other-package", "version": "2.0.0", "license_files": []}],
    )

    with pytest.raises(SystemExit, match="package inventory is incomplete"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_report_and_manifest_embedded_component_inventories_must_match(tmp_path: Path) -> None:
    write_artifacts(
        tmp_path,
        embedded_bundle_path="licenses/example-package/1.0.0/third_party/LICENSE",
        report_embedded_components=[],
    )

    with pytest.raises(SystemExit, match="embedded component inventories differ"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_bundled_license_paths_cannot_escape_package_directory(tmp_path: Path) -> None:
    write_artifacts(
        tmp_path,
        bundle_path="licenses/example-package/1.0.0/../LICENSE",
    )

    with pytest.raises(SystemExit, match="unsafe bundled license path"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_license_file_checksum_must_match_manifest(tmp_path: Path) -> None:
    write_artifacts(tmp_path, license_sha256="0" * 64)

    with pytest.raises(SystemExit, match="license checksum mismatch"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_archive_cannot_contain_unreferenced_members(tmp_path: Path) -> None:
    write_artifacts(tmp_path, extra_member=True)

    with pytest.raises(SystemExit, match="missing or unreferenced members"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)
