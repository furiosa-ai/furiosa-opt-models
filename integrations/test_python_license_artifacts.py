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
LICENSE_SHA256 = hashlib.sha256(LICENSE_TEXT).hexdigest()


def package_record(
    *,
    bundle_path: str = LICENSE_PATH,
    license_sha256: str = LICENSE_SHA256,
    source_evidence: dict | None = None,
    additional_evidence: list[dict] | None = None,
) -> dict:
    return {
        "name": "example-package",
        "version": "1.0.0",
        "license_expression": "MIT",
        "license_status": "SPDX match",
        "distribution_obligation_status": "preserve applicable license notices",
        "audit_detail": "MIT",
        "license_files": [
            {
                "bundle_path": bundle_path,
                "size_bytes": len(LICENSE_TEXT),
                "sha256": license_sha256,
            }
        ],
        "source_reviewed_license_evidence": source_evidence,
        "additional_license_evidence": additional_evidence or [],
        "source_provenance": None,
    }


def embedded_record(bundle_path: str) -> dict:
    return {
        "kind": "python-bundled",
        "name": "embedded-library",
        "parent_distribution": "example-package",
        "parent_version": "1.0.0",
        "license_expression": "MIT",
        "license_status": "SPDX match",
        "distribution_obligation_status": "preserve applicable license notices",
        "license_files": [
            {
                "bundle_path": bundle_path,
                "size_bytes": len(LICENSE_TEXT),
                "sha256": LICENSE_SHA256,
            }
        ],
    }


def write_artifacts(
    directory: Path,
    *,
    bundle_path: str = LICENSE_PATH,
    license_sha256: str = LICENSE_SHA256,
    embedded_bundle_path: str | None = None,
    report_packages: list[dict] | None = None,
    report_embedded_components: list[dict] | None = None,
    report_changes: dict | None = None,
    manifest_changes: dict | None = None,
    report_package_changes: dict | None = None,
    manifest_package_changes: dict | None = None,
    source_evidence: dict | None = None,
    additional_evidence: list[dict] | None = None,
    extra_member: bool = False,
    omit_license_member: bool = False,
) -> None:
    package = package_record(
        bundle_path=bundle_path,
        license_sha256=license_sha256,
        source_evidence=source_evidence,
        additional_evidence=additional_evidence,
    )
    manifest_package = {**package, "license_files": [dict(package["license_files"][0])]}
    if manifest_package_changes:
        manifest_package.update(manifest_package_changes)
    if report_package_changes:
        package.update(report_package_changes)
    embedded_components = (
        [embedded_record(embedded_bundle_path)] if embedded_bundle_path is not None else []
    )
    manifest = {
        "profile": PROFILE,
        "scope": SCOPE,
        "packages": [manifest_package],
        "embedded_components": embedded_components,
    }
    if manifest_changes:
        manifest.update(manifest_changes)

    archive_path = directory / "THIRD-PARTY-NOTICES.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        if not omit_license_member:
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
    if report_changes:
        report.update(report_changes)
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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("license_expression", "Apache-2.0"),
        ("license_status", "SPDX mismatch"),
        ("distribution_obligation_status", "different obligations"),
    ],
)
def test_package_license_terms_and_obligations_must_match_manifest(
    tmp_path: Path, field: str, value: str
) -> None:
    write_artifacts(tmp_path, report_package_changes={field: value})

    with pytest.raises(SystemExit, match="package license terms, statuses, or obligations differ"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


@pytest.mark.parametrize(
    ("report_changes", "manifest_changes", "message"),
    [
        ({"profile": "sglang-base-cpython-3.11-linux-x86_64"}, None, "dependency report"),
        ({"scope": "development"}, None, "dependency report"),
        ({"python_version": "3.12"}, None, "Python version"),
        ({"platform": {"system": "Linux", "machine": "aarch64"}}, None, "platform"),
        (
            {"notices_archive": {"size_bytes": 1, "sha256": "0" * 64}},
            None,
            "archive size",
        ),
        (None, {"profile": "sglang-base-cpython-3.11-linux-x86_64"}, "archive profile or scope"),
        (None, {"scope": "development"}, "archive profile or scope"),
    ],
)
def test_report_and_archive_identity_must_match_matrix(
    tmp_path: Path,
    report_changes: dict | None,
    manifest_changes: dict | None,
    message: str,
) -> None:
    write_artifacts(tmp_path, report_changes=report_changes, manifest_changes=manifest_changes)

    with pytest.raises(SystemExit, match=message):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_report_and_manifest_embedded_component_inventories_must_match(tmp_path: Path) -> None:
    component = embedded_record("licenses/example-package/1.0.0/third_party/LICENSE")
    changed = {**component, "distribution_obligation_status": "tampered"}
    write_artifacts(
        tmp_path,
        embedded_bundle_path=component["license_files"][0]["bundle_path"],
        report_embedded_components=[changed],
    )

    with pytest.raises(SystemExit, match="embedded component inventories differ"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


@pytest.mark.parametrize(
    "bundle_path",
    [
        "licenses/example-package/1.0.0/../LICENSE",
        "/licenses/example-package/1.0.0/LICENSE",
        "licenses/example-package-evil/1.0.0/LICENSE",
    ],
)
def test_bundled_license_paths_cannot_escape_or_masquerade_as_package_prefix(
    tmp_path: Path, bundle_path: str
) -> None:
    write_artifacts(tmp_path, bundle_path=bundle_path)

    with pytest.raises(SystemExit, match="unsafe bundled license path"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


@pytest.mark.parametrize(
    "bundle_path",
    [
        "licenses/example-package/1.0.0/../LICENSE",
        "/licenses/example-package/1.0.0/third_party/LICENSE",
        "licenses/example-package-evil/1.0.0/third_party/LICENSE",
    ],
)
def test_embedded_license_paths_cannot_escape_or_masquerade_as_parent_prefix(
    tmp_path: Path, bundle_path: str
) -> None:
    write_artifacts(tmp_path, embedded_bundle_path=bundle_path)

    with pytest.raises(SystemExit, match="unsafe embedded license path"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_license_file_checksum_must_match_manifest(tmp_path: Path) -> None:
    write_artifacts(tmp_path, license_sha256="0" * 64)

    with pytest.raises(SystemExit, match="bundled license checksum mismatch"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_missing_archive_member_has_context(tmp_path: Path) -> None:
    write_artifacts(tmp_path, omit_license_member=True)

    with pytest.raises(SystemExit, match="missing bundled license member"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_archive_hash_must_match_report_even_when_size_matches(tmp_path: Path) -> None:
    write_artifacts(tmp_path)
    report_path = tmp_path / "dependencies.json"
    report = json.loads(report_path.read_text())
    report["notices_archive"]["sha256"] = "0" * 64
    report_path.write_text(json.dumps(report))

    with pytest.raises(SystemExit, match="notices archive checksum does not match"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_archive_cannot_contain_unreferenced_members(tmp_path: Path) -> None:
    write_artifacts(tmp_path, extra_member=True)

    with pytest.raises(SystemExit, match="missing or unreferenced members"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_source_evidence_hash_must_match_report_manifest_and_retained_file(
    tmp_path: Path,
) -> None:
    source_evidence = {"url": "https://example.test/LICENSE", "sha256": LICENSE_SHA256}
    write_artifacts(
        tmp_path,
        source_evidence=source_evidence,
        report_package_changes={
            "source_reviewed_license_evidence": {"url": source_evidence["url"], "sha256": "0" * 64}
        },
    )

    with pytest.raises(SystemExit, match="archive evidence differ"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_changed_matching_source_evidence_hash_is_rejected(tmp_path: Path) -> None:
    changed_evidence = {"url": "https://example.test/LICENSE", "sha256": "0" * 64}
    write_artifacts(
        tmp_path,
        source_evidence=changed_evidence,
        manifest_package_changes={"source_reviewed_license_evidence": changed_evidence},
    )

    with pytest.raises(SystemExit, match="source evidence hash has no retained license file"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


@pytest.mark.parametrize(
    "bundle_path",
    [
        "../outside/LICENSE",
        "/outside/LICENSE",
        "licenses/example-package/1.0.0/../../outside/LICENSE",
    ],
)
def test_additional_license_evidence_path_is_validated(tmp_path: Path, bundle_path: str) -> None:
    evidence = {
        "name": "example-license",
        "expression": "MIT",
        "applies_to": "example component",
        "evidence_url": "https://example.test/LICENSE",
        "evidence_sha256": LICENSE_SHA256,
        "bundle_path": bundle_path,
    }
    write_artifacts(
        tmp_path,
        additional_evidence=[evidence],
        report_package_changes={"additional_license_evidence": [evidence]},
    )

    with pytest.raises(SystemExit, match="unsafe source evidence path"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_malformed_json_is_reported_with_artifact_context(tmp_path: Path) -> None:
    write_artifacts(tmp_path)
    (tmp_path / "dependencies.json").write_text("{")

    with pytest.raises(SystemExit, match="dependency report JSON is invalid"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)


def test_malformed_zip_is_reported_with_artifact_context(tmp_path: Path) -> None:
    write_artifacts(tmp_path)
    archive_path = tmp_path / "THIRD-PARTY-NOTICES.zip"
    archive_path.write_bytes(b"not a zip")
    report_path = tmp_path / "dependencies.json"
    report = json.loads(report_path.read_text())
    report["notices_archive"] = {
        "size_bytes": archive_path.stat().st_size,
        "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
    }
    report_path.write_text(json.dumps(report))

    with pytest.raises(SystemExit, match="notices archive cannot be opened"):
        verify_license_artifacts(tmp_path, PROFILE, SCOPE)
