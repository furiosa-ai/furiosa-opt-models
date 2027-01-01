#!/usr/bin/env python3
"""Fail closed on licenses in an exact installed Python dependency closure."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import tarfile
import tomllib
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from threading import local

from audit_python_embedded_npm import audit_npm_payload
from audit_python_bundle_components import audit_bundled_components
from audit_python_license_metadata import (
    ROOT,
    PythonLicenseClarification,
    distribution_obligation_status,
    expression_is_allowed,
    license_metadata_context,
    load_clarifications,
    normalized,
    project_manifests,
    pypi_info,
    read_distribution_file,
    spdx_licensing,
    verified_additional_license_evidence,
    verified_license_evidence,
    verify_license_evidence,
    verify_release_wheel_claim,
)

NOTICE_FREE_LICENSES = frozenset({"0BSD", "CC0-1.0"})
SOURCE_FILE_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".h", ".js", ".cjs", ".mjs", ".py", ".ts"})
EMBEDDED_TOOL_SCOPE = {
    "distribution": "nodejs-wheel-binaries",
    "product_runtime": False,
    "node_runtime_license": (
        "not included in the wheel; Node.js is out of product scope and requires a separate "
        "license inventory before redistribution"
    ),
}


def distributions(environment: Path | None) -> list[importlib.metadata.Distribution]:
    """Read distributions from this interpreter or an isolated test environment."""
    if environment is None:
        return list(importlib.metadata.distributions())
    path = environment.resolve()
    site_packages = sorted(
        {
            candidate.resolve()
            for candidate in (
                *path.glob("lib/python*/site-packages"),
                *path.glob("lib64/python*/site-packages"),
            )
        }
    )
    if not site_packages:
        raise SystemExit(f"no Python site-packages found under {path}")
    return list(importlib.metadata.distributions(path=[str(item) for item in site_packages]))


def audit_distribution(
    distribution: importlib.metadata.Distribution,
    allowed: set[str],
    clarifications: dict[tuple[str, str], PythonLicenseClarification],
    licensing,
) -> tuple[str, str, str, str]:
    """Return one exact installed package's audit result."""
    name = distribution.metadata.get("Name") or "unknown"
    version = distribution.version
    key = normalized(name), version
    expression = distribution.metadata.get("License-Expression")
    info = None
    error = None
    clarification = clarifications.get(key)
    source_reviewed = False
    legacy_expression = False
    legacy_source = None
    source_archive_url = distribution.metadata.get("X-Furiosa-License-Source-Artifact")
    source_archive_sha256 = distribution.metadata.get("X-Furiosa-License-Source-SHA256")
    source_archive_detail = ""
    if source_archive_url and source_archive_sha256:
        source_archive_detail = (
            f"; metadata/license files from source archive {source_archive_url} "
            f"(SHA-256 {source_archive_sha256}); no build hook ran"
        )

    if not expression or (clarification and clarification.get("release-wheel-filename")):
        _, info, error = pypi_info(key[0], {f"{name} [installed environment]: =={version}"})
        if not expression and info:
            expression = info.get("license_expression")

    if clarification:
        try:
            verify_license_evidence(clarification)
            verify_release_wheel_claim(clarification, info)
            additional_evidence = verified_additional_license_evidence(clarification, allowed)
        except (OSError, tarfile.TarError, ValueError) as failure:
            return name, version, "Unresolved", f"license evidence failed: {failure}"
        if expression and expression != clarification["expression"]:
            return (
                name,
                version,
                "Unresolved",
                "source-reviewed license expression conflicts with License-Expression metadata",
            )
        expression = clarification["expression"]
        source_reviewed = True

    if not expression:
        for source, legacy in (
            ("exact PyPI", info.get("license") if info else None),
            ("installed", distribution.metadata.get("License")),
        ):
            if expression or not legacy:
                continue
            try:
                licensing.parse(legacy, validate=True)
            except Exception:
                continue
            expression = legacy
            legacy_expression = True
            legacy_source = source
        if not expression:
            detail = (
                f"PyPI metadata unavailable: {error}"
                if error
                else "installed package and exact PyPI release have no SPDX License-Expression"
            )
            metadata_context = license_metadata_context(info)
            if metadata_context:
                detail += f"; {metadata_context}"
            if not any(is_license_material_name(path.name) for path in distribution.files or ()):
                detail += "; installed wheel has no discoverable LICENSE/NOTICE file"
            detail += source_archive_detail
            return name, version, "Unresolved", detail

    try:
        parsed = licensing.parse(expression, validate=True)
    except Exception as error:
        return (
            name,
            version,
            "Unresolved",
            f"invalid SPDX expression {expression!r}: {error}{source_archive_detail}",
        )
    if not expression_is_allowed(parsed, allowed):
        return (
            name,
            version,
            "SPDX mismatch",
            f"{expression} has no choice in deny.toml{source_archive_detail}",
        )
    status = "Source-reviewed" if source_reviewed else "SPDX match"
    detail = expression
    if legacy_expression:
        detail += f"; source {legacy_source} legacy License metadata"
    if source_reviewed and clarification:
        detail += (
            f"; source {clarification['evidence-url']} (SHA-256 {clarification['evidence-sha256']})"
        )
        for evidence, _, _ in additional_evidence:
            detail += (
                f"; additional {evidence['expression']} evidence for {evidence['applies-to']} "
                f"from {evidence['evidence-url']} (SHA-256 {evidence['evidence-sha256']})"
            )
        if clarification.get("source-provenance-note"):
            detail += f"; {clarification['source-provenance-note']}"
        metadata_context = license_metadata_context(info)
        if metadata_context:
            detail += f"; {metadata_context}"
    detail += source_archive_detail
    return name, version, status, detail


def audit_distributions(
    distributions_to_audit: Iterable[importlib.metadata.Distribution],
    allowed: set[str],
    clarifications: dict[tuple[str, str], PythonLicenseClarification],
    *,
    max_workers: int = 12,
) -> list[tuple[str, str, str, str]]:
    """Audit packages concurrently with a parser private to each worker thread."""
    worker_state = local()

    def audit(package: importlib.metadata.Distribution) -> tuple[str, str, str, str]:
        licensing = getattr(worker_state, "licensing", None)
        if licensing is None:
            licensing = spdx_licensing(allowed)
            worker_state.licensing = licensing
        return audit_distribution(package, allowed, clarifications, licensing)

    with ThreadPoolExecutor(max_workers=max_workers) as workers:
        return list(workers.map(audit, distributions_to_audit))


def license_material(
    distribution: importlib.metadata.Distribution,
) -> tuple[list[tuple[str, bytes]], list[str], bool]:
    """Collect exact installed license files and report missing or empty declarations."""
    declared = distribution.metadata.get_all("License-File") or []
    files = distribution.files or ()
    material: list[tuple[str, bytes]] = []
    missing: list[str] = []
    if declared:
        for license_file in declared:
            suffixes = (
                f".dist-info/{license_file}",
                f".dist-info/licenses/{license_file}",
            )
            matching = [
                path
                for path in files
                if any(path.as_posix().endswith(suffix) for suffix in suffixes)
            ]
            if not matching:
                missing.append(f"{license_file} (missing)")
                continue
            for path in matching:
                try:
                    content = read_distribution_file(distribution, path)
                except ValueError as error:
                    missing.append(f"{license_file} at {path.as_posix()} ({error})")
                    continue
                except OSError:
                    missing.append(f"{license_file} at {path.as_posix()} (unreadable)")
                    continue
                if not content.strip():
                    missing.append(f"{license_file} at {path.as_posix()} (empty)")
                    continue
                material.append((path.as_posix(), content))

    known_paths = {path for path, _ in material}
    for path in files:
        if not is_license_material_name(path.name):
            continue
        if path.as_posix() in known_paths:
            continue
        try:
            content = read_distribution_file(distribution, path)
        except ValueError as error:
            missing.append(f"{path.as_posix()} ({error})")
            continue
        except OSError:
            missing.append(f"{path.as_posix()} (unreadable)")
            continue
        if not content.strip():
            missing.append(f"{path.as_posix()} (empty)")
            continue
        material.append((path.as_posix(), content))
    return sorted(material, key=lambda item: item[0]), missing, bool(declared)


def is_license_material_name(name: str) -> bool:
    """Recognize notice file names without mistaking `license.js` for license text."""
    lowered = name.casefold()
    return (
        lowered.startswith(("license", "notice", "copying", "copyright"))
        and Path(lowered).suffix not in SOURCE_FILE_SUFFIXES
    )


def requires_license_material(expression: str, licensing) -> bool | None:
    """Return whether an approved SPDX expression needs retained license text."""
    try:
        parsed = licensing.parse(expression, validate=True)
    except Exception:
        return None

    def requires(term) -> bool:
        operator = str(getattr(term, "operator", "")).strip()
        if operator in {"AND", "OR"}:
            return any(requires(choice) for choice in term.args)
        identifier = str(getattr(term, "key", None) or term)
        identifier = identifier.split(" WITH ", maxsplit=1)[0]
        return identifier not in NOTICE_FREE_LICENSES

    return requires(parsed)


def archive_path(package: str, version: str, relative_path: str) -> str:
    """Create a safe, unique path for one package's notice in the bundle."""
    package_path = PurePosixPath(normalized(package))
    version_path = PurePosixPath(version)
    path = PurePosixPath(relative_path)
    if (
        package_path.is_absolute()
        or not package_path.parts
        or ".." in package_path.parts
        or version_path.is_absolute()
        or len(version_path.parts) != 1
        or version_path.parts[0] in {".", ".."}
        or path.is_absolute()
        or ".." in path.parts
    ):
        raise ValueError(
            f"unsafe license bundle path for {package!r} {version!r}: {relative_path!r}"
        )
    return f"licenses/{package_path.as_posix()}/{version_path.as_posix()}/{path.as_posix()}"


def summarize_license_paths(material: list[tuple[str, bytes]]) -> str:
    """Keep human reports short while preserving full paths and hashes in JSON."""
    if len(material) > 5:
        return f"{len(material)} files; see the JSON report and notice archive manifest"
    return ", ".join(f"`{path}`" for path, _ in material) or "None"


def write_license_artifacts(
    json_path: Path,
    notices_path: Path,
    label: str,
    scope: str,
    python_version: str,
    package_rows: list[dict],
    embedded_components: list[dict],
) -> None:
    """Write a machine-readable closure report and a zip of exact license texts."""
    notices_path.parent.mkdir(parents=True, exist_ok=True)
    notice_manifest = {
        "schema": "https://furiosa.ai/schemas/python-license-notices/v1",
        "profile": label,
        "scope": scope,
        "on_prem_release_clearance": {
            "status": "Not evaluated",
            "reason": (
                "This CI audit artifact is not a customer release bundle and does not contain "
                "component source, replacement libraries, or relinking materials."
            ),
        },
        "packages": [],
        "embedded_components": [],
        "embedded_tool_scope": (
            EMBEDDED_TOOL_SCOPE
            if any(component.get("kind") == "npm" for component in embedded_components)
            else None
        ),
    }
    written_material: dict[str, bytes] = {}
    with zipfile.ZipFile(notices_path, "w", compression=zipfile.ZIP_DEFLATED) as notices:

        def retain(path: str, content: bytes) -> None:
            existing = written_material.get(path)
            if existing is not None and existing != content:
                raise SystemExit(f"conflicting license material for archive path {path}")
            if existing is None:
                notices.writestr(path, content)
                written_material[path] = content

        report_packages = []
        for package in package_rows:
            files = []
            for path, content in package.get("_license_material", []):
                bundle_path = archive_path(package["name"], package["version"], path)
                retain(bundle_path, content)
                files.append(
                    {
                        "path": path,
                        "bundle_path": bundle_path,
                        "size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                )
            report_packages.append(
                {key: value for key, value in package.items() if key != "_license_material"}
                | {"license_files": files}
            )
            notice_manifest["packages"].append(
                {
                    "name": package["name"],
                    "version": package["version"],
                    "license_expression": package["license_expression"],
                    "license_status": package["license_status"],
                    "distribution_obligation_status": package["distribution_obligation_status"],
                    "license_files": files,
                    "source_reviewed_license_evidence": package.get(
                        "source_reviewed_license_evidence"
                    ),
                    "additional_license_evidence": package.get("additional_license_evidence", []),
                    "source_provenance": package.get("source_provenance"),
                    "source_provenance_note": package.get("source_provenance_note"),
                }
            )
        report_components = []
        manifest_components = []
        for component in embedded_components:
            for bundle_path, content in component.get("_license_material", []):
                retain(bundle_path, content)
            public_component = {
                key: value for key, value in component.items() if key != "_license_material"
            }
            report_components.append(public_component)
            manifest_components.append(public_component)
        notice_manifest["embedded_components"] = manifest_components
        notices.writestr(
            "manifest.json",
            json.dumps(notice_manifest, indent=2, sort_keys=True) + "\n",
        )

    with zipfile.ZipFile(notices_path) as notices:
        for component in report_components:
            for item in component["license_files"]:
                try:
                    content = notices.read(item["bundle_path"])
                except KeyError as error:
                    raise SystemExit(
                        f"embedded component license file is absent from notice archive: "
                        f"{item['bundle_path']}"
                    ) from error
                actual_hash = hashlib.sha256(content).hexdigest()
                if actual_hash != item["sha256"]:
                    raise SystemExit(
                        f"embedded component license file hash mismatch for {item['bundle_path']}: "
                        f"expected {item['sha256']}, found {actual_hash}"
                    )

    json_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "https://furiosa.ai/schemas/python-dependency-licenses/v1",
        "profile": label,
        "scope": scope,
        "python_version": python_version,
        "on_prem_release_clearance": {
            "status": "Not evaluated",
            "reason": (
                "This CI audit artifact is not a customer release bundle and does not contain "
                "component source, replacement libraries, or relinking materials."
            ),
        },
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "packages": report_packages,
        "embedded_components": report_components,
        "embedded_tool_scope": (
            EMBEDDED_TOOL_SCOPE
            if any(component.get("kind") == "npm" for component in embedded_components)
            else None
        ),
        "notices_archive": {
            "filename": notices_path.name,
            "size_bytes": notices_path.stat().st_size,
            "sha256": hashlib.sha256(notices_path.read_bytes()).hexdigest(),
        },
    }
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def load_audit_policy() -> tuple[
    set[str],
    dict[tuple[str, str], PythonLicenseClarification],
    set[str],
    dict[str, str],
]:
    """Load SPDX policy and the in-tree project identities once for an audit run."""
    policy = tomllib.loads((ROOT / "deny.toml").read_text())
    allowed = set(policy["licenses"]["allow"])
    clarifications = load_clarifications()
    internal_projects = set()
    internal_project_licenses = {}
    for path in project_manifests():
        project = tomllib.loads(path.read_text()).get("project", {})
        if project.get("name"):
            name = normalized(project["name"])
            internal_projects.add(name)
            if isinstance(project.get("license"), str):
                internal_project_licenses[name] = project["license"]
    return allowed, clarifications, internal_projects, internal_project_licenses


def collect_installed_distributions(
    environment: Path | None,
) -> tuple[list[importlib.metadata.Distribution], list[tuple[str, str]]]:
    """Materialize distributions and note duplicate normalized package names."""
    packages: dict[str, importlib.metadata.Distribution] = {}
    installed = []
    duplicates = []
    for distribution in distributions(environment):
        name = distribution.metadata.get("Name")
        if not name:
            continue
        installed.append(distribution)
        key = normalized(name)
        if key in packages:
            duplicates.append((name, distribution.version))
        packages[key] = distribution
    return installed, duplicates


def audit_embedded_components(
    installed: list[importlib.metadata.Distribution],
    allowed: set[str],
    clarifications: dict[tuple[str, str], PythonLicenseClarification],
    scope: str,
    licensing,
) -> tuple[list[dict], list[tuple[str, str, str, str]]]:
    """Audit npm payloads and native libraries bundled inside installed wheels."""
    components, npm_errors = audit_npm_payload(
        installed,
        allowed,
        licensing,
        scope,
        archive_path,
        requires_license_material,
        is_license_material_name,
    )
    bundled_components, bundled_errors = audit_bundled_components(
        installed, allowed, licensing, archive_path, clarifications
    )
    components.extend(bundled_components)
    for component in components:
        component["distribution_obligation_status"] = distribution_obligation_status(
            component.get("license_expression"), licensing
        )
    return components, [*npm_errors, *bundled_errors]


def audit_internal_distributions(
    installed: list[importlib.metadata.Distribution],
    internal_projects: set[str],
    internal_project_licenses: dict[str, str],
) -> list[tuple[str, str, str, str]]:
    """Compare installed in-tree wheels with their declared project SPDX expressions."""
    rows = []
    for package in installed:
        name = normalized(package.metadata["Name"])
        if name not in internal_projects:
            continue
        expected = internal_project_licenses.get(name)
        actual = package.metadata.get("License-Expression") or package.metadata.get("License")
        status = "SPDX match" if expected and actual == expected else "Unresolved"
        detail = expected if status == "SPDX match" else f"expected {expected!r}, found {actual!r}"
        rows.append((package.metadata.get("Name") or name, package.version, status, detail))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment",
        type=Path,
        help="virtual environment to scan; omit to scan this interpreter",
    )
    parser.add_argument("--label", default="installed", help="name shown in the audit report")
    parser.add_argument(
        "--scope",
        choices=("product", "development"),
        default="product",
        help="whether this closure is a customer runtime candidate or internal tooling",
    )
    parser.add_argument("--python-version", help="exact interpreter version used for the profile")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--notices-output", type=Path)
    arguments = parser.parse_args()
    if (arguments.json_output is None) != (arguments.notices_output is None):
        parser.error("--json-output and --notices-output must be provided together")

    allowed, clarifications, internal_projects, internal_project_licenses = load_audit_policy()
    installed_distributions, duplicates = collect_installed_distributions(arguments.environment)

    rows = audit_distributions(
        (
            package
            for package in installed_distributions
            if normalized(package.metadata["Name"]) not in internal_projects
        ),
        allowed,
        clarifications,
    )
    licensing = spdx_licensing(allowed)
    embedded_components, embedded_errors = audit_embedded_components(
        installed_distributions, allowed, clarifications, arguments.scope, licensing
    )
    rows.extend(embedded_errors)
    rows.extend(
        audit_internal_distributions(
            installed_distributions, internal_projects, internal_project_licenses
        )
    )
    rows.extend(
        (name, version, "Unresolved", "multiple installed distributions share this package name")
        for name, version in duplicates
    )
    notice_files = sum(
        len(distribution.metadata.get_all("License-File") or [])
        for distribution in installed_distributions
    )
    checked_notice_files = 0
    without_license_metadata = []
    material_by_distribution = {}
    result_by_key = {
        (normalized(name), version): (status, detail) for name, version, status, detail in rows
    }
    license_result_by_key = dict(result_by_key)
    source_material_clarifications = set()
    source_material_evidence = {}
    additional_source_material_evidence = {}
    for distribution in installed_distributions:
        declared = distribution.metadata.get_all("License-File") or []
        name = distribution.metadata.get("Name") or "unknown"
        version = distribution.version
        key = normalized(name), version
        material, missing, metadata_declared = license_material(distribution)
        clarification = clarifications.get(key)
        license_status, license_detail = license_result_by_key.get(
            key, ("Unresolved", "license expression was not resolved")
        )
        expression = None
        if license_status in {"SPDX match", "Source-reviewed"}:
            expression = license_detail.split("; source ", maxsplit=1)[0]
        if (
            not metadata_declared
            and not missing
            and not material
            and clarification
            and expression == clarification["expression"]
            and license_status in {"SPDX match", "Source-reviewed"}
        ):
            try:
                filename, license_text = verified_license_evidence(clarification)
                additional_evidence = verified_additional_license_evidence(clarification, allowed)
            except (OSError, tarfile.TarError, ValueError) as failure:
                rows.append(
                    (
                        name,
                        version,
                        "Unresolved",
                        f"source-reviewed license material could not be retained: {failure}",
                    )
                )
            else:
                source_path = f"source-reviewed/{filename}"
                material = [(source_path, license_text)]
                additional_rows = []
                for evidence, extra_filename, extra_text in additional_evidence:
                    extra_path = f"source-reviewed/{normalized(evidence['name'])}/{extra_filename}"
                    material.append((extra_path, extra_text))
                    additional_rows.append(
                        {
                            "name": evidence["name"],
                            "expression": evidence["expression"],
                            "applies_to": evidence["applies-to"],
                            "evidence_url": evidence["evidence-url"],
                            "evidence_sha256": evidence["evidence-sha256"],
                            "bundle_path": archive_path(name, version, extra_path),
                        }
                    )
                material_by_distribution[id(distribution)] = material
                source_material_clarifications.add(key)
                source_material_evidence[key] = {
                    "url": clarification["evidence-url"],
                    "sha256": clarification["evidence-sha256"],
                }
                additional_source_material_evidence[key] = additional_rows
        else:
            material_by_distribution[id(distribution)] = material
        if metadata_declared:
            checked_notice_files += len(declared) - len(missing)
            rows.extend(
                (
                    name,
                    version,
                    "Unresolved",
                    f"declared License-File {license_file!r} is missing from the installed "
                    "distribution",
                )
                for license_file in missing
            )
            continue

        license_status, detail = license_result_by_key.get(
            (normalized(name), version), ("Unresolved", "license expression was not resolved")
        )
        expression = None
        if license_status in {"SPDX match", "Source-reviewed"}:
            expression = detail.split("; source ", maxsplit=1)[0]
        elif license_status == "SPDX mismatch":
            expression = detail.split(" has no choice in deny.toml", maxsplit=1)[0]
        notice_expression = expression or detail
        notice_requirement = requires_license_material(notice_expression, licensing)
        if missing or (not material and notice_requirement is not False):
            reason = (
                f"license/notice file is not usable: {', '.join(missing)}"
                if missing
                else f"license {notice_expression!r} requires retained license/notice material"
                if notice_requirement
                else "license/notice obligations are unknown"
            )
            rows.append(
                (
                    name,
                    version,
                    "Unresolved",
                    f"no License-File metadata or installed license/notice file; {reason}; "
                    "manual release review required",
                )
            )
        without_license_metadata.append((name, version, expression, material))
    rows.sort(key=lambda row: (normalized(row[0]), row[1]))
    installed = {(normalized(name), version) for name, version, _, _ in rows}
    verified = source_material_clarifications | {
        (normalized(name), version)
        for name, version, status, _ in rows
        if status == "Source-reviewed"
    }
    stale = {
        key
        for key, item in clarifications.items()
        if item.get("scope") == "environment" and key in installed and key not in verified
    }
    rows.extend(
        (name, version, "Unresolved", "environment clarification no longer applies")
        for name, version in sorted(stale)
    )
    failed = any(
        status == "Unresolved" or (arguments.scope == "product" and status == "SPDX mismatch")
        for _, _, status, _ in rows
    )
    result_by_key = {}
    for name, version, status, detail in rows:
        key = normalized(name), version
        current = result_by_key.get(key)
        if current is None or status in {"Unresolved", "SPDX mismatch"}:
            result_by_key[key] = status, detail

    package_rows = []
    for distribution in sorted(
        installed_distributions,
        key=lambda item: (normalized(item.metadata["Name"]), item.version),
    ):
        key = normalized(distribution.metadata["Name"])
        name = distribution.metadata.get("Name") or key
        version = distribution.version
        status, detail = result_by_key.get((key, version), ("Unresolved", "license not audited"))
        license_status, license_detail = license_result_by_key.get(
            (key, version), ("Unresolved", "license expression was not resolved")
        )
        expression = None
        if license_status in {"SPDX match", "Source-reviewed"}:
            expression = license_detail.split("; source ", maxsplit=1)[0]
        elif license_status == "SPDX mismatch":
            expression = license_detail.split(" has no choice in deny.toml", maxsplit=1)[0]
        declared = distribution.metadata.get_all("License-File") or []
        material = material_by_distribution.get(id(distribution), [])
        source_evidence = source_material_evidence.get((key, version))
        additional_evidence = additional_source_material_evidence.get((key, version), [])
        if source_evidence and source_evidence["url"] not in detail:
            detail += (
                f"; retained license text from {source_evidence['url']} "
                f"(SHA-256 {source_evidence['sha256']})"
            )
        obligation_status = distribution_obligation_status(expression, licensing)
        if additional_evidence:
            obligation_status += "; " + "; ".join(
                f"preserve {item['expression']} notices for {item['applies_to']}"
                for item in additional_evidence
            )
        clarification = clarifications.get((key, version))
        package_rows.append(
            {
                "name": name,
                "version": version,
                "license_expression": expression,
                "license_status": status,
                "distribution_obligation_status": obligation_status,
                "audit_detail": detail,
                "first_party": key in internal_projects,
                "license_file_metadata": declared,
                "license_material_source": (
                    "License-File metadata"
                    if declared
                    else "source-reviewed upstream LICENSE"
                    if (key, version) in source_material_clarifications
                    else "discovered"
                ),
                "source_reviewed_license_evidence": source_evidence,
                "additional_license_evidence": additional_evidence,
                "source_provenance": (
                    {
                        "status": "Incomplete",
                        "note": clarification["source-provenance-note"],
                    }
                    if clarification and clarification.get("source-provenance-note")
                    else None
                ),
                "source_provenance_note": (
                    clarification.get("source-provenance-note") if clarification else None
                ),
                "_license_material": material,
            }
        )
    if arguments.json_output is not None:
        write_license_artifacts(
            arguments.json_output,
            arguments.notices_output,
            arguments.label,
            arguments.scope,
            arguments.python_version or sys.version.split()[0],
            package_rows,
            embedded_components,
        )

    scope_note = (
        "Development-only inventory: reported licenses do not establish customer redistribution "
        "clearance. Unknown license evidence still fails the audit."
        if arguments.scope == "development"
        else (
            "Product runtime candidate: unresolved or unapproved licenses fail the audit; "
            "a passing profile is not by itself legal clearance for a release."
        )
    )
    lines = [
        f"# Python dependency closure: {arguments.label}",
        "",
        f"Audit scope: `{arguments.scope}`. {scope_note}",
        "On-prem release clearance: `Not evaluated`; this is not the customer release bundle.",
        "",
        "This report scans every resolved distribution in the exact isolated profile. Packages "
        "marked source-only use metadata and license files from their pinned sdist; no package "
        "build hook runs for those entries.",
        "License expressions come from installed/PyPI metadata or exact source-reviewed"
        " clarifications. Accepted expressions identify terms; they do not clear an on-prem "
        "release.",
        (
            "Unknown, invalid, stale, or disallowed expressions fail CI."
            if arguments.scope == "product"
            else "Unknown, invalid, and stale expressions fail CI. Known expressions outside "
            "the product allowlist remain visible in this internal-only report."
        ),
        "",
        f"Scanned {len(installed_distributions)} distributions and "
        f"{len(embedded_components)} embedded components; "
        f"{sum(status in {'Unresolved', 'SPDX mismatch'} for _, _, status, _ in rows)} "
        "unresolved or disallowed. "
        f"Verified {checked_notice_files}/{notice_files} upstream-declared license files; "
        f"{len(without_license_metadata)} distributions declare no License-File metadata.",
        "",
        "| Package | Installed version | Result | SPDX expression or reason | "
        "Distribution obligations |",
        "|---|---:|---|---|---|",
    ]
    distribution_obligations = {
        (normalized(package["name"]), package["version"]): package["distribution_obligation_status"]
        for package in package_rows
    }
    for name, version, status, detail in rows:
        detail = re.sub(r"\s+", " ", detail).replace("|", "\\|")
        obligations = distribution_obligations.get(
            (normalized(name), version), "Evidence or policy review required"
        )
        lines.append(f"| `{name}` | `{version}` | **{status}** | {detail} | {obligations} |")
    npm_components = [item for item in embedded_components if item.get("kind") == "npm"]
    if npm_components:
        lines.extend(
            [
                "",
                "## Embedded npm components in development tooling",
                "",
                "The pinned Node.js/npm wheel is development-only and is not a product runtime or "
                "release artifact. The inventory below checks each named npm package expression "
                "against `deny.toml`; available license files are retained in the audit ZIP under "
                "the parent wheel. Missing-file rows are exact, reviewed omissions and do not "
                "authorize redistribution of this tool bundle. The wheel also omits Node.js's "
                "aggregate license inventory; this gate scopes the runtime out of the product and "
                "release bundle.",
                "",
                "| Component | Version | SPDX | License material | Obligations |",
                "|---|---:|---|---|---|",
            ]
        )
        for component in npm_components:
            files = ", ".join(f"`{item['path']}`" for item in component["license_files"])
            files = files or component["license_material_status"]
            expression = component["license_expression"] or "Unresolved"
            obligations = "; ".join(component["obligations"])
            lines.append(
                f"| `{component['name']}` | `{component['version']}` | {expression} | "
                f"{files} | {obligations} |"
            )
    bundled_components = [
        item for item in embedded_components if item.get("kind") == "python-bundled"
    ]
    if bundled_components:
        lines.extend(
            [
                "",
                "## Libraries bundled inside Python wheels",
                "",
                "Bundled libraries are listed separately from their parent package license.",
                "Missing component license texts and non-allowlisted terms fail the profile.",
                "",
                "| Parent package | Component | SPDX | Status | Distribution obligations | "
                "License material |",
                "|---|---|---|---|---|---|",
            ]
        )
        for component in bundled_components:
            files = ", ".join(f"`{item['path']}`" for item in component["license_files"])
            files = files or component["license_material_status"]
            expression = component["license_expression"] or "Unresolved"
            lines.append(
                f"| `{component['parent_distribution']}=={component['parent_version']}` | "
                f"`{component['name']}` | {expression} | {component['license_status']} | "
                f"{component['distribution_obligation_status']} | {files} |"
            )
    if without_license_metadata:
        lines.extend(
            [
                "",
                "## Distributions without License-File metadata",
                "",
                "Packages without declared license files are listed for release review.",
                "",
                "| Package | Installed version | SPDX expression or result | "
                "Installed license/notice files |",
                "|---|---:|---|---|",
            ]
        )
        for name, version, expression, material in sorted(
            without_license_metadata, key=lambda row: (normalized(row[0]), row[1])
        ):
            files = summarize_license_paths(material)
            expression = re.sub(r"\s+", " ", expression or "Unresolved").replace("|", "\\|")
            lines.append(f"| `{name}` | `{version}` | {expression} | {files} |")
    report = "\n".join(lines) + "\n"
    print(report, end="")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as output:
            output.write(report)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
