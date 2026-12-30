#!/usr/bin/env python3
"""Audit libraries bundled inside Python runtime wheels."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
from pathlib import PurePosixPath

from audit_python_license_metadata import expression_is_allowed, normalized


def _spdx_expression(value: str) -> str | None:
    aliases = {
        "LGPL-2+": "LGPL-2.0-or-later",
        "LGPL-2.1": "LGPL-2.1-only",
    }
    return aliases.get(value.strip(), value.strip()) or None


def _file_evidence(distribution, files: dict[str, object], paths: list[str]) -> list[dict]:
    evidence = []
    for path in paths:
        file = files.get(path)
        if file is None:
            continue
        try:
            content = distribution.locate_file(file).read_bytes()
        except OSError:
            continue
        if not content.strip():
            continue
        evidence.append(
            {
                "path": path,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    return evidence


def _license_files(distribution, files, package_version: str, paths: list[str], archive_path):
    result = []
    for evidence in _file_evidence(distribution, files, paths):
        result.append(
            {
                **evidence,
                "bundle_path": archive_path(
                    distribution.metadata["Name"], package_version, evidence["path"]
                ),
            }
        )
    return result


def _component(
    *,
    distribution,
    name: str,
    expression: str | None,
    license_paths: list[str],
    evidence_paths: list[str],
    binary_paths: list[str],
    version: str,
    allowed: set[str],
    licensing,
    archive_path,
    detail: str | None = None,
) -> tuple[dict, tuple[str, str, str, str] | None]:
    files = {item.as_posix(): item for item in distribution.files or ()}
    material = _license_files(
        distribution, files, distribution.version, license_paths, archive_path
    )
    evidence = _file_evidence(distribution, files, evidence_paths)
    binaries = _file_evidence(distribution, files, binary_paths)
    status = "SPDX match"
    reason = detail or ""
    if not expression:
        status = "Unresolved"
        reason = reason or "bundled component license expression is unknown"
    else:
        try:
            parsed = licensing.parse(expression, validate=True)
        except Exception as failure:
            status = "Unresolved"
            reason = f"invalid component SPDX expression {expression!r}: {failure}"
        else:
            if not expression_is_allowed(parsed, allowed):
                status = "SPDX mismatch"
                reason = f"{expression} has no choice in deny.toml"
                if not material:
                    reason += "; the component license text is not bundled"
            elif not material:
                status = "Unresolved"
                reason = (
                    "component license requires retained text, but no component license file "
                    "is bundled"
                )

    item = {
        "kind": "python-bundled",
        "parent_distribution": distribution.metadata["Name"],
        "parent_version": distribution.version,
        "name": name,
        "version": version,
        "license_expression": expression,
        "license_status": status,
        "license_material_status": "Present" if material else "Missing",
        "license_files": material,
        "evidence_files": evidence,
        "binary_files": binaries,
        "redistribution_scope": "customer runtime Python wheel",
        "obligations": _obligations(expression, licensing),
    }
    error = (
        None
        if status == "SPDX match"
        else (
            f"component:{distribution.metadata['Name']}/{name}",
            version,
            status,
            reason,
        )
    )
    return item, error


def _obligations(expression: str | None, licensing) -> list[str]:
    if not expression:
        return ["manual license review required"]
    try:
        licensing.parse(expression, validate=True)
    except Exception:
        return ["manual license review required"]
    if "LGPL-" in expression:
        return [
            "preserve the LGPL license and notices",
            "provide component source and relinking materials required for on-prem redistribution",
        ]
    return ["preserve the component license text and required copyright notices"]


def audit_bundled_components(
    distributions: list[importlib.metadata.Distribution],
    allowed: set[str],
    licensing,
    archive_path,
) -> tuple[list[dict], list[tuple[str, str, str, str]]]:
    """Audit libsndfile and codecs bundled by python-soundfile wheels."""
    components = []
    errors = []
    for distribution in distributions:
        if normalized(distribution.metadata.get("Name", "")) != "soundfile":
            continue
        files = {item.as_posix(): item for item in distribution.files or ()}
        binary_paths = sorted(
            path
            for path in files
            if path.startswith("_soundfile_data/libsndfile_")
            and PurePosixPath(path).suffix in {".so", ".dylib", ".dll"}
        )
        if not binary_paths:
            continue

        copying_path = "_soundfile_data/COPYING"
        try:
            copying = distribution.locate_file(files[copying_path]).read_text()
        except (KeyError, OSError, UnicodeError):
            copying = ""
        copying_version = re.search(
            r"GNU LESSER GENERAL PUBLIC LICENSE\s+Version\s+([0-9.]+)", copying
        )
        copying_expression = None
        if copying_version:
            version = copying_version.group(1)
            later = bool(re.search(r"or any later version", copying, re.IGNORECASE))
            copying_expression = f"LGPL-{version}-{'or-later' if later else 'only'}"

        base, error = _component(
            distribution=distribution,
            name="libsndfile",
            expression=copying_expression,
            license_paths=[copying_path],
            evidence_paths=[],
            binary_paths=binary_paths,
            version="bundled",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=(
                None
                if copying_expression
                else "bundled libsndfile license text is missing or unrecognized"
            ),
        )
        components.append(base)
        if error:
            errors.append(error)

        notes_path = "licensing/license_notes.md"
        try:
            notes = distribution.locate_file(files[notes_path]).read_text()
        except (KeyError, OSError, UnicodeError):
            notes = ""
        if not notes:
            missing, error = _component(
                distribution=distribution,
                name="bundled codec inventory",
                expression=None,
                license_paths=[],
                evidence_paths=[],
                binary_paths=binary_paths,
                version="unknown",
                allowed=allowed,
                licensing=licensing,
                archive_path=archive_path,
                detail="the wheel bundles codec code but has no per-component license inventory",
            )
            components.append(missing)
            errors.append(error)
            continue

        sections = re.split(r"(?m)^##\s+([^\n]+)\s*$", notes)
        for index in range(1, len(sections), 2):
            name = sections[index].strip()
            section = sections[index + 1]
            license_match = re.search(r"(?m)^License:\s*(.+?)\s*$", section)
            raw_expression = license_match.group(1) if license_match else None
            expression = _spdx_expression(raw_expression) if raw_expression else None
            item, error = _component(
                distribution=distribution,
                name=name,
                expression=expression,
                license_paths=[],
                evidence_paths=[notes_path],
                binary_paths=binary_paths,
                version="as-bundled",
                allowed=allowed,
                licensing=licensing,
                archive_path=archive_path,
            )
            components.append(item)
            if error:
                errors.append(error)
    return components, errors
