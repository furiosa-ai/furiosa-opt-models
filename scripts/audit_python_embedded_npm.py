#!/usr/bin/env python3
"""Audit SPDX terms and license materials embedded in the development Node.js wheel."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import tomllib
from collections.abc import Callable
from pathlib import PurePosixPath


def npm_license_expression(manifest: dict) -> str | None:
    """Read current or legacy npm license metadata without guessing unknown forms."""
    license_data = manifest.get("license", manifest.get("licenses"))
    if isinstance(license_data, str):
        expression = license_data
    elif isinstance(license_data, dict) and isinstance(license_data.get("type"), str):
        expression = license_data["type"]
    elif (
        isinstance(license_data, list)
        and len(license_data) == 1
        and isinstance(license_data[0], dict)
        and isinstance(license_data[0].get("type"), str)
    ):
        expression = license_data[0]["type"]
    else:
        return None
    # Only this exact legacy declaration is source-reviewed; other aliases fail closed.
    if (
        expression == "Apache 2.0"
        and manifest.get("name") == "qrcode-terminal"
        and str(manifest.get("version")) == "0.12.0"
    ):
        return "Apache-2.0"
    return expression


def npm_license_obligations(expression: str, licensing) -> list[str]:
    """Summarize common redistribution conditions for the npm inventory report."""
    parsed = licensing.parse(expression, validate=True)
    obligations_by_identifier = {
        "CC-BY-3.0": [
            "provide attribution and a link to CC-BY-3.0",
            "indicate changes if the licensed material is modified",
        ],
        "MPL-2.0": [
            "preserve MPL notices",
            "make modified MPL-covered files available under MPL-2.0",
        ],
        "Artistic-2.0": [
            "preserve the Artistic-2.0 license and notices",
            "follow Artistic-2.0 source conditions when distributing modified npm code",
        ],
        "Apache-2.0": ["preserve the license text and required copyright notices"],
        "BSD-2-Clause": ["preserve the license text and required copyright notices"],
        "BSD-3-Clause": ["preserve the license text and required copyright notices"],
        "ISC": ["preserve the license text and required copyright notices"],
        "MIT": ["preserve the license text and required copyright notices"],
        "BlueOak-1.0.0": ["provide a copy of the Blue Oak Model License"],
        "CC0-1.0": ["no attribution condition under CC0-1.0"],
    }

    def render(term) -> str:
        operator = str(getattr(term, "operator", "")).strip()
        if operator in {"AND", "OR"}:
            children = [render(child) for child in term.args]
            joined = f" {operator} ".join(f"({child})" for child in children)
            return f"Either {joined}" if operator == "OR" else joined
        identifier = str(getattr(term, "key", None) or term).split(" WITH ", maxsplit=1)[0]
        return "; ".join(
            obligations_by_identifier.get(
                identifier, ["review the license-specific redistribution conditions"]
            )
        )

    return [render(parsed)]


def npm_scope_issue(
    scope: str, development_only: bool, version: str
) -> tuple[str, str, str, str] | None:
    """Reject a development-only Node.js bundle in product scope, but audit it in development."""
    if not development_only:
        return (
            "nodejs-wheel-binaries",
            version,
            "Unresolved",
            "embedded Node.js/npm inventory is not classified as development-only",
        )
    if scope == "product":
        return (
            "nodejs-wheel-binaries",
            version,
            "Unresolved",
            "Node.js/npm is development-only and cannot be part of a product profile",
        )
    return None


def _read_npm_manifests(distribution, files, payload, expected_npm_version, read_file):
    """Read the npm root and index named package manifests by name and version."""
    errors = []
    npm_manifest_path = f"{payload}/package.json"
    if npm_manifest_path not in files:
        errors.append(
            (
                distribution.metadata["Name"],
                distribution.version,
                "Unresolved",
                "the embedded npm package manifest is missing",
            )
        )
        return None, errors
    try:
        npm_manifest = json.loads(read_file(distribution, files[npm_manifest_path]))
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as failure:
        errors.append(
            (
                distribution.metadata["Name"],
                distribution.version,
                "Unresolved",
                f"embedded npm manifest cannot be read: {failure}",
            )
        )
        return None, errors
    if not isinstance(npm_manifest, dict):
        errors.append(
            (
                "npm package.json",
                npm_manifest_path,
                "Unresolved",
                "embedded npm manifest must be a JSON object",
            )
        )
        return None, errors
    if npm_manifest.get("version") != expected_npm_version:
        errors.append(
            (
                "npm",
                str(npm_manifest.get("version", "unknown")),
                "Unresolved",
                f"embedded npm version differs from reviewed {expected_npm_version}",
            )
        )

    manifests = {}
    for path, file in files.items():
        if path != npm_manifest_path and (
            not path.startswith(f"{payload}/node_modules/") or not path.endswith("/package.json")
        ):
            continue
        try:
            content = read_file(distribution, file)
            data = json.loads(content)
        except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as failure:
            errors.append(
                ("npm package.json", path, "Unresolved", f"manifest cannot be read: {failure}")
            )
            continue
        if not isinstance(data, dict):
            errors.append(
                ("npm package.json", path, "Unresolved", "package manifest must be a JSON object")
            )
            continue
        parts = PurePosixPath(path).parts
        node_modules_indexes = [
            index for index, part in enumerate(parts[:-1]) if part == "node_modules"
        ]
        if node_modules_indexes:
            relative_parts = parts[node_modules_indexes[-1] + 1 : -1]
            package_root = len(relative_parts) == 1 or (
                len(relative_parts) == 2 and relative_parts[0].startswith("@")
            )
        else:
            package_root = False
        if package_root and not data.get("name"):
            errors.append(
                (
                    "npm package.json",
                    path,
                    "Unresolved",
                    "npm package root manifest has no package name",
                )
            )
        if data.get("name"):
            manifests[path] = (data, content)

    groups: dict[tuple[str, str], list[tuple[str, dict, bytes]]] = {}
    for path, (data, content) in manifests.items():
        name = str(data["name"])
        version = str(data.get("version", "unknown"))
        if version == "unknown":
            errors.append((f"npm:{name}", version, "Unresolved", "npm package root has no version"))
        groups.setdefault((name, version), []).append((path, data, content))
    return groups, errors


def _npm_package_roots(distribution, entries, name, version, payload, files, read_file) -> set[str]:
    """Resolve each manifest entry to its owning npm package root."""
    roots = set()
    leaf = name.rsplit("/", maxsplit=1)[-1]
    for path, _, _ in entries:
        parent = PurePosixPath(path).parent
        if path == f"{payload}/package.json":
            roots.add(payload)
            break
        while parent.as_posix().startswith(f"{payload}/node_modules/"):
            root_manifest = f"{parent.as_posix()}/package.json"
            if parent.name == leaf and root_manifest in files:
                try:
                    root_data = json.loads(read_file(distribution, files[root_manifest]))
                except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
                    root_data = {}
                if not isinstance(root_data, dict):
                    root_data = {}
                if (
                    root_data.get("name") == name
                    and str(root_data.get("version", "unknown")) == version
                ):
                    roots.add(parent.as_posix())
                    break
            parent = parent.parent
    return roots


def _npm_license_files(distribution, roots, files_by_root, read_file, archive_path):
    """Collect the licenses that are immediate files in the matched npm package roots."""
    result = []
    for root in sorted(roots):
        for path, file in files_by_root.get(root, []):
            try:
                content = read_file(distribution, file)
            except (OSError, ValueError):
                continue
            if content.strip():
                result.append(
                    {
                        "path": path,
                        "size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "bundle_path": archive_path(
                            distribution.metadata["Name"], distribution.version, path
                        ),
                    }
                )
    return result


def audit_npm_payload(
    installed_distributions: list[importlib.metadata.Distribution],
    allowed: set[str],
    licensing,
    scope: str,
    archive_path: Callable[[str, str, str], str],
    requires_license_material: Callable[[str, object], bool | None],
    is_license_material_name: Callable[[str], bool],
) -> tuple[list[dict], list[tuple[str, str, str, str]]]:
    """Audit named npm components embedded in the development Node.js wheel."""
    from audit_python_license_metadata import (
        ROOT,
        expression_is_allowed,
        normalized,
        read_distribution_file,
    )

    node_distributions = [
        distribution
        for distribution in installed_distributions
        if normalized(distribution.metadata.get("Name", "")) == "nodejs-wheel-binaries"
    ]
    if not node_distributions:
        return [], []

    config = tomllib.loads((ROOT / "nodejs-npm-license-exceptions.toml").read_text())
    errors: list[tuple[str, str, str, str]] = []
    expected_version = config["distribution-version"]
    scope_issue = npm_scope_issue(
        scope, config.get("development-only", False), node_distributions[0].version
    )
    if scope_issue:
        errors.append(scope_issue)

    components: list[dict] = []
    observed_missing: set[tuple[str, str, str]] = set()
    expected_missing = {
        (normalized(item["name"]), item["version"], item["manifest"]): item
        for item in config.get("missing-license-files", [])
    }
    for distribution in node_distributions:
        if distribution.version != expected_version:
            errors.append(
                (
                    distribution.metadata["Name"],
                    distribution.version,
                    "Unresolved",
                    "embedded npm inventory is reviewed only for "
                    f"nodejs-wheel-binaries {expected_version}",
                )
            )
        files = {item.as_posix(): item for item in distribution.files or ()}
        license_files_by_root = {}
        for path, file in files.items():
            item = PurePosixPath(path)
            if is_license_material_name(item.name):
                license_files_by_root.setdefault(item.parent.as_posix(), []).append((path, file))
        payload = config["payload"]
        groups, manifest_errors = _read_npm_manifests(
            distribution, files, payload, config["npm-version"], read_distribution_file
        )
        errors.extend(manifest_errors)
        if groups is None:
            continue

        for (name, version), entries in sorted(groups.items()):
            expressions = {npm_license_expression(data) for _, data, _ in entries}
            expression = next(iter(expressions)) if len(expressions) == 1 else None
            manifest_evidence = [
                {"path": path, "sha256": hashlib.sha256(content).hexdigest()}
                for path, _, content in sorted(entries)
            ]
            status = "SPDX match"
            detail = expression or "missing or inconsistent npm license declaration"
            if not expression:
                status = "Unresolved"
            else:
                try:
                    parsed = licensing.parse(expression, validate=True)
                except Exception as failure:
                    status = "Unresolved"
                    detail = f"invalid SPDX expression {expression!r}: {failure}"
                else:
                    if not expression_is_allowed(parsed, allowed):
                        status = "SPDX mismatch"
                        detail = f"{expression} has no choice in deny.toml"

            # package.json files in dist subdirectories inherit the package-root files.
            roots = _npm_package_roots(
                distribution,
                entries,
                name,
                version,
                payload,
                files,
                read_distribution_file,
            )
            component_license_files = _npm_license_files(
                distribution, roots, license_files_by_root, read_distribution_file, archive_path
            )

            missing_material = not component_license_files
            needs_license_text = (
                requires_license_material(expression, licensing) if expression else None
            )
            if (
                status in {"SPDX match", "Source-reviewed"}
                and missing_material
                and needs_license_text
            ):
                root_manifest = next(
                    (
                        path
                        for path, _, _ in entries
                        if PurePosixPath(path).parent.as_posix() in roots
                    ),
                    entries[0][0],
                )
                exception_key = normalized(name), version, root_manifest
                exception = expected_missing.get(exception_key)
                matching_entry = next(
                    (entry for entry in entries if entry[0] == root_manifest), None
                )
                actual_hash = (
                    hashlib.sha256(matching_entry[2]).hexdigest() if matching_entry else None
                )
                if exception and actual_hash == exception["manifest-sha256"]:
                    observed_missing.add(exception_key)
                    material_status = "Known omission in development-only npm payload"
                else:
                    status = "Unresolved"
                    detail = "license text is missing and no exact source-reviewed omission applies"
                    material_status = "Missing"
            else:
                material_status = "Present" if component_license_files else "Not required"

            if status in {"Unresolved", "SPDX mismatch"}:
                errors.append((f"npm:{name}", version, status, detail))
            component = {
                "kind": "npm",
                "name": name,
                "version": version,
                "license_expression": expression,
                "license_status": status,
                "license_material_status": material_status,
                "manifest_files": manifest_evidence,
                "license_metadata_note": (
                    "qrcode-terminal 0.12.0 legacy `licenses` metadata normalized from "
                    "`Apache 2.0` to SPDX `Apache-2.0`"
                    if name == "qrcode-terminal" and version == "0.12.0"
                    else None
                ),
                "license_files": sorted(component_license_files, key=lambda item: item["path"]),
                "obligations": npm_license_obligations(expression, licensing)
                if expression and status in {"SPDX match", "Source-reviewed"}
                else ["manual review required"],
                "redistribution_scope": (
                    "Node.js/npm wheel is development-only and excluded from product artifacts"
                ),
            }
            components.append(component)

    for key, item in expected_missing.items():
        if key not in observed_missing:
            errors.append(
                (
                    f"npm:{item['name']}",
                    item["version"],
                    "Unresolved",
                    "stale or changed missing-license-file exception; "
                    "review the exact package payload",
                )
            )
    return components, errors
