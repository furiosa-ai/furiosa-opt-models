#!/usr/bin/env python3
"""Fail closed on licenses in an exact installed Python dependency closure."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import re
import sys
import tarfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from audit_python_license_metadata import (
    ROOT,
    expression_is_allowed,
    load_clarifications,
    normalized,
    project_manifests,
    pypi_info,
    verify_license_evidence,
)
from license_expression import get_spdx_licensing

NOTICE_FREE_LICENSES = frozenset({"0BSD", "CC0-1.0"})


def distributions(environment: Path | None) -> list[importlib.metadata.Distribution]:
    """Read distributions from this interpreter or an isolated test environment."""
    if environment is None:
        return list(importlib.metadata.distributions())
    path = environment.resolve()
    site_packages = sorted(
        {
            *path.glob("lib/python*/site-packages"),
            *path.glob("lib64/python*/site-packages"),
        }
    )
    if not site_packages:
        raise SystemExit(f"no Python site-packages found under {path}")
    return list(importlib.metadata.distributions(path=[str(item) for item in site_packages]))


def audit_distribution(
    distribution: importlib.metadata.Distribution,
    allowed: set[str],
    clarifications: dict[tuple[str, str], dict[str, str]],
    licensing,
) -> tuple[str, str, str, str]:
    """Return one exact installed package's audit result."""
    name = distribution.metadata.get("Name") or "unknown"
    version = distribution.version
    key = normalized(name), version
    expression = distribution.metadata.get("License-Expression")
    clarification = clarifications.get(key)
    source_reviewed = False

    if not expression:
        _, info, error = pypi_info(key[0], {f"{name} [installed environment]: =={version}"})
        if info:
            expression = info.get("license_expression")
        if not expression and clarification:
            try:
                verify_license_evidence(clarification)
                expression = clarification["expression"]
                source_reviewed = True
            except (OSError, tarfile.TarError, ValueError) as failure:
                return name, version, "Unresolved", f"license evidence failed: {failure}"
        elif not expression:
            detail = (
                f"PyPI metadata unavailable: {error}"
                if error
                else "installed package and exact PyPI release have no SPDX License-Expression"
            )
            return name, version, "Unresolved", detail

    try:
        parsed = licensing.parse(expression, validate=True)
    except Exception as error:
        return name, version, "Unresolved", f"invalid SPDX expression {expression!r}: {error}"
    if not expression_is_allowed(parsed, allowed):
        return name, version, "SPDX mismatch", f"{expression} has no choice in deny.toml"
    status = "Source-reviewed" if source_reviewed else "SPDX match"
    detail = expression
    if source_reviewed and clarification:
        detail += (
            f"; source {clarification['evidence-url']} (SHA-256 {clarification['evidence-sha256']})"
        )
    return name, version, status, detail


def missing_license_files(
    distribution: importlib.metadata.Distribution,
) -> list[str]:
    """Verify that every upstream-declared License-File survives installation."""
    declared = distribution.metadata.get_all("License-File") or []
    if not declared:
        return []
    installed = {path.as_posix() for path in distribution.files or ()}
    missing = []
    for license_file in declared:
        suffixes = (
            f".dist-info/{license_file}",
            f".dist-info/licenses/{license_file}",
        )
        if not any(path.endswith(suffix) for path in installed for suffix in suffixes):
            missing.append(license_file)
    return missing


def installed_license_material(
    distribution: importlib.metadata.Distribution,
) -> list[str]:
    """Find license or notice files included in an installed distribution."""
    prefixes = ("license", "notice", "copying", "copyright")
    material = []
    for path in distribution.files or ():
        if not path.name.casefold().startswith(prefixes):
            continue
        try:
            installed = distribution.locate_file(path)
            if installed.is_file() and installed.stat().st_size:
                material.append(path.as_posix())
        except OSError:
            continue
    return sorted(material)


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--environment",
        type=Path,
        help="virtual environment to scan; omit to scan this interpreter",
    )
    parser.add_argument("--label", default="installed", help="name shown in the audit report")
    arguments = parser.parse_args()

    policy = tomllib.loads((ROOT / "deny.toml").read_text())
    allowed = set(policy["licenses"]["allow"])
    clarifications = load_clarifications()
    internal_projects = set()
    for path in project_manifests():
        project = tomllib.loads(path.read_text()).get("project", {})
        if project.get("name"):
            internal_projects.add(normalized(project["name"]))
    packages: dict[str, importlib.metadata.Distribution] = {}
    duplicates: list[tuple[str, str]] = []
    for distribution in distributions(arguments.environment):
        name = distribution.metadata.get("Name")
        if not name or normalized(name) in internal_projects:
            continue
        key = normalized(name)
        if key in packages:
            duplicates.append((name, distribution.version))
        packages[key] = distribution

    licensing = get_spdx_licensing()
    with ThreadPoolExecutor(max_workers=12) as workers:
        rows = list(
            workers.map(
                lambda package: audit_distribution(package, allowed, clarifications, licensing),
                packages.values(),
            )
        )
    rows.extend(
        (name, version, "Unresolved", "multiple installed distributions share this package name")
        for name, version in duplicates
    )
    notice_files = sum(
        len(distribution.metadata.get_all("License-File") or [])
        for distribution in packages.values()
    )
    checked_notice_files = 0
    without_license_metadata = []
    result_by_key = {
        (normalized(name), version): (status, detail) for name, version, status, detail in rows
    }
    for distribution in packages.values():
        declared = distribution.metadata.get_all("License-File") or []
        name = distribution.metadata.get("Name") or "unknown"
        version = distribution.version
        if declared:
            missing = missing_license_files(distribution)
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

        status, detail = result_by_key.get(
            (normalized(name), version), ("Unresolved", "license expression was not resolved")
        )
        expression = detail.split("; source ", maxsplit=1)[0]
        material = installed_license_material(distribution)
        notice_requirement = requires_license_material(expression, licensing)
        if not material and notice_requirement is not False:
            reason = (
                f"license {expression!r} requires retained license/notice material"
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
    verified = {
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
    failed = any(status in {"Unresolved", "SPDX mismatch"} for _, _, status, _ in rows)

    lines = [
        f"# Python dependency closure: {arguments.label}",
        "",
        "This report scans every installed third-party distribution in the exact isolated"
        " environment.",
        "License expressions come from installed/PyPI metadata or exact source-reviewed"
        " clarifications.",
        "Unknown, invalid, stale, or disallowed expressions fail CI.",
        "",
        f"Scanned {len(packages) + len(duplicates)} distributions; "
        f"{sum(status in {'Unresolved', 'SPDX mismatch'} for _, _, status, _ in rows)} "
        "unresolved or disallowed. "
        f"Verified {checked_notice_files}/{notice_files} upstream-declared license files; "
        f"{len(without_license_metadata)} distributions declare no License-File metadata.",
        "",
        "| Package | Installed version | Result | SPDX expression or reason |",
        "|---|---:|---|---|",
    ]
    for name, version, status, detail in rows:
        detail = re.sub(r"\s+", " ", detail).replace("|", "\\|")
        lines.append(f"| `{name}` | `{version}` | **{status}** | {detail} |")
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
            files = ", ".join(f"`{path}`" for path in material) or "None"
            expression = re.sub(r"\s+", " ", expression).replace("|", "\\|")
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
