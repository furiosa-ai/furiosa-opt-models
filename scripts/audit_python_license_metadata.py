#!/usr/bin/env python3
"""Report PyPI SPDX license metadata for declared Python dependencies."""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from license_expression import get_spdx_licensing
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]
PYPROJECTS = [
    ROOT / "pyproject.toml",
    ROOT / "crates/furiosa-opt-python/pyproject.toml",
    ROOT / "integrations/furiosa-opt-vllm/pyproject.toml",
    ROOT / "integrations/furiosa-opt-sglang/pyproject.toml",
]


def normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def external_requirements() -> tuple[dict[str, set[str]], set[str]]:
    requirements: dict[str, set[str]] = defaultdict(set)
    internal_projects: set[str] = set()
    project_data = [(path, tomllib.loads(path.read_text())) for path in PYPROJECTS]
    for _, data in project_data:
        project = data.get("project", {})
        if project.get("name"):
            internal_projects.add(normalized(project["name"]))

    for path, data in project_data:
        project = data.get("project", {})
        sections: list[tuple[str, list[str]]] = []
        sections.append(("runtime", project.get("dependencies", [])))
        sections.extend(
            (f"extra:{extra}", values)
            for extra, values in project.get("optional-dependencies", {}).items()
        )
        sections.append(("build-system", data.get("build-system", {}).get("requires", [])))
        for group, values in data.get("dependency-groups", {}).items():
            sections.append((f"dependency-group:{group}", values))

        for section, declarations in sections:
            for declaration in declarations:
                requirement = Requirement(declaration)
                name = normalized(requirement.name)
                if name in internal_projects:
                    continue
                details = str(requirement.specifier) or "(no version constraint)"
                if requirement.url:
                    details = f"URL: {requirement.url}"
                requirements[name].add(f"{path.relative_to(ROOT)} [{section}]: {details}")
    return requirements, internal_projects


def pypi_info(name: str, declarations: set[str]) -> tuple[str, dict | None, str | None]:
    # Direct wheel URLs (vLLM CPU) are not downloaded. Read that release's PyPI
    # metadata as the declared project's licensing record.
    url_decl = next((item.split("URL: ", 1)[1] for item in declarations if "URL: " in item), None)
    url_version = None
    if url_decl:
        match = re.search(r"/v(\d+(?:\.\d+)+(?:[a-z]+\d+)?)", url_decl)
        if match:
            url_version = match.group(1)

    pin = None
    for declaration in declarations:
        match = re.search(r"\]: (.*)$", declaration)
        if match:
            version_match = re.fullmatch(r"==\s*([A-Za-z0-9.+!-]+)", match.group(1))
            if version_match:
                pin = version_match.group(1)
                break
    pin = pin or url_version
    endpoint = (
        f"https://pypi.org/pypi/{name}/{pin}/json" if pin else f"https://pypi.org/pypi/{name}/json"
    )
    try:
        request = urllib.request.Request(
            endpoint, headers={"User-Agent": "furiosa-opt-license-audit/1"}
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            project = json.load(response)
            info = project["info"]
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        KeyError,
        json.JSONDecodeError,
    ) as error:
        return pin or "unresolved", None, str(error)

    version = str(info.get("version", "unknown"))
    if not pin:
        releases = project.get("releases", {})
        specifiers: list[SpecifierSet] = []
        for declaration in declarations:
            match = re.search(r"\]: (.*)$", declaration)
            if match and not match.group(1).startswith("URL:"):
                try:
                    specifiers.append(SpecifierSet(match.group(1)))
                except Exception:
                    pass
        candidates: list[Version] = []
        for raw_version, files in releases.items():
            try:
                candidate = Version(raw_version)
            except InvalidVersion:
                continue
            if not files or all(file.get("yanked", False) for file in files):
                continue
            if specifiers and not any(
                spec.contains(candidate, prereleases=True) for spec in specifiers
            ):
                continue
            candidates.append(candidate)
        if candidates:
            selected = str(max(candidates))
            request = urllib.request.Request(
                f"https://pypi.org/pypi/{name}/{selected}/json",
                headers={"User-Agent": "furiosa-opt-license-audit/1"},
            )
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    info = json.load(response)["info"]
                version = selected
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                KeyError,
                json.JSONDecodeError,
            ) as error:
                return selected, None, str(error)
    return version, info, None


def main() -> int:
    deny = tomllib.loads((ROOT / "deny.toml").read_text())
    rust_licenses = deny["licenses"]
    cargo_about_accepted = set(rust_licenses["allow"])
    for exception in rust_licenses.get("exceptions", []):
        cargo_about_accepted.update(exception["allow"])
    about = tomllib.loads((ROOT / "about.toml").read_text())
    if set(about["accepted"]) != cargo_about_accepted:
        print("about.toml and deny.toml SPDX allowlists differ", file=sys.stderr)
        return 2

    # Cargo exceptions are crate-scoped. They must not silently broaden the
    # independent policy for Python dependencies.
    allowed_python = set(rust_licenses["allow"])

    requirements, _ = external_requirements()
    licensing = get_spdx_licensing()
    rows: list[tuple[str, str, str, str]] = []
    disallowed = False
    metadata_unavailable = False
    for name, declarations in sorted(requirements.items()):
        version, info, error = pypi_info(name, declarations)
        if error:
            metadata_unavailable = True
            rows.append((name, version, "Unresolved", f"PyPI metadata unavailable: {error}"))
            continue
        expression = (info or {}).get("license_expression")
        if not expression:
            legacy = (info or {}).get("license")
            detail = "PyPI has no SPDX License-Expression metadata"
            if legacy:
                detail += f" (legacy License field: {legacy.splitlines()[0].strip()[:80]})"
            rows.append((name, version, "Unresolved", detail))
            continue
        try:
            parsed = licensing.parse(expression, validate=True)
            symbols = {symbol.key for symbol in licensing.license_symbols(parsed)}
        except Exception as error:
            rows.append(
                (name, version, "Unresolved", f"Invalid SPDX expression {expression!r}: {error}")
            )
            continue
        if symbols.issubset(allowed_python):
            rows.append((name, version, "SPDX match", expression))
        else:
            disallowed = True
            rows.append(
                (name, version, "SPDX mismatch", f"{expression} (outside approved SPDX set)")
            )

    today = datetime.now(UTC).date().isoformat()
    lines = [
        "# Python dependency SPDX metadata audit",
        "",
        " ".join(
            [
                f"Metadata queried from PyPI on {today}.",
                "This scan checks direct Python dependencies declared in `pyproject.toml` files,",
                "including optional extras and repository tooling. For version ranges it reports",
                "the newest non-yanked PyPI release matching each declared specifier; URL",
                "dependencies are queried by the version in their URL without downloading wheels.",
            ]
        ),
        "",
        " ".join(
            [
                "This is not a transitive Python dependency audit or a lockfile.",
                "Packages without PyPI `License-Expression` metadata remain unresolved; legacy",
                "free-text license fields are not treated as SPDX evidence. Review the source",
                "package's license and terms for those entries before product-level clearance.",
            ]
        ),
        "",
        " ".join(
            [
                "Local engine and framework packages declare Apache-2.0 and include",
                "`LICENSE` and `NOTICE` files in their wheel metadata.",
            ]
        ),
        "",
        "| Package | PyPI version checked | Result | SPDX expression or unresolved reason |",
        "|---|---:|---|---|",
    ]
    for name, version, status, detail in rows:
        escaped_detail = detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{name}` | `{version}` | **{status}** | {escaped_detail} |")
    report = "\n".join(lines) + "\n"
    print(report, end="")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(report)
    return 1 if disallowed or metadata_unavailable else 0


if __name__ == "__main__":
    raise SystemExit(main())
