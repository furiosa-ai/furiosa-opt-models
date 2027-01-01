#!/usr/bin/env python3
"""Fail closed on unapproved or unresolved direct Python dependency licenses."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import sqlite3
import tarfile
import threading
import tomllib
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import NotRequired, Required, TypedDict, cast
from urllib.parse import urlsplit, urlunsplit

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]


AdditionalLicenseEvidence = TypedDict(
    "AdditionalLicenseEvidence",
    {
        "name": Required[str],
        "expression": Required[str],
        "applies-to": Required[str],
        "evidence-url": Required[str],
        "evidence-sha256": Required[str],
        "artifact-url": NotRequired[str],
        "artifact-sha256": NotRequired[str],
        "evidence-file": NotRequired[str],
    },
    total=False,
)
PythonLicenseClarification = TypedDict(
    "PythonLicenseClarification",
    {
        "name": Required[str],
        "version": Required[str],
        "expression": Required[str],
        "evidence-url": Required[str],
        "evidence-sha256": Required[str],
        "scope": NotRequired[str],
        "evidence-file": NotRequired[str],
        "artifact-url": NotRequired[str],
        "artifact-sha256": NotRequired[str],
        "release-wheel-filename": NotRequired[str],
        "release-wheel-sha256": NotRequired[str],
        "release-license-classifier": NotRequired[str],
        "source-provenance-note": NotRequired[str],
        "metadata-only-sdist": NotRequired[bool],
        "additional_license_evidence": NotRequired[list[AdditionalLicenseEvidence]],
    },
    total=False,
)


def project_manifests() -> list[Path]:
    """Discover every in-tree Python project manifest, including future packages."""
    generated_directories = {".git", ".venv", "build", "dist", "site", "target"}
    return sorted(
        path
        for path in ROOT.rglob("pyproject.toml")
        if not any(
            part in generated_directories or part.startswith(".venv")
            for part in path.relative_to(ROOT).parts
        )
    )


def normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_distribution_file(distribution, path) -> bytes:
    """Read a distribution-relative file only when its resolved path stays in the wheel root."""
    raw_path = path.as_posix() if hasattr(path, "as_posix") else str(path)
    relative = PurePosixPath(raw_path)
    if (
        "\\" in raw_path
        or relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError(f"unsafe distribution file path: {relative}")

    root = Path(distribution.locate_file("")).resolve()
    resolved = Path(distribution.locate_file(path)).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"distribution file escapes its root: {relative}")
    return resolved.read_bytes()


def external_requirements() -> tuple[dict[tuple[str, str], set[str]], set[str]]:
    requirements: dict[tuple[str, str], set[str]] = defaultdict(set)
    internal_projects: set[str] = set()
    project_data = [(path, tomllib.loads(path.read_text())) for path in project_manifests()]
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
                requirements[(name, details)].add(
                    f"{path.relative_to(ROOT)} [{section}]: {details}"
                )
    return requirements, internal_projects


_pypi_memory_cache: dict[str, str] = {}
_pypi_memory_lock = threading.Lock()


def _download_pypi_json(endpoint: str) -> str:
    request = urllib.request.Request(
        endpoint, headers={"User-Agent": "furiosa-opt-license-audit/1"}
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.dumps(json.load(response), separators=(",", ":"))


def _pypi_json(endpoint: str) -> dict:
    """Cache exact PyPI API endpoints in memory and, when configured, across profile processes."""
    cache_value = os.getenv("PYTHON_LICENSE_METADATA_CACHE")
    if not cache_value:
        with _pypi_memory_lock:
            encoded = _pypi_memory_cache.get(endpoint)
            if encoded is None:
                encoded = _download_pypi_json(endpoint)
                _pypi_memory_cache[endpoint] = encoded
        return json.loads(encoded)

    cache_path = Path(cache_value)
    lock_path = cache_path.with_name(
        f"{cache_path.name}.{hashlib.sha256(endpoint.encode()).hexdigest()}.lock"
    )
    try:
        import fcntl

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with closing(sqlite3.connect(cache_path, timeout=30)) as database:
                with database:
                    database.execute(
                        "CREATE TABLE IF NOT EXISTS pypi_json "
                        "(endpoint TEXT PRIMARY KEY, response TEXT NOT NULL)"
                    )
                    row = database.execute(
                        "SELECT response FROM pypi_json WHERE endpoint = ?", (endpoint,)
                    ).fetchone()
            if row is not None:
                return json.loads(row[0])
            encoded = _download_pypi_json(endpoint)
            with closing(sqlite3.connect(cache_path, timeout=30)) as database:
                with database:
                    database.execute(
                        "INSERT OR IGNORE INTO pypi_json(endpoint, response) VALUES (?, ?)",
                        (endpoint, encoded),
                    )
            return json.loads(encoded)
    except (OSError, sqlite3.Error):
        # Cache availability must not replace the authoritative PyPI request.
        return json.loads(_download_pypi_json(endpoint))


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
        project = _pypi_json(endpoint)
        info = project["info"]
        info["_release_files"] = project.get("urls", [])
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
        if not candidates:
            return "unresolved", None, "no non-yanked release satisfies declared specifiers"
        selected = str(max(candidates))
        selected_endpoint = f"https://pypi.org/pypi/{name}/{selected}/json"
        try:
            project = _pypi_json(selected_endpoint)
            info = project["info"]
            info["_release_files"] = project.get("urls", [])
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


def license_metadata_context(info: dict | None) -> str:
    """Expose PyPI license classifiers and exact compatible wheels as evidence, not approval."""
    if not info:
        return ""
    details = []
    classifiers = [value for value in info.get("classifiers", []) if value.startswith("License ::")]
    if classifiers:
        details.append(f"PyPI classifier declares {', '.join(classifiers)}")
    if not info.get("project_urls"):
        details.append("PyPI has no project URL")
    machine = platform.machine().lower()
    wheels = [
        item
        for item in info.get("_release_files", [])
        if item.get("filename", "").endswith(".whl")
        and (machine in item["filename"].lower() or "none-any" in item["filename"])
    ]
    if len(wheels) == 1 and wheels[0].get("digests", {}).get("sha256"):
        wheel = wheels[0]
        details.append(
            f"compatible wheel `{wheel['filename']}` SHA-256 `{wheel['digests']['sha256']}`"
        )
    return "; ".join(details)


def expression_is_allowed(expression, allowed: set[str]) -> bool:
    """Check license choices: every AND term and at least one OR alternative."""
    operator = str(getattr(expression, "operator", "")).strip()
    if operator == "AND":
        return all(expression_is_allowed(term, allowed) for term in expression.args)
    if operator == "OR":
        return any(expression_is_allowed(term, allowed) for term in expression.args)
    if expression.__class__.__name__ == "LicenseWithExceptionSymbol":
        return str(expression) in allowed
    key = getattr(expression, "key", None)
    return key in allowed


def spdx_licensing(allowed: set[str]):
    """Parse SPDX terms plus only custom LicenseRefs that policy explicitly allows."""
    from license_expression import LicenseSymbol, Licensing, get_spdx_licensing

    licensing = get_spdx_licensing()
    custom_refs = sorted(key for key in allowed if key.startswith("LicenseRef-"))
    if not custom_refs:
        return licensing
    symbols = [
        *licensing.known_symbols.values(),
        *(LicenseSymbol(key) for key in custom_refs),
    ]
    return Licensing(symbols)


def distribution_obligation_status(expression: str | None, licensing) -> str:
    """Describe distribution duties separately from license identification and clearance."""
    if not expression:
        return "License evidence unresolved"
    parsed = licensing.parse(expression, validate=True)

    def obligation(term) -> str:
        operator = str(getattr(term, "operator", "")).strip()
        if operator == "AND":
            return "; ".join(dict.fromkeys(obligation(choice) for choice in term.args))
        if operator == "OR":
            choices = " OR ".join(f"({obligation(choice)})" for choice in term.args)
            return f"meet obligations for the selected alternative: {choices}"

        identifier = str(getattr(term, "key", None) or term).split(" WITH ", maxsplit=1)[0]
        if identifier == "LicenseRef-Supervisor-4.3.0":
            return "preserve BSD-derived notices and mark modified files"
        if identifier == "MPL-2.0":
            return "provide MPL-covered source"
        if identifier.startswith("LGPL-"):
            return "provide LGPL source and relinking materials"
        if "GCC-exception-3.1" in expression and identifier == "GPL-3.0-or-later":
            return "provide GCC runtime source and notices"
        return "preserve applicable license notices"

    return obligation(parsed)


def _safe_archive_member(value: str, context: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or path.is_absolute()
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
        or path.as_posix() != value
    ):
        raise ValueError(f"unsafe {context} path: {value!r}")
    return path


def _require_string_fields(item: dict, fields: set[str], context: str) -> None:
    for field in fields:
        if not isinstance(item.get(field), str) or not item[field].strip():
            raise ValueError(f"{context} requires a non-empty string field {field!r}")


def load_clarifications() -> dict[tuple[str, str], PythonLicenseClarification]:
    config = tomllib.loads((ROOT / "python-license-clarifications.toml").read_text())
    items = config.get("clarification", [])
    if not isinstance(items, list):
        raise ValueError("Python license clarifications must be an array of tables")
    clarifications: dict[tuple[str, str], PythonLicenseClarification] = {}
    required_fields = {"name", "version", "expression", "evidence-url", "evidence-sha256"}
    optional_fields = {
        "scope",
        "evidence-file",
        "artifact-url",
        "artifact-sha256",
        "release-wheel-filename",
        "release-wheel-sha256",
        "release-license-classifier",
        "source-provenance-note",
        "metadata-only-sdist",
        "additional_license_evidence",
    }
    nested_required = {"name", "expression", "applies-to", "evidence-url", "evidence-sha256"}
    nested_optional = {"artifact-url", "artifact-sha256", "evidence-file"}
    for index, item in enumerate(items):
        context = f"Python license clarification #{index + 1}"
        if not isinstance(item, dict):
            raise ValueError(f"{context} must be a table")
        unknown = set(item) - required_fields - optional_fields
        if unknown:
            raise ValueError(f"{context} has unknown fields: {', '.join(sorted(unknown))}")
        _require_string_fields(item, required_fields, context)
        key = normalized(item["name"]), item["version"]
        if key in clarifications:
            raise ValueError(f"duplicate Python license clarification for {key[0]}=={key[1]}")
        for field in optional_fields - {"additional_license_evidence", "metadata-only-sdist"}:
            if field in item and (not isinstance(item[field], str) or not item[field].strip()):
                raise ValueError(f"{context} field {field!r} must be a non-empty string")
        if "metadata-only-sdist" in item and not isinstance(item["metadata-only-sdist"], bool):
            raise ValueError(f"{context} field 'metadata-only-sdist' must be a boolean")
        if item.get("metadata-only-sdist") and not all(
            field in item for field in ("artifact-url", "artifact-sha256", "evidence-file")
        ):
            raise ValueError(
                f"{context} metadata-only sdist requires its artifact and license file evidence"
            )
        if "source-provenance-note" in item and not item["source-provenance-note"].strip():
            raise ValueError(f"{context} field 'source-provenance-note' must not be empty")
        if item.get("scope", "direct") not in {"direct", "environment"}:
            raise ValueError(f"invalid Python license clarification scope for {key[0]}=={key[1]}")
        if not re.fullmatch(r"[0-9a-f]{64}", item["evidence-sha256"]):
            raise ValueError(f"invalid license evidence SHA-256 for {key[0]}=={key[1]}")
        if "artifact-sha256" in item and not re.fullmatch(r"[0-9a-f]{64}", item["artifact-sha256"]):
            raise ValueError(f"invalid artifact SHA-256 for {key[0]}=={key[1]}")
        if "artifact-sha256" in item and "artifact-url" not in item:
            raise ValueError(f"artifact SHA-256 requires an artifact URL for {key[0]}=={key[1]}")
        if "artifact-url" in item and not re.fullmatch(
            r"[0-9a-f]{64}", item.get("artifact-sha256", "")
        ):
            raise ValueError(f"artifact URL requires SHA-256 for {key[0]}=={key[1]}")
        if not item["evidence-url"].startswith("https://"):
            raise ValueError(f"license evidence must use HTTPS for {key[0]}=={key[1]}")
        if "artifact-url" in item and not item["artifact-url"].startswith("https://"):
            raise ValueError(f"source artifact must use HTTPS for {key[0]}=={key[1]}")
        if "evidence-file" in item and "artifact-url" not in item:
            raise ValueError(f"archive file path requires artifact URL for {key[0]}=={key[1]}")
        if "artifact-url" in item and "evidence-file" not in item:
            raise ValueError(f"artifact URL requires an archive file path for {key[0]}=={key[1]}")
        if "evidence-file" in item:
            _safe_archive_member(item["evidence-file"], "clarification evidence file")
        release_fields = {
            "release-wheel-filename",
            "release-wheel-sha256",
            "release-license-classifier",
        }
        if release_fields.intersection(item) and not release_fields.issubset(item):
            raise ValueError(f"release wheel evidence is incomplete for {key[0]}=={key[1]}")
        if "release-wheel-sha256" in item and not re.fullmatch(
            r"[0-9a-f]{64}", item["release-wheel-sha256"]
        ):
            raise ValueError(f"invalid release wheel SHA-256 for {key[0]}=={key[1]}")
        extras = item.get("additional_license_evidence", [])
        if not isinstance(extras, list):
            raise ValueError(f"{context} additional_license_evidence must be an array of tables")
        for extra_index, extra in enumerate(extras):
            extra_context = f"{context} additional evidence #{extra_index + 1}"
            if not isinstance(extra, dict):
                raise ValueError(f"{extra_context} must be a table")
            extra_unknown = set(extra) - nested_required - nested_optional
            if extra_unknown:
                raise ValueError(
                    f"{extra_context} has unknown fields: {', '.join(sorted(extra_unknown))}"
                )
            _require_string_fields(extra, nested_required, extra_context)
            for field in nested_optional:
                if field in extra and (
                    not isinstance(extra[field], str) or not extra[field].strip()
                ):
                    raise ValueError(f"{extra_context} field {field!r} must be a non-empty string")
            if not extra["evidence-url"].startswith("https://"):
                raise ValueError(
                    f"additional license evidence must use HTTPS for {key[0]}=={key[1]}"
                )
            if not re.fullmatch(r"[0-9a-f]{64}", extra["evidence-sha256"]):
                raise ValueError(f"invalid additional license SHA-256 for {key[0]}=={key[1]}")
            if "evidence-file" in extra:
                _safe_archive_member(extra["evidence-file"], "additional evidence file")
            if "artifact-url" in extra:
                if not extra["artifact-url"].startswith("https://"):
                    raise ValueError(
                        f"additional source artifact must use HTTPS for {key[0]}=={key[1]}"
                    )
                if not re.fullmatch(r"[0-9a-f]{64}", extra.get("artifact-sha256", "")):
                    raise ValueError(
                        f"additional source artifact requires SHA-256 for {key[0]}=={key[1]}"
                    )
                if not extra.get("evidence-file"):
                    raise ValueError(
                        f"additional archive evidence requires a file path for {key[0]}=={key[1]}"
                    )
            elif "evidence-file" in extra:
                raise ValueError(
                    f"additional archive file path requires artifact URL for {key[0]}=={key[1]}"
                )
            elif "artifact-sha256" in extra:
                raise ValueError(
                    f"additional artifact SHA-256 requires an artifact URL for {key[0]}=={key[1]}"
                )
        clarifications[key] = cast(PythonLicenseClarification, item)
    return clarifications


_verified_license_evidence: dict[tuple[str, str, str, str], tuple[str, bytes]] = {}


def verified_license_evidence(
    clarification: PythonLicenseClarification | AdditionalLicenseEvidence,
) -> tuple[str, bytes]:
    """Fetch and verify exact upstream license text and its archive filename."""
    source_url = clarification.get("artifact-url", clarification["evidence-url"])
    cache_key = (
        source_url,
        clarification.get("artifact-sha256", ""),
        clarification.get("evidence-file", ""),
        clarification["evidence-sha256"],
    )
    if cache_key in _verified_license_evidence:
        return _verified_license_evidence[cache_key]
    parts = urlsplit(source_url)
    download_url = urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))
    request = urllib.request.Request(
        download_url, headers={"User-Agent": "furiosa-opt-license-audit/1"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        artifact = response.read()

    if "artifact-url" in clarification:
        if hashlib.sha256(artifact).hexdigest() != clarification["artifact-sha256"]:
            raise ValueError(f"source artifact digest changed: {download_url}")
        evidence_file = clarification.get("evidence-file")
        if not evidence_file:
            raise ValueError("archive license evidence requires evidence-file")
        evidence_path = _safe_archive_member(evidence_file, "archive license evidence")
        if zipfile.is_zipfile(io.BytesIO(artifact)):
            with zipfile.ZipFile(io.BytesIO(artifact)) as source:
                try:
                    license_text = source.read(evidence_file)
                except KeyError as error:
                    raise ValueError(
                        f"license file {evidence_file!r} is missing from {download_url}"
                    ) from error
        else:
            with tarfile.open(fileobj=io.BytesIO(artifact), mode="r:*") as source:
                member = source.extractfile(evidence_file)
                if member is None:
                    raise ValueError(
                        f"license file {evidence_file!r} is missing from {download_url}"
                    )
                license_text = member.read()
        filename = evidence_path.name
    else:
        license_text = artifact
        filename = Path(parts.path).name
        if filename in {"", ".", ".."}:
            raise ValueError("license evidence URL must end in a filename")

    if hashlib.sha256(license_text).hexdigest() != clarification["evidence-sha256"]:
        raise ValueError(f"license evidence digest changed: {clarification['evidence-url']}")
    if not license_text.strip():
        raise ValueError("license evidence file is empty")
    result = filename, license_text
    _verified_license_evidence[cache_key] = result
    return result


def verify_license_evidence(
    clarification: PythonLicenseClarification | AdditionalLicenseEvidence,
) -> None:
    """Verify license evidence without retaining its text."""
    verified_license_evidence(clarification)


def verify_release_wheel_claim(
    clarification: PythonLicenseClarification, info: dict | None
) -> None:
    """Verify an exact PyPI wheel hash and its declared license classifier."""
    filename = clarification.get("release-wheel-filename")
    if not filename:
        return
    if not info:
        raise ValueError("PyPI release metadata is unavailable")
    matches = [
        file
        for file in info.get("_release_files", [])
        if file.get("filename") == filename
        and file.get("digests", {}).get("sha256") == clarification.get("release-wheel-sha256")
    ]
    if len(matches) != 1:
        raise ValueError(f"exact wheel record is absent or changed: {filename}")
    classifier = clarification.get("release-license-classifier")
    if classifier not in info.get("classifiers", []):
        raise ValueError(f"expected PyPI license classifier is absent: {classifier}")


def verified_additional_license_evidence(
    clarification: PythonLicenseClarification, allowed: set[str]
) -> list[tuple[AdditionalLicenseEvidence, str, bytes]]:
    """Verify exact extra component licenses and return their notice text."""
    from license_expression import get_spdx_licensing

    evidence: list[tuple[AdditionalLicenseEvidence, str, bytes]] = []
    for item in clarification.get("additional_license_evidence", []):
        try:
            parsed = get_spdx_licensing().parse(item["expression"], validate=True)
        except Exception as error:
            raise ValueError(f"invalid additional SPDX expression: {error}") from error
        if not expression_is_allowed(parsed, allowed):
            raise ValueError(f"additional license is outside policy: {item['expression']}")
        filename, content = verified_license_evidence(item)
        evidence.append((item, filename, content))
    return evidence


def main() -> int:
    deny = tomllib.loads((ROOT / "deny.toml").read_text())
    allowed_python = set(deny["licenses"]["allow"])
    clarifications = load_clarifications()
    used_clarifications: set[tuple[str, str]] = set()

    requirements, _ = external_requirements()
    licensing = spdx_licensing(allowed_python)
    rows: list[tuple[str, str, str, str]] = []
    verified_clarifications: set[tuple[str, str]] = set()
    disallowed = False
    unresolved = False
    for (name, _), declarations in sorted(requirements.items()):
        version, info, error = pypi_info(name, declarations)
        if error:
            unresolved = True
            rows.append((name, version, "Unresolved", f"PyPI metadata unavailable: {error}"))
            continue
        expression = (info or {}).get("license_expression")
        clarification = clarifications.get((name, version))
        if clarification and clarification.get("scope", "direct") != "direct":
            clarification = None
        status_prefix = ""
        if not expression:
            if clarification:
                expression = clarification["expression"]
                used_clarifications.add((name, version))
                try:
                    if (name, version) not in verified_clarifications:
                        verify_license_evidence(clarification)
                        verified_clarifications.add((name, version))
                    verify_release_wheel_claim(clarification, info)
                    additional_evidence = verified_additional_license_evidence(
                        clarification, allowed_python
                    )
                except (
                    OSError,
                    tarfile.TarError,
                    urllib.error.URLError,
                    TimeoutError,
                    ValueError,
                ) as error:
                    unresolved = True
                    rows.append(
                        (
                            name,
                            version,
                            "Unresolved",
                            f"source license evidence could not be verified: {error}",
                        )
                    )
                    continue
                status_prefix = "Source-reviewed"
                detail = (
                    f"{expression}; [license source]({clarification['evidence-url']}) "
                    f"(SHA-256 `{clarification['evidence-sha256']}`)"
                )
                if "evidence-file" in clarification:
                    detail += f"; source file `{clarification['evidence-file']}`"
                if "artifact-sha256" in clarification:
                    detail += f"; source archive SHA-256 `{clarification['artifact-sha256']}`"
                for evidence, _, _ in additional_evidence:
                    detail += (
                        f"; additional {evidence['expression']} evidence for "
                        f"{evidence['applies-to']} from {evidence['evidence-url']} "
                        f"(SHA-256 `{evidence['evidence-sha256']}`)"
                    )
                if clarification.get("source-provenance-note"):
                    detail += f"; {clarification['source-provenance-note']}"
                metadata_context = license_metadata_context(info)
                if metadata_context:
                    detail += f"; {metadata_context}"
            else:
                unresolved = True
                legacy = (info or {}).get("license")
                detail = "PyPI has no SPDX License-Expression metadata"
                if legacy:
                    detail += f" (legacy License field: {legacy.splitlines()[0].strip()[:80]})"
                metadata_context = license_metadata_context(info)
                if metadata_context:
                    detail += f"; {metadata_context}"
                rows.append((name, version, "Unresolved", detail))
                continue
        else:
            detail = expression
        try:
            parsed = licensing.parse(expression, validate=True)
        except Exception as error:
            unresolved = True
            rows.append(
                (name, version, "Unresolved", f"Invalid SPDX expression {expression!r}: {error}")
            )
            continue
        if expression_is_allowed(parsed, allowed_python):
            status = f"{status_prefix} SPDX match".strip()
            rows.append((name, version, status, detail))
        else:
            disallowed = True
            rows.append(
                (
                    name,
                    version,
                    "SPDX mismatch",
                    f"{expression} (no allowed license choice in deny.toml)",
                )
            )

    stale_clarifications = {
        key for key, item in clarifications.items() if item.get("scope", "direct") == "direct"
    } - used_clarifications
    if stale_clarifications:
        unresolved = True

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
                "Unresolved metadata, invalid SPDX expressions, unapproved terms, stale source",
                "clarifications, or PyPI query failures make this CI check fail. Exact-version",
                "source-reviewed clarifications live in `python-license-clarifications.toml`; they",
                "are used only when PyPI omits `License-Expression` and include a license-source",
                "URL",
                "and SHA-256. Legacy free-text metadata alone is not accepted as license evidence.",
            ]
        ),
        "",
        "This check covers direct declarations only, not transitive Python dependencies. The",
        "documented install platform is Linux x86_64 (see `docs/getting-started/installation.md`);",
        "runtime suites use CPython 3.11; the root `uv.lock` covers dev tools",
        "but does not lock serving runtime profiles. Framework dependencies are ranges and",
        "extras resolved by downstream installations. A complete product audit needs a release-",
        "specific lock or BOM for each supported framework, Python, and platform profile, then a",
        "license scan of every resolved package.",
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
        row = f"| `{name}` | `{version}` | **{status}** | {escaped_detail} |"
        if row not in lines:
            lines.append(row)
    if stale_clarifications:
        lines.extend(["", "## Stale source-reviewed clarifications", ""])
        lines.extend(
            f"- `{name}=={version}` no longer requires a clarification; remove or update it."
            for name, version in sorted(stale_clarifications)
        )
    report = "\n".join(lines) + "\n"
    print(report, end="")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(report)
    return 1 if disallowed or unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
