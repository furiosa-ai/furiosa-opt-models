#!/usr/bin/env python3
"""Audit libraries bundled inside Python runtime wheels."""

from __future__ import annotations

import fnmatch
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
    material = []
    for evidence in _file_evidence(distribution, files, paths):
        bundle_path = archive_path(distribution.metadata["Name"], package_version, evidence["path"])
        result.append({**evidence, "bundle_path": bundle_path})
        file = files[evidence["path"]]
        content = distribution.locate_file(file).read_bytes()
        material.append((bundle_path, content))
    return result, material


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
    material_files, material = _license_files(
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
        "license_files": material_files,
        "_license_material": material,
        "evidence_files": evidence,
        "binary_files": binaries,
        "redistribution_scope": "customer runtime Python wheel",
        "obligations": _obligations(expression, licensing),
        "source_material_status": (
            "Unknown"
            if not expression
            else "Required for on-prem distribution; not evaluated by this CI report"
            if any(term in expression for term in ("LGPL-", "GCC-exception-3.1", "MPL-2.0"))
            else "Not required by detected license"
        ),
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
    if "GCC-exception-3.1" in expression:
        return [
            "preserve the GPL and GCC Runtime Library Exception notices",
            "provide the corresponding GCC runtime library source when redistributing it",
            "the GCC Runtime Library Exception does not relicense unrelated application code",
        ]
    if "MPL-2.0" in expression:
        return [
            "preserve the MPL-2.0 notices",
            "make MPL-covered source available to recipients when distributing the component",
            "unrelated product source can remain proprietary",
        ]
    return ["preserve the component license text and required copyright notices"]


def audit_bundled_components(
    distributions: list[importlib.metadata.Distribution],
    allowed: set[str],
    licensing,
    archive_path,
) -> tuple[list[dict], list[tuple[str, str, str, str]]]:
    """Audit license inventories for native libraries bundled in Python wheels."""
    components = []
    errors = []
    for distribution in distributions:
        name = normalized(distribution.metadata.get("Name", ""))
        if name == "scipy":
            scipy_components, scipy_errors = _audit_scipy_components(
                distribution, allowed, licensing, archive_path
            )
            components.extend(scipy_components)
            errors.extend(scipy_errors)
        elif name == "numpy":
            numpy_components, numpy_errors = _audit_numpy_components(
                distribution, allowed, licensing, archive_path
            )
            components.extend(numpy_components)
            errors.extend(numpy_errors)
        elif name == "soundfile":
            soundfile_components, soundfile_errors = _audit_soundfile_components(
                distribution, allowed, licensing, archive_path
            )
            components.extend(soundfile_components)
            errors.extend(soundfile_errors)
        elif name == "sympy":
            sympy_components, sympy_errors = _audit_sympy_components(
                distribution, allowed, licensing, archive_path
            )
            components.extend(sympy_components)
            errors.extend(sympy_errors)
        elif name in {"opencv-python", "opencv-python-headless"}:
            opencv_components, opencv_errors = _audit_opencv_components(
                distribution, allowed, licensing, archive_path
            )
            components.extend(opencv_components)
            errors.extend(opencv_errors)
        elif name == "onnxruntime":
            onnxruntime_components, onnxruntime_errors = _audit_onnxruntime_components(
                distribution, allowed, licensing, archive_path
            )
            components.extend(onnxruntime_components)
            errors.extend(onnxruntime_errors)
        elif name == "apache-tvm-ffi":
            tvm_components, tvm_errors = _audit_tvm_ffi_components(
                distribution, allowed, licensing, archive_path
            )
            components.extend(tvm_components)
            errors.extend(tvm_errors)
    return components, errors


def _audit_tvm_ffi_components(distribution, allowed, licensing, archive_path):
    """Inventory the BSD-licensed libbacktrace source bundled by apache-tvm-ffi."""
    files = {item.as_posix(): item for item in distribution.files or ()}
    prefix = "tvm_ffi/3rdparty/libbacktrace/"
    license_path = f"{prefix}LICENSE"
    source_paths = sorted(
        path
        for path in files
        if path.startswith(prefix) and PurePosixPath(path).suffix in {".c", ".h"}
    )
    binary_paths = sorted(
        path
        for path in files
        if path.startswith("tvm_ffi/") and PurePosixPath(path).suffix == ".so"
    )
    try:
        license_text = distribution.locate_file(files[license_path]).read_text()
    except (KeyError, OSError, UnicodeError):
        license_text = ""
    recognized = (
        "Redistribution and use in source and binary forms" in license_text
        and "The name of the author may not be used" in license_text
        and "THIS SOFTWARE IS PROVIDED BY THE AUTHOR" in license_text
    )
    item, error = _component(
        distribution=distribution,
        name="libbacktrace",
        expression="BSD-3-Clause" if recognized and source_paths else None,
        license_paths=[license_path],
        evidence_paths=[license_path, *source_paths],
        binary_paths=binary_paths,
        version="as-bundled",
        allowed=allowed,
        licensing=licensing,
        archive_path=archive_path,
        detail=(
            None
            if recognized and source_paths
            else (
                "the bundled libbacktrace source or its BSD-3-Clause license is missing or "
                "unrecognized"
            )
        ),
    )
    return [item], [error] if error else []


def _audit_sympy_components(distribution, allowed, licensing, archive_path):
    """Audit the separately licensed latex2sympy sources bundled in SymPy wheels."""
    files = {item.as_posix(): item for item in distribution.files or ()}
    prefix = "sympy/parsing/latex/"
    license_path = f"{prefix}LICENSE.txt"
    source_paths = sorted(
        path
        for path in files
        if path.startswith(prefix) and PurePosixPath(path).suffix in {".g4", ".lark", ".py"}
    )
    try:
        license_text = distribution.locate_file(files[license_path]).read_text()
    except (KeyError, OSError, UnicodeError):
        license_text = ""
    is_latex2sympy_mit = (
        "The MIT License (MIT)" in license_text and "Copyright 2016, latex2sympy" in license_text
    )
    item, error = _component(
        distribution=distribution,
        name="latex2sympy",
        expression="MIT" if is_latex2sympy_mit and source_paths else None,
        license_paths=[license_path],
        evidence_paths=[license_path, *source_paths],
        binary_paths=[],
        version="as-bundled",
        allowed=allowed,
        licensing=licensing,
        archive_path=archive_path,
        detail=(
            None
            if is_latex2sympy_mit and source_paths
            else "the bundled latex2sympy source or its MIT license is missing or unrecognized"
        ),
    )
    return [item], [error] if error else []


def _audit_opencv_components(distribution, allowed, licensing, archive_path):
    """Report restrictive Linux libraries named by OpenCV wheel notices."""
    files = {item.as_posix(): item for item in distribution.files or ()}
    distribution_name = normalized(distribution.metadata["Name"]).replace("-", "_")
    license_path = f"{distribution_name}-{distribution.version}.dist-info/LICENSE-3RD-PARTY.txt"
    if license_path not in files:
        return [
            _component(
                distribution=distribution,
                name="bundled native library inventory",
                expression=None,
                license_paths=[],
                evidence_paths=[],
                binary_paths=[],
                version="unknown",
                allowed=allowed,
                licensing=licensing,
                archive_path=archive_path,
                detail="OpenCV wheel has no third-party license inventory",
            )[0]
        ], [
            (
                f"component:{distribution.metadata['Name']}/bundled native library inventory",
                "unknown",
                "Unresolved",
                "OpenCV wheel has no third-party license inventory",
            )
        ]

    try:
        license_text = distribution.locate_file(files[license_path]).read_text()
    except (OSError, UnicodeError):
        license_text = ""
    library_directory = f"{distribution_name}.libs/"
    binaries = sorted(
        path
        for path in files
        if path.startswith(library_directory)
        and re.search(r"\.so(?:\.|$)", PurePosixPath(path).name)
    )
    definitions = [
        (
            "FFmpeg",
            "LGPL-2.1-only",
            "FFmpeg is redistributed within all opencv-python packages.",
            r"GNU LESSER GENERAL PUBLIC LICENSE\s+Version\s+2\.1",
            r"lib(?:avcodec|avdevice|avfilter|avformat|avutil|swresample|swscale)-",
        ),
        (
            "libvpx",
            "BSD-3-Clause",
            "libvpx is redistributed within all opencv-python Linux packages.",
            r"The WebM Project authors",
            r"libvpx-",
        ),
    ]
    if normalized(distribution.metadata["Name"]) == "opencv-python":
        definitions.append(
            (
                "Qt 5",
                "LGPL-3.0-only",
                "Qt 5 is redistributed within non-headless opencv-python Linux and macOS packages.",
                r"GNU LESSER GENERAL PUBLIC LICENSE\s+Version\s+3(?:\D|$)",
                r"libQt5",
            )
        )

    components = []
    errors = []
    for name, expression, marker, license_pattern, binary_pattern in definitions:
        matched_binaries = [path for path in binaries if re.search(binary_pattern, path)]
        license_present = marker in license_text and re.search(license_pattern, license_text)
        item, error = _component(
            distribution=distribution,
            name=name,
            expression=expression if license_present and matched_binaries else None,
            license_paths=[license_path],
            evidence_paths=[license_path],
            binary_paths=matched_binaries,
            version="as-bundled",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=(
                None
                if license_present and matched_binaries
                else "the advertised OpenCV component or its native binary is missing"
            ),
        )
        components.append(item)
        if error:
            errors.append(error)

    unlicensed_runtime_paths = [
        path
        for path in binaries
        if PurePosixPath(path).name.startswith(("libgfortran-", "libquadmath-", "libopenblas"))
    ]
    if unlicensed_runtime_paths:
        item, error = _component(
            distribution=distribution,
            name="unmapped compiler and BLAS runtime libraries",
            expression=None,
            license_paths=[],
            evidence_paths=[license_path],
            binary_paths=unlicensed_runtime_paths,
            version="as-bundled",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=(
                "OpenCV redistributes GCC and BLAS runtime binaries, but its bundled license "
                "inventory does not identify their source and license terms"
            ),
        )
        components.append(item)
        errors.append(error)
    return components, errors


def _audit_onnxruntime_components(distribution, allowed, licensing, archive_path):
    """Keep the separately licensed Eigen contribution visible in ONNX Runtime."""
    files = {item.as_posix(): item for item in distribution.files or ()}
    notice_path = "onnxruntime/ThirdPartyNotices.txt"
    source_paths = [
        path for path in files if path.startswith("onnxruntime/") and "/eigen/" in path.lower()
    ]
    try:
        notices = distribution.locate_file(files[notice_path]).read_text()
    except (KeyError, OSError, UnicodeError):
        notices = ""
    has_mpl_eigen = re.search(r"(?ms)^Eigen\s*$.*?^MPL v2\.0\s*$", notices)
    item, error = _component(
        distribution=distribution,
        name="Eigen",
        expression="MPL-2.0" if has_mpl_eigen else None,
        license_paths=[notice_path] if has_mpl_eigen else [],
        evidence_paths=[notice_path, *source_paths],
        binary_paths=[
            path
            for path in files
            if path.startswith("onnxruntime/capi/") and PurePosixPath(path).suffix == ".so"
        ],
        version="as-bundled",
        allowed=allowed,
        licensing=licensing,
        archive_path=archive_path,
        detail=(
            "the ONNX Runtime notices do not identify the bundled Eigen MPL-2.0 component"
            if not has_mpl_eigen
            else (
                None
                if source_paths
                else "the wheel contains Eigen notices but does not include the MPL-covered source"
            )
        ),
    )
    if not source_paths and error is None:
        error = (
            f"component:{distribution.metadata['Name']}/Eigen",
            "as-bundled",
            "Unresolved",
            "the wheel contains Eigen notices but does not include the MPL-covered source",
        )
        item["license_status"] = "Unresolved"
        item["source_material_status"] = "Missing"
        item["obligations"].append("provide MPL-covered Eigen source for on-prem distribution")
    elif source_paths:
        item["source_material_status"] = "Present"
    return [item], [error] if error else []


def _audit_soundfile_components(distribution, allowed, licensing, archive_path):
    """Audit libsndfile and codecs bundled by python-soundfile wheels."""
    components = []
    errors = []
    files = {item.as_posix(): item for item in distribution.files or ()}
    binary_paths = sorted(
        path
        for path in files
        if path.startswith("_soundfile_data/libsndfile_")
        and PurePosixPath(path).suffix in {".so", ".dylib", ".dll"}
    )
    if not binary_paths:
        return components, errors

    copying_path = "_soundfile_data/COPYING"
    try:
        copying = distribution.locate_file(files[copying_path]).read_text()
    except (KeyError, OSError, UnicodeError):
        copying = ""
    copying_version = re.search(r"GNU LESSER GENERAL PUBLIC LICENSE\s+Version\s+([0-9.]+)", copying)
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
        return components, errors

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


def _audit_scipy_components(distribution, allowed, licensing, archive_path):
    """Audit native libraries named in the SciPy wheel's combined license inventory."""
    return _audit_native_license_inventory(
        distribution,
        allowed,
        licensing,
        archive_path,
        directory="scipy.libs/",
        license_suffix=".dist-info/LICENSE.txt",
    )


def _audit_numpy_components(distribution, allowed, licensing, archive_path):
    """Audit native libraries named in the NumPy wheel's combined license inventory."""
    return _audit_native_license_inventory(
        distribution,
        allowed,
        licensing,
        archive_path,
        directory="numpy.libs/",
        license_suffix=".dist-info/licenses/LICENSE.txt",
    )


def _audit_native_license_inventory(
    distribution,
    allowed,
    licensing,
    archive_path,
    *,
    directory: str,
    license_suffix: str,
):
    """Audit native libraries against the component records in a wheel license inventory."""
    components = []
    errors = []
    files = {item.as_posix(): item for item in distribution.files or ()}
    bundled_paths = sorted(
        path
        for path in files
        if path.startswith(directory)
        and any(extension in PurePosixPath(path).name for extension in (".so", ".dylib", ".dll"))
    )
    license_paths = sorted(
        path
        for path in files
        if path.endswith(license_suffix)
        and path.startswith(f"{normalized(distribution.metadata['Name'])}-")
    )
    family = distribution.metadata.get("Name", "Python")
    if len(license_paths) != 1:
        item, error = _component(
            distribution=distribution,
            name="bundled library inventory",
            expression=None,
            license_paths=[],
            evidence_paths=[],
            binary_paths=bundled_paths,
            version="unknown",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=(
                f"the {family} wheel must contain exactly one matching license inventory to "
                "identify bundled native library terms"
            ),
        )
        components.append(item)
        errors.append(error)
        return components, errors

    license_path = license_paths[0]
    try:
        license_text = distribution.locate_file(files[license_path]).read_text()
    except (OSError, UnicodeError):
        license_text = ""
    entries = list(re.finditer(r"(?m)^Name:\s*(.+?)\s*$", license_text))
    if not entries:
        item, error = _component(
            distribution=distribution,
            name="bundled library inventory",
            expression=None,
            license_paths=[license_path],
            evidence_paths=[],
            binary_paths=bundled_paths,
            version="unknown",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=f"the {family} license file has no parseable bundled-component inventory",
        )
        components.append(item)
        errors.append(error)
        return components, errors

    covered_paths = set()
    for index, match in enumerate(entries):
        end = entries[index + 1].start() if index + 1 < len(entries) else len(license_text)
        block = license_text[match.end() : end]
        name = match.group(1).strip()
        files_match = re.search(r"(?m)^Files:\s*(.+?)\s*$", block)
        license_match = re.search(r"(?m)^License:\s*(.+?)\s*$", block)
        if files_match is None:
            continue
        patterns = [pattern.strip() for pattern in re.split(r"[,;]", files_match.group(1))]
        binary_paths = sorted(
            path
            for path in bundled_paths
            if any(
                fnmatch.fnmatchcase(path, pattern)
                or (pattern.endswith(".so") and fnmatch.fnmatchcase(path, f"{pattern}*"))
                for pattern in patterns
            )
        )
        if not binary_paths:
            continue
        covered_paths.update(binary_paths)
        expression = license_match.group(1).strip() if license_match else None
        item, error = _component(
            distribution=distribution,
            name=name,
            expression=expression,
            license_paths=[license_path],
            evidence_paths=[license_path],
            binary_paths=binary_paths,
            version="as-bundled",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=(
                None
                if license_match
                else f"the {family} bundled-component entry has no license expression"
            ),
        )
        components.append(item)
        if error:
            errors.append(error)
    uncovered_paths = sorted(set(bundled_paths) - covered_paths)
    if uncovered_paths:
        item, error = _component(
            distribution=distribution,
            name="unclassified bundled libraries",
            expression=None,
            license_paths=[license_path],
            evidence_paths=[license_path],
            binary_paths=uncovered_paths,
            version="unknown",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=(
                f"the {family} license inventory does not classify these bundled libraries: "
                + ", ".join(uncovered_paths)
            ),
        )
        components.append(item)
        errors.append(error)
    return components, errors
