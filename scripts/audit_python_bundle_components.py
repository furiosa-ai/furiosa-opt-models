#!/usr/bin/env python3
"""Audit libraries bundled inside Python runtime wheels."""

from __future__ import annotations

import fnmatch
import hashlib
import importlib.metadata
import re
from pathlib import PurePosixPath

from audit_python_license_metadata import (
    PythonLicenseClarification,
    expression_is_allowed,
    normalized,
    read_distribution_file,
    verified_additional_license_evidence,
)

OPENCV_THIRD_PARTY_NOTICE_SHA256 = (
    "62e642873f509a614458665c9e75522545bc6120ff45bda27617958725e22ff3"
)
OPENCV_BINARY_FINGERPRINTS = {
    (
        "opencv-python",
        "5.1.0.95",
        "FFmpeg",
    ): "554d985198f4f99b792226fdbf85d90daf45115f5b44d157cecf01dab047007a",
    (
        "opencv-python",
        "5.1.0.95",
        "libvpx",
    ): "e3e12b1aff4e04d9b9d9226029f3bb9ef79c707d2a8fa1bd4d302947367abd98",
    (
        "opencv-python",
        "5.1.0.95",
        "Qt 5",
    ): "68ffdb21620959ffd2bd1814d2c397e331fc127e550de41d34cedaaf320fa1ad",
    (
        "opencv-python-headless",
        "5.1.0.95",
        "FFmpeg",
    ): "75d7313417716a4a08248066516c2b92b67674560641253d9c8f7d107217fc0a",
    (
        "opencv-python-headless",
        "5.1.0.95",
        "libvpx",
    ): "53eb7dea0684cd05c79ab56682f0e883340ba4ca5df5826f033604cf09b97674",
}


def _spdx_expression(value: str) -> str | None:
    aliases = {
        "LGPL-2+": "LGPL-2.0-or-later",
        "LGPL-2.1": "LGPL-2.1-or-later",
    }
    return aliases.get(value.strip(), value.strip()) or None


def _file_evidence(distribution, files: dict[str, object], paths: list[str]) -> list[dict]:
    evidence = []
    for path in paths:
        file = files.get(path)
        if file is None:
            continue
        try:
            content = read_distribution_file(distribution, file)
        except (OSError, ValueError):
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


def _binary_fingerprint(distribution, files: dict[str, object], paths: list[str]) -> str | None:
    evidence = _file_evidence(distribution, files, sorted(paths))
    if len(evidence) != len(paths):
        return None
    encoded = "\n".join(
        f"{item['path']}\0{item['size_bytes']}\0{item['sha256']}" for item in evidence
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _license_files(distribution, files, package_version: str, paths: list[str], archive_path):
    result = []
    material = []
    for path in paths:
        file = files.get(path)
        if file is None:
            continue
        try:
            content = read_distribution_file(distribution, file)
        except (OSError, ValueError):
            continue
        if not content.strip():
            continue
        evidence = {
            "path": path,
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        bundle_path = archive_path(distribution.metadata["Name"], package_version, path)
        result.append({**evidence, "bundle_path": bundle_path})
        material.append((bundle_path, content))
    return result, material


def _attach_source_reviewed_license_material(
    component: dict,
    evidence: list[tuple[dict, str, bytes]],
    distribution,
    archive_path,
) -> bool:
    """Retain exact upstream license files for one fingerprinted bundled component."""
    matches = [
        (item, filename, content)
        for item, filename, content in evidence
        if normalized(item["name"]) == normalized(component["name"])
        and item["expression"] == component["license_expression"]
    ]
    if not matches:
        return False
    if "GCC-exception-3.1" in component["license_expression"]:
        required_files = {"COPYING3", "COPYING.RUNTIME"}
        if required_files - {filename for _, filename, _ in matches}:
            return False

    package_name = distribution.metadata["Name"]
    for item, filename, content in matches:
        path = f"source-reviewed/{normalized(item['name'])}/{filename}"
        bundle_path = archive_path(package_name, distribution.version, path)
        component["license_files"].append(
            {
                "path": path,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "bundle_path": bundle_path,
            }
        )
        component["_license_material"].append((bundle_path, content))

    component["license_status"] = "Source-reviewed"
    component["license_material_status"] = "Present"
    component["source_reviewed_license_evidence"] = [
        {
            "name": item["name"],
            "expression": item["expression"],
            "applies_to": item["applies-to"],
            "evidence_url": item["evidence-url"],
            "evidence_sha256": item["evidence-sha256"],
            "evidence_file": item.get("evidence-file"),
            "artifact_url": item.get("artifact-url"),
            "artifact_sha256": item.get("artifact-sha256"),
        }
        for item, _, _ in matches
    ]
    return True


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
    clarifications: dict[tuple[str, str], PythonLicenseClarification] | None = None,
) -> tuple[list[dict], list[tuple[str, str, str, str]]]:
    """Audit license inventories for native libraries bundled in Python wheels."""
    components = []
    errors = []
    clarifications = clarifications or {}
    for distribution in distributions:
        name = normalized(distribution.metadata.get("Name", ""))
        clarification = clarifications.get((name, distribution.version))
        additional_evidence = []
        if clarification:
            try:
                additional_evidence = verified_additional_license_evidence(clarification, allowed)
            except Exception:
                # The owning package audit also reports failed source evidence. Any bundled
                # component that depends on it remains unresolved below.
                additional_evidence = []
        if name == "soundfile" and distribution.version == "0.13.1" and not additional_evidence:
            files = {item.as_posix(): item for item in distribution.files or ()}
            binary_evidence = _file_evidence(
                distribution, files, ["_soundfile_data/libsndfile_x86_64.so"]
            )
            shared_binary_clarification = clarifications.get(("soundfile", "0.14.0"))
            if shared_binary_clarification and _is_reviewed_soundfile_binary(binary_evidence):
                try:
                    additional_evidence = verified_additional_license_evidence(
                        shared_binary_clarification, allowed
                    )
                except Exception:
                    # The component audit below fails closed if the shared source evidence is
                    # incomplete or cannot be verified.
                    additional_evidence = []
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
                distribution, allowed, licensing, archive_path, additional_evidence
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
                distribution, allowed, licensing, archive_path, additional_evidence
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
        license_text = read_distribution_file(distribution, files[license_path]).decode()
    except (KeyError, OSError, ValueError, UnicodeError):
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
        license_text = read_distribution_file(distribution, files[license_path]).decode()
    except (KeyError, OSError, ValueError, UnicodeError):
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


def _audit_opencv_components(distribution, allowed, licensing, archive_path, additional_evidence):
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
        license_text = read_distribution_file(distribution, files[license_path]).decode()
    except (OSError, ValueError, UnicodeError):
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

    # These exact binary hashes were matched to the OpenCV 5.1.0.95 x86_64 wheel
    # and its pinned build image's RPM records. A different binary remains unresolved.
    runtime_components = [
        (
            "OpenBLAS",
            "0.3.15-6.el8",
            "BSD-3-Clause",
            r"libopenblasp-r0-59ffcd50\.3\.15\.so$",
            "662f50460154002bd792d5e1cc921b6634123e5d195e652cf56387c0ab66fcd8",
        ),
        (
            "LAPACK",
            "3.8.0",
            "BSD-3-Clause",
            r"libopenblasp-r0-59ffcd50\.3\.15\.so$",
            "662f50460154002bd792d5e1cc921b6634123e5d195e652cf56387c0ab66fcd8",
        ),
        (
            "libgfortran",
            "8.5.0-30.el8_10.alma.1",
            "GPL-3.0-or-later WITH GCC-exception-3.1",
            r"libgfortran-c796d592\.so\.5\.0\.0$",
            "def96d59015036c3348aaa1a4239ec795ee73752bdfebf17fb297cc0adbf95f1",
        ),
        (
            "libquadmath",
            "8.5.0-30.el8_10.alma.1",
            "LGPL-2.1-only",
            r"libquadmath-e4014734\.so\.0\.0\.0$",
            "8ebd51da90eb38ab760011bce06d4dd8f3d7dd3d8cedbd53ed4db949117b7862",
        ),
    ]

    components = []
    errors = []
    notice_evidence = _file_evidence(distribution, files, [license_path])
    notice_matches = (
        len(notice_evidence) == 1
        and notice_evidence[0]["sha256"] == OPENCV_THIRD_PARTY_NOTICE_SHA256
    )
    for name, expression, marker, license_pattern, binary_pattern in definitions:
        matched_binaries = [path for path in binaries if re.search(binary_pattern, path)]
        expected_fingerprint = OPENCV_BINARY_FINGERPRINTS.get(
            (normalized(distribution.metadata["Name"]), distribution.version, name)
        )
        fingerprint = _binary_fingerprint(distribution, files, matched_binaries)
        exact_evidence = (
            notice_matches
            and expected_fingerprint is not None
            and fingerprint == expected_fingerprint
        )
        license_present = marker in license_text and re.search(license_pattern, license_text)
        recognized = license_present and bool(matched_binaries) and exact_evidence
        item, error = _component(
            distribution=distribution,
            name=name,
            expression=expression if recognized else None,
            license_paths=[license_path],
            evidence_paths=[license_path],
            binary_paths=matched_binaries,
            version="as-bundled",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=(
                None
                if recognized
                else (
                    "the OpenCV notice or native binary does not match exact source-reviewed "
                    "wheel evidence"
                )
            ),
        )
        components.append(item)
        if error:
            errors.append(error)

    expected_runtime_paths = set()
    for name, version, expression, binary_pattern, expected_sha256 in runtime_components:
        matched_binaries = [path for path in binaries if re.search(binary_pattern, path)]
        if not matched_binaries:
            continue
        expected_runtime_paths.update(matched_binaries)
        matched_evidence = _file_evidence(distribution, files, matched_binaries)
        fingerprint_matches = (
            len(matched_evidence) == 1 and matched_evidence[0]["sha256"] == expected_sha256
        )
        item, error = _component(
            distribution=distribution,
            name=name,
            expression=expression if fingerprint_matches else None,
            license_paths=[],
            evidence_paths=[license_path],
            binary_paths=matched_binaries,
            version=version if fingerprint_matches else "unknown",
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
            detail=(
                None
                if fingerprint_matches
                else (
                    "the exact OpenCV wheel binary is absent or its SHA-256 does not match "
                    "the source-reviewed runtime"
                )
            ),
        )
        if fingerprint_matches and _attach_source_reviewed_license_material(
            item, additional_evidence, distribution, archive_path
        ):
            error = None
        components.append(item)
        if error:
            errors.append(error)

    unmapped_runtime_paths = [
        path
        for path in binaries
        if PurePosixPath(path).name.startswith(("libgfortran-", "libquadmath-", "libopenblas"))
        and path not in expected_runtime_paths
    ]
    if unmapped_runtime_paths:
        item, error = _component(
            distribution=distribution,
            name="unmapped compiler and BLAS runtime libraries",
            expression=None,
            license_paths=[],
            evidence_paths=[license_path],
            binary_paths=unmapped_runtime_paths,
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
        notices = read_distribution_file(distribution, files[notice_path]).decode()
    except (KeyError, OSError, ValueError, UnicodeError):
        notices = ""
    has_mpl_eigen = re.search(r"(?ms)^Eigen\s*$.*?^MPL v2\.0\s*$", notices)
    has_mpl_text = all(
        marker in notices
        for marker in (
            "Mozilla Public License Version 2.0",
            "1. Definitions",
            "Exhibit A - Source Code Form License Notice",
            'Exhibit B - "Incompatible With Secondary Licenses" Notice',
        )
    )
    item, error = _component(
        distribution=distribution,
        name="Eigen",
        expression="MPL-2.0" if has_mpl_eigen else None,
        license_paths=[notice_path] if has_mpl_eigen and has_mpl_text else [],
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
            else None
            if has_mpl_text
            else "the ONNX Runtime wheel identifies Eigen/MPL but omits the full MPL-2.0 text"
        ),
    )
    if source_paths:
        item["source_material_status"] = "Present"
    return [item], [error] if error else []


def _audit_soundfile_components(
    distribution, allowed, licensing, archive_path, additional_evidence
):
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

    binary_evidence = _file_evidence(distribution, files, binary_paths)
    exact_linux_binary = _is_reviewed_soundfile_binary(binary_evidence)

    copying_path = "_soundfile_data/COPYING"
    try:
        copying = read_distribution_file(distribution, files[copying_path]).decode()
    except (KeyError, OSError, ValueError, UnicodeError):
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
        version="1.2.2" if exact_linux_binary else "as-bundled",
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
        notes = read_distribution_file(distribution, files[notes_path]).decode()
    except (KeyError, OSError, ValueError, UnicodeError):
        notes = ""

    codec_versions = {
        "libflac": "1.4.3",
        "libmp3lame": "3.100",
        "libmpg123": "1.32.3",
        "libogg": "1.3.5",
        "libopus": "1.4",
        "libvorbis": "1.3.7",
    }
    if not notes and exact_linux_binary and len(additional_evidence) == len(codec_versions):
        evidence_by_name = {
            normalized(item["name"]): (item, filename, content)
            for item, filename, content in additional_evidence
        }
        if set(evidence_by_name) == set(codec_versions):
            for name, version in codec_versions.items():
                evidence = evidence_by_name[name]
                item, error = _component(
                    distribution=distribution,
                    name=evidence[0]["name"],
                    expression=evidence[0]["expression"],
                    license_paths=[],
                    evidence_paths=[],
                    binary_paths=binary_paths,
                    version=version,
                    allowed=allowed,
                    licensing=licensing,
                    archive_path=archive_path,
                )
                if _attach_source_reviewed_license_material(
                    item, [evidence], distribution, archive_path
                ):
                    error = None
                components.append(item)
                if error:
                    errors.append(error)
            return components, errors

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
        version = (
            codec_versions.get(normalized(name), "unknown") if exact_linux_binary else "unknown"
        )
        item, error = _component(
            distribution=distribution,
            name=name,
            expression=expression,
            license_paths=[],
            evidence_paths=[notes_path],
            binary_paths=binary_paths,
            version=version,
            allowed=allowed,
            licensing=licensing,
            archive_path=archive_path,
        )
        if exact_linux_binary and _attach_source_reviewed_license_material(
            item, additional_evidence, distribution, archive_path
        ):
            error = None
        components.append(item)
        if error:
            errors.append(error)
    return components, errors


def _is_reviewed_soundfile_binary(binary_evidence: list[dict]) -> bool:
    return (
        len(binary_evidence) == 1
        and binary_evidence[0]["path"] == "_soundfile_data/libsndfile_x86_64.so"
        and binary_evidence[0]["sha256"]
        == "c872fb84af2afc0e96b603e0000f0f407af86c49ad1126f2785e5722c7bb27d7"
    )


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
        license_suffix=(".dist-info/licenses/LICENSE.txt", ".dist-info/LICENSE.txt"),
    )


def _audit_native_license_inventory(
    distribution,
    allowed,
    licensing,
    archive_path,
    *,
    directory: str,
    license_suffix: str | tuple[str, ...],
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
    license_suffixes = (license_suffix,) if isinstance(license_suffix, str) else license_suffix
    license_paths = sorted(
        path
        for path in files
        if any(path.endswith(suffix) for suffix in license_suffixes)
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
        license_text = read_distribution_file(distribution, files[license_path]).decode()
    except (OSError, ValueError, UnicodeError):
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
