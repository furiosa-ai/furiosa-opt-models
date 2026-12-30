from __future__ import annotations

import re
import sys
import types
from pathlib import Path, PurePosixPath

import pytest

pytestmark = pytest.mark.cpu

REPO_ROOT = Path(__file__).resolve().parents[1]


class LicenseSymbol:
    def __init__(self, key: str) -> None:
        self.key = key
        self.operator = ""


class LicenseParser:
    def parse(self, expression: str, validate: bool = True) -> LicenseSymbol:
        del validate
        return LicenseSymbol(expression)


def import_component_audit(monkeypatch: pytest.MonkeyPatch):
    """Load the scanner without requiring audit-only SPDX tooling in wheel tests."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    metadata = types.ModuleType("audit_python_license_metadata")
    metadata.normalized = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    metadata.expression_is_allowed = lambda expression, allowed: expression.key in allowed
    monkeypatch.setitem(sys.modules, "audit_python_license_metadata", metadata)
    from audit_python_bundle_components import audit_bundled_components

    return audit_bundled_components


def audit_archive_path(package: str, version: str, path: str) -> str:
    normalized = re.sub(r"[-_.]+", "-", package).lower()
    return f"licenses/{normalized}/{version}/{path}"


def test_development_only_node_bundle_is_rejected_only_in_product_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Development scans retain the npm inventory without treating it as product content."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from audit_embedded_npm import npm_scope_issue

    assert npm_scope_issue("development", True, "24.19.0") is None
    assert npm_scope_issue("product", True, "24.19.0") == (
        "nodejs-wheel-binaries",
        "24.19.0",
        "Unresolved",
        "Node.js/npm is development-only and cannot be part of a product profile",
    )
    unclassified = npm_scope_issue("development", False, "24.19.0")
    assert unclassified is not None
    assert unclassified[2] == "Unresolved"


def test_sympy_latex_parser_license_is_audited_as_a_separate_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bundled latex2sympy grammar keeps its own MIT license in the report."""
    audit_bundled_components = import_component_audit(monkeypatch)

    license_path = PurePosixPath("sympy/parsing/latex/LICENSE.txt")
    grammar_path = PurePosixPath("sympy/parsing/latex/LaTeX.g4")
    license_text = "The MIT License (MIT)\n\nCopyright 2016, latex2sympy\n"

    class Distribution:
        metadata = {"Name": "sympy"}
        version = "1.14.0"
        files = [license_path, grammar_path]

        def __init__(self) -> None:
            (tmp_path / license_path).parent.mkdir(parents=True)
            (tmp_path / license_path).write_text(license_text)
            (tmp_path / grammar_path).write_text("grammar LaTeX;\n")

        def locate_file(self, path: PurePosixPath) -> Path:
            return tmp_path / path

    components, errors = audit_bundled_components(
        [Distribution()], {"MIT"}, LicenseParser(), audit_archive_path
    )

    assert errors == []
    assert len(components) == 1
    assert components[0]["name"] == "latex2sympy"
    assert components[0]["license_expression"] == "MIT"
    assert components[0]["license_status"] == "SPDX match"
    assert [item["path"] for item in components[0]["license_files"]] == [license_path.as_posix()]


def test_opencv_license_inventory_exposes_lgpl_components_and_unmapped_runtimes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Apache package metadata must not hide separately licensed Linux binaries."""
    audit_bundled_components = import_component_audit(monkeypatch)

    inventory_path = PurePosixPath("opencv_python-5.1.0.95.dist-info/LICENSE-3RD-PARTY.txt")
    binary_paths = [
        PurePosixPath("opencv_python.libs/libavcodec-abc.so.63"),
        PurePosixPath("opencv_python.libs/libvpx-abc.so.11"),
        PurePosixPath("opencv_python.libs/libQt5Core-abc.so.5"),
        PurePosixPath("opencv_python.libs/libquadmath-abc.so.0"),
    ]
    inventory = "\n".join(
        [
            "FFmpeg is redistributed within all opencv-python packages.",
            "GNU LESSER GENERAL PUBLIC LICENSE Version 2.1",
            "libvpx is redistributed within all opencv-python Linux packages.",
            "The WebM Project authors",
            "Qt 5 is redistributed within non-headless opencv-python Linux and macOS packages.",
            "GNU LESSER GENERAL PUBLIC LICENSE Version 3",
        ]
    )

    class Distribution:
        metadata = {"Name": "opencv-python"}
        version = "5.1.0.95"
        files = [inventory_path, *binary_paths]

        def __init__(self) -> None:
            for path in self.files:
                full_path = tmp_path / path
                full_path.parent.mkdir(parents=True, exist_ok=True)
                full_path.write_text(inventory if path == inventory_path else "binary")

        def locate_file(self, path: PurePosixPath) -> Path:
            return tmp_path / path

    components, errors = audit_bundled_components(
        [Distribution()],
        {"BSD-3-Clause", "MIT", "MPL-2.0"},
        LicenseParser(),
        audit_archive_path,
    )
    by_name = {component["name"]: component for component in components}

    assert by_name["FFmpeg"]["license_expression"] == "LGPL-2.1-only"
    assert by_name["FFmpeg"]["license_status"] == "SPDX mismatch"
    assert by_name["FFmpeg"]["source_material_status"] == (
        "Required; not included in audit artifacts"
    )
    assert by_name["Qt 5"]["license_expression"] == "LGPL-3.0-only"
    assert by_name["Qt 5"]["license_status"] == "SPDX mismatch"
    assert by_name["Qt 5"]["source_material_status"] == (
        "Required; not included in audit artifacts"
    )
    assert by_name["libvpx"]["license_status"] == "SPDX match"
    assert by_name["unmapped compiler and BLAS runtime libraries"]["license_status"] == (
        "Unresolved"
    )
    assert (
        by_name["unmapped compiler and BLAS runtime libraries"]["source_material_status"]
        == "Unknown"
    )
    assert {error[0] for error in errors} == {
        "component:opencv-python/FFmpeg",
        "component:opencv-python/Qt 5",
        "component:opencv-python/unmapped compiler and BLAS runtime libraries",
    }


def test_onnxruntime_mpl_notice_without_source_remains_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MPL notices alone do not satisfy the source availability condition."""
    audit_bundled_components = import_component_audit(monkeypatch)

    notice_path = PurePosixPath("onnxruntime/ThirdPartyNotices.txt")
    binary_path = PurePosixPath("onnxruntime/capi/libonnxruntime_providers_shared.so")

    class Distribution:
        metadata = {"Name": "onnxruntime"}
        version = "1.32.0"
        files = [notice_path, binary_path]

        def __init__(self) -> None:
            for path, content in (
                (notice_path, "Eigen\n\nMPL v2.0\nMozilla Public License Version 2.0\n"),
                (binary_path, "binary"),
            ):
                full_path = tmp_path / path
                full_path.parent.mkdir(parents=True, exist_ok=True)
                full_path.write_text(content)

        def locate_file(self, path: PurePosixPath) -> Path:
            return tmp_path / path

    components, errors = audit_bundled_components(
        [Distribution()], {"MPL-2.0"}, LicenseParser(), audit_archive_path
    )

    assert len(components) == 1
    assert components[0]["license_expression"] == "MPL-2.0"
    assert components[0]["license_status"] == "Unresolved"
    assert components[0]["source_material_status"] == "Missing"
    assert errors[0][2:] == (
        "Unresolved",
        "the wheel contains Eigen notices but does not include the MPL-covered source",
    )
