"""Test Python license audit behavior and bundled-component coverage."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import sys
import types
import zipfile
from pathlib import Path, PurePosixPath
from threading import Barrier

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


def import_component_audit(
    monkeypatch: pytest.MonkeyPatch,
    component_evidence: list[tuple[dict, str, bytes]] | None = None,
):
    """Load the scanner without requiring audit-only SPDX tooling in wheel tests."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    metadata = types.ModuleType("audit_python_license_metadata")
    metadata.PythonLicenseClarification = dict
    metadata.normalized = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    metadata.expression_is_allowed = lambda expression, allowed: expression.key in allowed
    metadata.read_distribution_file = lambda distribution, path: distribution.locate_file(
        path
    ).read_bytes()

    def additional_license_evidence(clarification, allowed):
        del allowed
        if clarification.get("test_component_evidence"):
            return component_evidence or []
        return []

    metadata.verified_additional_license_evidence = additional_license_evidence
    monkeypatch.setitem(sys.modules, "audit_python_license_metadata", metadata)
    source = REPO_ROOT / "scripts/audit_python_bundle_components.py"
    spec = importlib.util.spec_from_file_location("audit_python_bundle_components_test", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "audit_python_bundle_components_test", module)
    spec.loader.exec_module(module)

    return module.audit_bundled_components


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


def test_soundfile_environment_clarification_loads_the_pinned_wheel_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 0.14.0 environment clarification is unique and keeps its exact wheel evidence."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import audit_python_license_metadata as metadata

    clarification = metadata.load_clarifications()[("soundfile", "0.14.0")]

    assert clarification["expression"] == "BSD-3-Clause"
    assert clarification["evidence-file"] == "soundfile-0.14.0.dist-info/LICENSE"
    assert clarification["artifact-url"].endswith(
        "soundfile-0.14.0-py2.py3-none-manylinux_2_28_x86_64.whl"
    )


def test_legacy_soundfile_wheel_uses_inventory_for_its_exact_reviewed_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse codec evidence only for the exact 0.13.1 libsndfile binary."""
    binary_path = "_soundfile_data/libsndfile_x86_64.so"
    binary_sha256 = "c872fb84af2afc0e96b603e0000f0f407af86c49ad1126f2785e5722c7bb27d7"
    reported_binary_sha256 = binary_sha256
    codec_versions = {
        "libflac": "1.4.3",
        "libmp3lame": "3.100",
        "libmpg123": "1.32.3",
        "libogg": "1.3.5",
        "libopus": "1.4",
        "libvorbis": "1.3.7",
    }
    component_evidence = [
        (
            {
                "name": name,
                "expression": (
                    "BSD-3-Clause"
                    if name in {"libflac", "libogg", "libopus", "libvorbis"}
                    else "LGPL-2.1-or-later"
                ),
                "applies-to": f"exact reviewed binary SHA-256 {binary_sha256}",
                "evidence-url": f"https://example.test/{name}/LICENSE",
                "evidence-sha256": hashlib.sha256(name.encode()).hexdigest(),
                "artifact-url": f"https://example.test/{name}/source.tar.gz",
                "artifact-sha256": hashlib.sha256(f"{name}-source".encode()).hexdigest(),
            },
            "LICENSE",
            f"{name} license text\n".encode(),
        )
        for name in codec_versions
    ]
    audit_bundled_components = import_component_audit(monkeypatch, component_evidence)
    module = sys.modules["audit_python_bundle_components_test"]
    original_file_evidence = module._file_evidence

    def file_evidence(distribution, files, paths):
        if paths == [binary_path]:
            return [
                {
                    "path": binary_path,
                    "size_bytes": 10,
                    "sha256": reported_binary_sha256,
                }
            ]
        return original_file_evidence(distribution, files, paths)

    monkeypatch.setattr(module, "_file_evidence", file_evidence)

    copying_path = PurePosixPath("_soundfile_data/COPYING")
    binary_file_path = PurePosixPath(binary_path)

    class Distribution:
        metadata = {"Name": "soundfile"}
        version = "0.13.1"
        files = [copying_path, binary_file_path]

        def __init__(self) -> None:
            copying = "GNU LESSER GENERAL PUBLIC LICENSE Version 2.1\nor any later version\n"
            (tmp_path / copying_path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / copying_path).write_text(copying)
            (tmp_path / binary_file_path).write_bytes(b"exact wheel binary")

        def locate_file(self, path: PurePosixPath) -> Path:
            return tmp_path / path

    clarifications = {
        ("soundfile", "0.13.1"): {"scope": "environment"},
        ("soundfile", "0.14.0"): {"test_component_evidence": True},
    }
    components, errors = audit_bundled_components(
        [Distribution()],
        {"BSD-3-Clause", "LGPL-2.1-or-later"},
        LicenseParser(),
        audit_archive_path,
        clarifications,
    )
    by_name = {component["name"]: component for component in components}

    assert errors == []
    assert set(codec_versions) <= set(by_name)
    for name in codec_versions:
        component = by_name[name]
        assert component["license_status"] == "Source-reviewed"
        assert component["license_files"][0]["path"] == (f"source-reviewed/{name}/LICENSE")

    reported_binary_sha256 = "0" * 64
    _, unresolved_errors = audit_bundled_components(
        [Distribution()],
        {"BSD-3-Clause", "LGPL-2.1-or-later"},
        LicenseParser(),
        audit_archive_path,
        clarifications,
    )
    assert any(
        error[0] == "component:soundfile/bundled codec inventory" for error in unresolved_errors
    )


def test_legacy_soundfile_clarification_pins_exact_release_wheel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The old SoundFile inventory exception is anchored to its release artifact."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import audit_python_license_metadata as metadata

    clarification = metadata.load_clarifications()[("soundfile", "0.13.1")]

    assert clarification["artifact-sha256"] == (
        "03267c4e493315294834a0870f31dbb3b28a95561b80b134f0bd3cf2d5f0e618"
    )
    assert clarification["evidence-file"] == "soundfile-0.13.1.dist-info/LICENSE"


def test_allowlisted_supervisor_license_ref_is_parsed_but_unknown_refs_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a policy-allowed, source-reviewed custom LicenseRef parses as a known term."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import audit_python_license_metadata as metadata
    from license_expression import ExpressionError

    license_ref = "LicenseRef-Supervisor-4.3.0"
    licensing = metadata.spdx_licensing({license_ref})
    parsed = licensing.parse(license_ref, validate=True)

    assert metadata.expression_is_allowed(parsed, {license_ref})
    assert metadata.distribution_obligation_status(license_ref, licensing) == (
        "preserve BSD-derived notices and mark modified files"
    )
    with pytest.raises(ExpressionError, match="Unknown license key"):
        licensing.parse("LicenseRef-Unreviewed", validate=True)


def test_parallel_python_audits_use_worker_local_spdx_parsers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent dependency checks use independent parsers and keep SPDX results valid."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import audit_python_environment as environment_audit

    original_parser = environment_audit.spdx_licensing
    parsers = []

    def new_parser(allowed: set[str]):
        parser = original_parser(allowed)
        parsers.append(parser)
        return parser

    monkeypatch.setattr(environment_audit, "spdx_licensing", new_parser)
    barrier = Barrier(4)

    class Metadata(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if key == "License-Expression":
                barrier.wait(timeout=5)
            return value

    class Distribution:
        version = "1.0.0"
        files = []

        def __init__(self, index: int) -> None:
            self.metadata = Metadata(
                {
                    "Name": f"example-{index}",
                    "License-Expression": "Apache-2.0 OR BSD-2-Clause",
                }
            )

    rows = environment_audit.audit_distributions(
        [Distribution(index) for index in range(4)],
        {"Apache-2.0", "BSD-2-Clause"},
        {},
        max_workers=4,
    )

    assert len(rows) == 4
    assert all(row[2] == "SPDX match" for row in rows)
    assert len(parsers) == 4
    assert len({id(parser) for parser in parsers}) == 4


def test_source_reviewed_wheel_license_evidence_checks_archive_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wheel license evidence is read from the pinned wheel without extraction."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import audit_python_license_metadata as metadata

    license_path = "example-1.2.3.dist-info/licenses/LICENSE"
    license_text = b"MIT License\nCopyright 2026 Example\n"
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as wheel:
        wheel.writestr(license_path, license_text)
    archive_bytes = archive.getvalue()

    monkeypatch.setattr(
        metadata.urllib.request,
        "urlopen",
        lambda request, timeout: io.BytesIO(archive_bytes),
    )
    clarification = {
        "artifact-url": "https://example.test/example-1.2.3-py3-none-any.whl",
        "artifact-sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "evidence-file": license_path,
        "evidence-sha256": hashlib.sha256(license_text).hexdigest(),
        "evidence-url": "https://example.test/example-1.2.3-py3-none-any.whl",
    }

    assert metadata.verified_license_evidence(clarification) == (
        "LICENSE",
        license_text,
    )


def test_omni_matrix_stays_within_upstream_python_support(monkeypatch: pytest.MonkeyPatch) -> None:
    """The vLLM-Omni profiles stop at the upstream package's Python 3.13 limit."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from audit_python_license_matrix import profile_python_versions

    versions = ["3.11", "3.12", "3.13", "3.14"]
    assert profile_python_versions("vllm", "omni", versions) == versions[:3]
    assert profile_python_versions("vllm", "deployment", versions) == versions[:3]
    assert profile_python_versions("vllm", "base", versions) == versions
    assert profile_python_versions("sglang", "deployment", versions) == versions


def test_matrix_python_minor_range_comes_from_requires_python_upper_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from audit_python_license_matrix import python_versions

    assert python_versions(">=3.11,<3.14") == ["3.11", "3.12", "3.13"]
    with pytest.raises(ValueError, match="finite upper"):
        python_versions(">=3.11")


def test_license_matrix_has_each_exact_framework_python_profile_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The consolidated audit still covers all 29 resolved dependency profiles."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from audit_python_license_matrix import matrix_rows
    from run_python_license_matrix import source_profile_rows

    rows = matrix_rows(("vllm", "sglang"))
    keys = [(row["framework"], row["python"], row["profile"]) for row in rows]

    assert len(keys) == 29
    assert len(keys) == len(set(keys))
    assert {row["framework"] for row in rows} == {"vllm", "sglang"}
    assert {
        (row["framework"], row["python"], row["profile"]) for row in source_profile_rows(rows)
    } == {
        ("vllm", "3.11", "test"),
        ("vllm", "3.11", "deployment"),
        ("vllm", "3.12", "deployment"),
        ("vllm", "3.13", "deployment"),
        ("sglang", "3.11", "test"),
        ("sglang", "3.11", "deployment"),
        ("sglang", "3.12", "deployment"),
        ("sglang", "3.13", "deployment"),
    }
    assert all(row["source_required"] for row in source_profile_rows(rows))
    assert all(
        row["scope"] == ("development" if row["profile"] == "test" else "product") for row in rows
    )
    assert all(isinstance(row["extras"], list) for row in rows)
    assert (
        next(row for row in rows if row["framework"] == "vllm" and row["profile"] == "base")[
            "extras"
        ]
        == []
    )


def test_embedded_python_component_license_is_written_to_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Embedded component license text and manifest evidence share one retained archive."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    metadata = types.ModuleType("audit_python_license_metadata")
    metadata.PythonLicenseClarification = dict
    metadata.ROOT = REPO_ROOT
    metadata.distribution_obligation_status = lambda expression, licensing: (
        "preserve applicable license notices"
    )
    metadata.expression_is_allowed = lambda expression, allowed: True
    metadata.license_metadata_context = lambda info: ""
    metadata.load_clarifications = lambda: {}
    metadata.normalized = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    metadata.project_manifests = lambda: []
    metadata.pypi_info = lambda name, requirements: (None, None, None)
    metadata.read_distribution_file = lambda distribution, path: distribution.locate_file(
        path
    ).read_bytes()
    metadata.spdx_licensing = lambda allowed: object()
    metadata.verified_additional_license_evidence = lambda clarification, allowed: []
    metadata.verified_license_evidence = lambda clarification: ("", b"")
    metadata.verify_license_evidence = lambda clarification: None
    metadata.verify_release_wheel_claim = lambda clarification, info: None
    monkeypatch.setitem(sys.modules, "audit_python_license_metadata", metadata)
    licensing = types.ModuleType("license_expression")
    licensing.get_spdx_licensing = lambda: object()
    monkeypatch.setitem(sys.modules, "license_expression", licensing)
    source = REPO_ROOT / "scripts/audit_python_environment.py"
    spec = importlib.util.spec_from_file_location("audit_python_environment_test", source)
    assert spec is not None and spec.loader is not None
    environment_audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(environment_audit)
    write_license_artifacts = environment_audit.write_license_artifacts

    content = b"BSD 3-Clause license text\n"
    bundle_path = "licenses/example-wheel/1.2.3/thirdparty/LICENSE"
    component = {
        "kind": "python-bundled",
        "name": "embedded-library",
        "parent_distribution": "example-wheel",
        "parent_version": "1.2.3",
        "license_files": [
            {
                "path": "thirdparty/LICENSE",
                "bundle_path": bundle_path,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        ],
        "_license_material": [(bundle_path, content)],
    }
    json_path = tmp_path / "dependencies.json"
    notices_path = tmp_path / "THIRD-PARTY-NOTICES.zip"
    package = {
        "name": "example-wheel",
        "version": "1.2.3",
        "license_expression": "BSD-3-Clause",
        "license_status": "SPDX match",
        "distribution_obligation_status": "preserve applicable license notices",
        "_license_material": [],
    }

    write_license_artifacts(
        json_path,
        notices_path,
        "test-profile",
        "product",
        "3.11",
        [package],
        [component],
    )

    with zipfile.ZipFile(notices_path) as notices:
        assert notices.read(bundle_path) == content
        manifest = json.loads(notices.read("manifest.json"))
        assert manifest["embedded_components"][0]["license_files"][0]["sha256"] == (
            hashlib.sha256(content).hexdigest()
        )
    report = json.loads(json_path.read_text())
    assert "_license_material" not in report["embedded_components"][0]
    assert package["_license_material"] == []
    assert component["_license_material"] == [(bundle_path, content)]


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


def test_tvm_ffi_libbacktrace_license_is_audited_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The nested libbacktrace license is retained alongside the parent Apache license."""
    audit_bundled_components = import_component_audit(monkeypatch)

    prefix = PurePosixPath("tvm_ffi/3rdparty/libbacktrace")
    license_path = prefix / "LICENSE"
    source_path = prefix / "backtrace.c"
    binary_path = PurePosixPath("tvm_ffi/_ffi.cpython-311-x86_64-linux-gnu.so")
    license_text = (
        "Redistribution and use in source and binary forms are permitted.\n"
        "The name of the author may not be used to endorse.\n"
        "THIS SOFTWARE IS PROVIDED BY THE AUTHOR AS IS.\n"
    )

    class Distribution:
        metadata = {"Name": "apache-tvm-ffi"}
        version = "0.1.16"
        files = [license_path, source_path, binary_path]

        def __init__(self) -> None:
            for path, content in (
                (license_path, license_text.encode()),
                (source_path, b"/* libbacktrace source */\n"),
                (binary_path, b"native extension"),
            ):
                full_path = tmp_path / path
                full_path.parent.mkdir(parents=True, exist_ok=True)
                full_path.write_bytes(content)

        def locate_file(self, path: PurePosixPath) -> Path:
            return tmp_path / path

    components, errors = audit_bundled_components(
        [Distribution()], {"BSD-3-Clause"}, LicenseParser(), audit_archive_path
    )

    assert errors == []
    component = components[0]
    assert component["name"] == "libbacktrace"
    assert component["license_expression"] == "BSD-3-Clause"
    assert component["license_status"] == "SPDX match"
    assert component["license_files"][0]["path"] == license_path.as_posix()
    assert component["_license_material"] == [
        (
            audit_archive_path("apache-tvm-ffi", "0.1.16", license_path.as_posix()),
            license_text.encode(),
        )
    ]


@pytest.mark.parametrize(
    ("version", "license_path"),
    [
        ("2.4.6", PurePosixPath("numpy-2.4.6.dist-info/licenses/LICENSE.txt")),
        ("2.3.5", PurePosixPath("numpy-2.3.5.dist-info/LICENSE.txt")),
    ],
)
def test_numpy_bundled_runtime_licenses_are_not_hidden_by_bsd_parent_license(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    license_path: PurePosixPath,
) -> None:
    """Current and legacy NumPy inventory paths keep bundled runtime terms visible."""
    audit_bundled_components = import_component_audit(monkeypatch)
    package_version = version

    binaries = [
        PurePosixPath("numpy.libs/libscipy_openblas64_.so"),
        PurePosixPath("numpy.libs/libgfortran-abc.so.5"),
        PurePosixPath("numpy.libs/libquadmath-abc.so.0"),
    ]
    license_text = "\n".join(
        [
            "Name: OpenBLAS",
            "Files: numpy.libs/libscipy_openblas*.so",
            "License: BSD-3-Clause",
            "Name: LAPACK",
            "Files: numpy.libs/libscipy_openblas*.so",
            "License: BSD-3-Clause-Open-MPI",
            "Name: GCC runtime library",
            "Files: numpy.libs/libgfortran*.so",
            "License: GPL-3.0-or-later WITH GCC-exception-3.1",
            "Name: libquadmath",
            "Files: numpy.libs/libquadmath*.so",
            "License: LGPL-2.1-or-later",
        ]
    )

    class Distribution:
        metadata = {"Name": "numpy"}
        version = package_version
        files = [license_path, *binaries]

        def __init__(self) -> None:
            for path, content in (
                (license_path, license_text.encode()),
                *((path, b"native library") for path in binaries),
            ):
                full_path = tmp_path / path
                full_path.parent.mkdir(parents=True, exist_ok=True)
                full_path.write_bytes(content)

        def locate_file(self, path: PurePosixPath) -> Path:
            return tmp_path / path

    components, errors = audit_bundled_components(
        [Distribution()],
        {"BSD-3-Clause", "BSD-3-Clause-Open-MPI"},
        LicenseParser(),
        audit_archive_path,
    )
    by_name = {component["name"]: component for component in components}

    assert by_name["OpenBLAS"]["license_status"] == "SPDX match"
    assert by_name["LAPACK"]["license_status"] == "SPDX match"
    assert by_name["GCC runtime library"]["license_status"] == "SPDX mismatch"
    assert by_name["libquadmath"]["license_status"] == "SPDX mismatch"
    assert {error[0] for error in errors} == {
        "component:numpy/GCC runtime library",
        "component:numpy/libquadmath",
    }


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

    module = sys.modules["audit_python_bundle_components_test"]
    distribution = Distribution()
    files = {item.as_posix(): item for item in distribution.files}
    monkeypatch.setattr(
        module,
        "OPENCV_THIRD_PARTY_NOTICE_SHA256",
        hashlib.sha256((tmp_path / inventory_path).read_bytes()).hexdigest(),
    )
    expected_fingerprints = {
        ("opencv-python", "5.1.0.95", "FFmpeg"): module._binary_fingerprint(
            distribution,
            files,
            [path.as_posix() for path in binary_paths if "libavcodec" in path.name],
        ),
        ("opencv-python", "5.1.0.95", "libvpx"): module._binary_fingerprint(
            distribution,
            files,
            [path.as_posix() for path in binary_paths if "libvpx" in path.name],
        ),
        ("opencv-python", "5.1.0.95", "Qt 5"): module._binary_fingerprint(
            distribution,
            files,
            [path.as_posix() for path in binary_paths if "libQt5" in path.name],
        ),
    }
    monkeypatch.setattr(module, "OPENCV_BINARY_FINGERPRINTS", expected_fingerprints)

    components, errors = audit_bundled_components(
        [distribution],
        {"BSD-3-Clause", "MIT", "MPL-2.0"},
        LicenseParser(),
        audit_archive_path,
    )
    by_name = {component["name"]: component for component in components}

    assert by_name["FFmpeg"]["license_expression"] == "LGPL-2.1-only"
    assert by_name["FFmpeg"]["license_status"] == "SPDX mismatch"
    assert by_name["FFmpeg"]["source_material_status"] == (
        "Required for on-prem distribution; not evaluated by this CI report"
    )
    assert by_name["Qt 5"]["license_expression"] == "LGPL-3.0-only"
    assert by_name["Qt 5"]["license_status"] == "SPDX mismatch"
    assert by_name["Qt 5"]["source_material_status"] == (
        "Required for on-prem distribution; not evaluated by this CI report"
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

    (tmp_path / binary_paths[1]).write_text("mutated native binary")
    mutated_components, mutated_errors = audit_bundled_components(
        [distribution],
        {"BSD-3-Clause", "MIT", "MPL-2.0"},
        LicenseParser(),
        audit_archive_path,
    )
    mutated_vpx = next(item for item in mutated_components if item["name"] == "libvpx")
    assert mutated_vpx["license_status"] == "Unresolved"
    assert any(error[0] == "component:opencv-python/libvpx" for error in mutated_errors)


def test_onnxruntime_mpl_notice_identifies_on_prem_source_obligation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit identifies MPL obligations without claiming release clearance."""
    audit_bundled_components = import_component_audit(monkeypatch)

    notice_path = PurePosixPath("onnxruntime/ThirdPartyNotices.txt")
    binary_path = PurePosixPath("onnxruntime/capi/libonnxruntime_providers_shared.so")

    class Distribution:
        metadata = {"Name": "onnxruntime"}
        version = "1.32.0"
        files = [notice_path, binary_path]

        def __init__(self) -> None:
            for path, content in (
                (
                    notice_path,
                    "\n".join(
                        (
                            "Eigen",
                            "MPL v2.0",
                            "Mozilla Public License Version 2.0",
                            "1. Definitions",
                            "Exhibit A - Source Code Form License Notice",
                            'Exhibit B - "Incompatible With Secondary Licenses" Notice',
                        )
                    ),
                ),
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
    assert components[0]["license_status"] == "SPDX match"
    assert components[0]["license_material_status"] == "Present"
    assert components[0]["source_material_status"] == (
        "Required for on-prem distribution; not evaluated by this CI report"
    )
    assert errors == []
