"""Validate Python license metadata parsers, evidence, and PyPI response caching."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import pytest

pytestmark = pytest.mark.cpu


@pytest.fixture
def metadata(monkeypatch: pytest.MonkeyPatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import audit_python_license_metadata

    return audit_python_license_metadata


@pytest.fixture
def sdist_metadata(monkeypatch: pytest.MonkeyPatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import prepare_python_license_metadata_wheels

    return prepare_python_license_metadata_wheels


def wheel_bytes(path: str = "package.dist-info/LICENSE", text: bytes = b"license\n") -> bytes:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as wheel:
        wheel.writestr(path, text)
    return archive.getvalue()


def sdist_bytes() -> bytes:
    archive = io.BytesIO()
    pkg_info = (
        b"Metadata-Version: 2.4\nName: example-source\nVersion: 1.0\n"
        b"Requires-Dist: dependency>=2\nLicense-File: LICENSE\n\n"
    )
    with tarfile.open(fileobj=archive, mode="w:gz") as source:
        for name, content in (
            ("example_source-1.0/PKG-INFO", pkg_info),
            ("example_source-1.0/example_source.egg-info/PKG-INFO", pkg_info),
            ("example_source-1.0/LICENSE", b"example license\n"),
        ):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            source.addfile(member, io.BytesIO(content))
    return archive.getvalue()


def evidence(archive: bytes, **overrides: str) -> dict[str, str]:
    return {
        "evidence-url": "https://example.test/package.whl",
        "evidence-file": "package.dist-info/LICENSE",
        "evidence-sha256": hashlib.sha256(b"license\n").hexdigest(),
        "artifact-url": "https://example.test/package.whl",
        "artifact-sha256": hashlib.sha256(archive).hexdigest(),
        **overrides,
    }


def test_production_spdx_parser_requires_all_and_terms_and_accepts_allowed_or_choice(
    metadata,
) -> None:
    licensing = metadata.spdx_licensing({"MIT"})

    assert not metadata.expression_is_allowed(
        licensing.parse("MIT AND GPL-3.0-only", validate=True), {"MIT"}
    )
    assert metadata.expression_is_allowed(
        licensing.parse("MIT OR GPL-3.0-only", validate=True), {"MIT"}
    )


def test_pypi_json_cache_uses_exact_endpoint_across_profile_processes(
    metadata, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setenv("PYTHON_LICENSE_METADATA_CACHE", str(tmp_path / "pypi.sqlite"))

    def download(endpoint: str) -> str:
        calls.append(endpoint)
        return json.dumps({"endpoint": endpoint})

    monkeypatch.setattr(metadata, "_download_pypi_json", download)
    first = "https://pypi.org/pypi/example/1.0/json"
    second = "https://pypi.org/pypi/example/2.0/json"

    assert metadata._pypi_json(first) == {"endpoint": first}
    assert metadata._pypi_json(first) == {"endpoint": first}
    assert metadata._pypi_json(second) == {"endpoint": second}
    assert calls == [first, second]


def test_metadata_only_sdist_wheel_preserves_metadata_and_verified_license(
    sdist_metadata, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive = sdist_bytes()
    artifact_url = "https://example.test/example_source-1.0.tar.gz"
    evidence_sha256 = hashlib.sha256(b"example license\n").hexdigest()
    clarification = {
        ("example-source", "1.0"): {
            "name": "example-source",
            "version": "1.0",
            "metadata-only-sdist": True,
            "artifact-url": artifact_url,
            "artifact-sha256": hashlib.sha256(archive).hexdigest(),
            "evidence-file": "example_source-1.0/LICENSE",
            "evidence-sha256": evidence_sha256,
        }
    }
    monkeypatch.setattr(sdist_metadata, "load_clarifications", lambda: clarification)
    monkeypatch.setattr(
        sdist_metadata.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(archive),
    )

    wheel_path = sdist_metadata.prepare_one("example-source", tmp_path / "wheelhouse")

    with zipfile.ZipFile(wheel_path) as wheel:
        metadata_path = next(name for name in wheel.namelist() if name.endswith("/METADATA"))
        wheel_metadata = wheel.read(metadata_path)
        assert b"Requires-Dist: dependency>=2" in wheel_metadata
        assert (
            f"X-Furiosa-License-Source-SHA256: {hashlib.sha256(archive).hexdigest()}".encode()
            in wheel_metadata
        )
        license_path = next(name for name in wheel.namelist() if name.endswith("/licenses/LICENSE"))
        assert wheel.read(license_path) == b"example license\n"
        assert any(name.endswith("/RECORD") for name in wheel.namelist())


def test_metadata_only_sdist_rejects_changed_archive_digest(
    sdist_metadata, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive = sdist_bytes()
    monkeypatch.setattr(
        sdist_metadata,
        "load_clarifications",
        lambda: {
            ("example-source", "1.0"): {
                "metadata-only-sdist": True,
                "artifact-url": "https://example.test/example_source-1.0.tar.gz",
                "artifact-sha256": "0" * 64,
                "evidence-file": "example_source-1.0/LICENSE",
            }
        },
    )
    monkeypatch.setattr(
        sdist_metadata.urllib.request,
        "urlopen",
        lambda url, timeout: io.BytesIO(archive),
    )

    with pytest.raises(ValueError, match="source artifact digest changed"):
        sdist_metadata.prepare_one("example-source", tmp_path)


@pytest.mark.parametrize(
    ("archive_path", "archive_text", "overrides", "message"),
    [
        (
            "package.dist-info/LICENSE",
            b"license\n",
            {"artifact-sha256": "0" * 64},
            "source artifact digest changed",
        ),
        (
            "elsewhere/LICENSE",
            b"license\n",
            {},
            "missing from",
        ),
        (
            "package.dist-info/LICENSE",
            b"license\n",
            {"evidence-file": "../outside/LICENSE"},
            "unsafe archive license evidence path",
        ),
        (
            "package.dist-info/LICENSE",
            b"changed\n",
            {},
            "license evidence digest changed",
        ),
    ],
)
def test_verified_source_evidence_rejects_changed_or_unsafe_archive_evidence(
    metadata,
    monkeypatch: pytest.MonkeyPatch,
    archive_path: str,
    archive_text: bytes,
    overrides: dict[str, str],
    message: str,
) -> None:
    archive = wheel_bytes(archive_path, archive_text)
    monkeypatch.setattr(
        metadata.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(archive)
    )
    clarification = evidence(archive, **overrides)

    with pytest.raises(ValueError, match=message):
        metadata.verified_license_evidence(clarification)


@pytest.mark.parametrize(
    "bad_toml",
    [
        """[[clarification]]
name = "pkg"
version = "1.0"
expression = "MIT"
evidence-url = "https://example.test/LICENSE"
evidence-sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
additional_license_evidence = ["not a table"]
""",
        """[[clarification]]
name = "pkg"
version = "1.0"
expression = "MIT"
evidence-url = "https://example.test/LICENSE"
evidence-sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
[[clarification.additional_license_evidence]]
name = "source"
expression = "MIT"
applies-to = "file"
evidence-url = "https://example.test/LICENSE"
evidence-sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
unexpected = "misspelled field"
""",
    ],
)
def test_clarification_loader_rejects_malformed_nested_shapes(
    metadata, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_toml: str
) -> None:
    (tmp_path / "python-license-clarifications.toml").write_text(bad_toml)
    monkeypatch.setattr(metadata, "ROOT", tmp_path)

    with pytest.raises(ValueError, match="additional evidence|unknown fields"):
        metadata.load_clarifications()


@pytest.mark.parametrize("license_file", [True, False])
def test_synthetic_npm_manifest_license_and_stale_omission_hash(
    metadata, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, license_file: bool
) -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import audit_python_embedded_npm
    import audit_python_environment

    payload = "nodejs_wheel/lib/node_modules/npm"
    npm_root = f"{payload}/node_modules/example"
    npm_manifest = f"{payload}/package.json"
    component_manifest = f"{npm_root}/package.json"
    license_path = f"{npm_root}/LICENSE"
    component_bytes = json.dumps({"name": "example", "version": "1.0.0", "license": "MIT"}).encode()
    config = [
        'distribution = "nodejs-wheel-binaries"',
        'distribution-version = "24.19.0"',
        'npm-version = "11.17.0"',
        f'payload = "{payload}"',
        "development-only = true",
    ]
    if not license_file:
        stale_hash = "0" * 64
        config.extend(
            [
                "",
                "[[missing-license-files]]",
                'name = "example"',
                'version = "1.0.0"',
                f'manifest = "{component_manifest}"',
                f'manifest-sha256 = "{stale_hash}"',
            ]
        )
    (tmp_path / "nodejs-npm-license-exceptions.toml").write_text("\n".join(config) + "\n")
    monkeypatch.setattr(metadata, "ROOT", tmp_path)

    paths = [
        PurePosixPath(npm_manifest),
        PurePosixPath(f"{payload}/LICENSE"),
        PurePosixPath(component_manifest),
    ]
    if license_file:
        paths.append(PurePosixPath(license_path))

    class Distribution:
        metadata = {"Name": "nodejs-wheel-binaries"}
        version = "24.19.0"
        files = paths

        def __init__(self) -> None:
            (tmp_path / npm_manifest).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / npm_manifest).write_text(
                json.dumps({"name": "npm", "version": "11.17.0", "license": "MIT"})
            )
            (tmp_path / f"{payload}/LICENSE").write_text("npm MIT license\n")
            (tmp_path / component_manifest).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / component_manifest).write_bytes(component_bytes)
            if license_file:
                (tmp_path / license_path).write_text("example MIT license\n")

        def locate_file(self, path) -> Path:
            if str(path) == "":
                return tmp_path
            return tmp_path / Path(str(path))

    components, errors = audit_python_embedded_npm.audit_npm_payload(
        [Distribution()],
        {"MIT"},
        metadata.spdx_licensing({"MIT"}),
        "development",
        audit_python_environment.archive_path,
        audit_python_environment.requires_license_material,
        audit_python_environment.is_license_material_name,
    )
    example = next(item for item in components if item["name"] == "example")
    if license_file:
        assert example["license_status"] == "SPDX match"
        assert example["license_files"]
        assert not any(error[0] == "npm:example" for error in errors)
    else:
        assert example["license_status"] == "Unresolved"
        assert any(
            "stale or changed missing-license-file exception" in error[3] for error in errors
        )
