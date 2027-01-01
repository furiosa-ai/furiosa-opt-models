#!/usr/bin/env python3
"""Create metadata-only wheels from pinned sdists without running package build hooks."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import tarfile
import urllib.request
import zipfile
from email import policy
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

from audit_python_license_metadata import load_clarifications, normalized


def safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or path.is_absolute()
        or not path.parts
        or any(part in {"", ".", ".."} for part in path.parts)
        or path.as_posix() != name
    ):
        raise ValueError(f"unsafe source archive member: {name!r}")
    return path


def root_pkg_info(regular: list[tarfile.TarInfo]) -> tarfile.TarInfo:
    candidates = []
    for member in regular:
        path = safe_member(member.name)
        if len(path.parts) == 2 and path.name == "PKG-INFO":
            candidates.append(member)
    if len(candidates) != 1:
        raise ValueError(f"expected one root PKG-INFO in sdist, found {len(candidates)}")
    return candidates[0]


def source_members(archive_bytes: bytes) -> tuple[bytes, dict[str, bytes]]:
    """Read the sdist metadata and license files without extracting or building the project."""
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as archive:
        regular = [member for member in archive.getmembers() if member.isfile()]
        names = {safe_member(member.name).as_posix(): member for member in regular}
        pkg_info_member = root_pkg_info(regular)
        pkg_info_path = safe_member(pkg_info_member.name)
        root = pkg_info_path.parent
        pkg_info_stream = archive.extractfile(pkg_info_member)
        if pkg_info_stream is None:
            raise ValueError("sdist PKG-INFO member could not be read")
        pkg_info = pkg_info_stream.read()
        metadata = BytesParser(policy=policy.default).parsebytes(pkg_info)
        declared_licenses = metadata.get_all("License-File") or []
        license_files: dict[str, bytes] = {}
        for raw_name in declared_licenses:
            relative = safe_member(raw_name)
            source_name = (root / relative).as_posix()
            member = names.get(source_name)
            if member is None:
                raise ValueError(f"sdist license file {raw_name!r} is missing")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"sdist license file {raw_name!r} could not be read")
            license_files[relative.as_posix()] = stream.read()
        if not license_files:
            raise ValueError("sdist PKG-INFO declares no License-File entries")
        return pkg_info, license_files


def add_record(record: csv.writer, name: str, content: bytes) -> None:
    digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
    record.writerow((name, f"sha256={digest}", len(content)))


def write_metadata_wheel(
    output: Path,
    name: str,
    version: str,
    artifact_url: str,
    artifact_sha256: str,
    pkg_info: bytes,
    license_files: dict[str, bytes],
) -> Path:
    metadata = (
        pkg_info.rstrip(b"\r\n")
        + (
            "\nX-Furiosa-License-Source-Artifact: "
            f"{artifact_url}\nX-Furiosa-License-Source-SHA256: {artifact_sha256}\n"
            "X-Furiosa-License-Source-Only: true\n"
        ).encode()
    )
    distribution = normalized(name).replace("-", "_")
    safe_version = version.replace("-", "_").replace("+", "_")
    dist_info = f"{distribution}-{safe_version}.dist-info"
    wheel_members = {
        f"{dist_info}/METADATA": metadata,
        f"{dist_info}/WHEEL": (
            b"Wheel-Version: 1.0\n"
            b"Generator: furiosa-opt-license-audit\n"
            b"Root-Is-Purelib: true\n"
            b"Tag: py3-none-any\n"
        ),
    }
    for relative, content in license_files.items():
        wheel_members[f"{dist_info}/licenses/{relative}"] = content

    record_text = io.StringIO(newline="")
    record = csv.writer(record_text, lineterminator="\n")
    for member_name, content in wheel_members.items():
        add_record(record, member_name, content)
    record.writerow((f"{dist_info}/RECORD", "", ""))
    wheel_members[f"{dist_info}/RECORD"] = record_text.getvalue().encode()

    output.mkdir(parents=True, exist_ok=True)
    wheel_path = output / f"{distribution}-{safe_version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as wheel:
        for member_name, content in sorted(wheel_members.items()):
            wheel.writestr(member_name, content)
    return wheel_path


def prepare_one(name: str, output: Path) -> Path:
    clarifications = load_clarifications()
    candidates = [
        item
        for (package, _), item in clarifications.items()
        if package == normalized(name) and item.get("metadata-only-sdist")
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected one metadata-only sdist clarification for {name}")
    clarification = candidates[0]
    if not clarification.get("metadata-only-sdist"):
        raise ValueError(f"{name} is not declared as a metadata-only sdist")
    url = clarification["artifact-url"]
    with urllib.request.urlopen(url, timeout=30) as response:
        artifact = response.read()
    artifact_sha256 = hashlib.sha256(artifact).hexdigest()
    if artifact_sha256 != clarification["artifact-sha256"]:
        raise ValueError(f"source artifact digest changed: {url}")
    evidence_path = safe_member(clarification["evidence-file"])
    pkg_info, license_files = source_members(artifact)
    metadata = BytesParser(policy=policy.default).parsebytes(pkg_info)
    archive_name = PurePosixPath(url.split("?", maxsplit=1)[0]).name
    with tarfile.open(fileobj=io.BytesIO(artifact), mode="r:*") as source:
        pkg_info_member = root_pkg_info(
            [member for member in source.getmembers() if member.isfile()]
        )
        archive_root = safe_member(pkg_info_member.name).parent
        member_names = {item.name for item in source.getmembers() if item.isfile()}
        evidence_member = (
            evidence_path.as_posix()
            if evidence_path.as_posix() in member_names
            else (archive_root / evidence_path).as_posix()
        )
        member = next(
            (
                item
                for item in source.getmembers()
                if item.isfile() and item.name == evidence_member
            ),
            None,
        )
        if member is None:
            raise ValueError(f"source evidence file is missing: {clarification['evidence-file']}")
        stream = source.extractfile(member)
        if (
            stream is None
            or hashlib.sha256(stream.read()).hexdigest() != clarification["evidence-sha256"]
        ):
            raise ValueError(f"source license evidence digest changed: {url}")
    if normalized(metadata.get("Name", "")) != normalized(name):
        raise ValueError(f"sdist name changed: expected {name}, found {metadata.get('Name')!r}")
    version = str(metadata.get("Version", ""))
    if version != clarification["version"]:
        raise ValueError(
            f"sdist version changed: expected {clarification['version']}, found {version!r}"
        )
    wheel_path = write_metadata_wheel(
        output,
        name,
        version,
        url,
        artifact_sha256,
        pkg_info,
        license_files,
    )
    print(
        f"Prepared metadata-only {name}=={version} from {archive_name} "
        f"(SHA-256 {artifact_sha256}); no source build hook ran.",
        flush=True,
    )
    return wheel_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("packages", nargs="+")
    arguments = parser.parse_args()
    for name in sorted(set(arguments.packages)):
        prepare_one(name, arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
