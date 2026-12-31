#!/usr/bin/env python3
"""Verify a resolved Python dependency report and its third-party notices archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


def verify_artifacts(directory: Path, profile: str, expected_scope: str) -> None:
    report_path = directory / "dependencies.json"
    notices_path = directory / "THIRD-PARTY-NOTICES.zip"
    if not report_path.is_file() or report_path.stat().st_size == 0:
        raise SystemExit(f"missing or empty dependency report: {report_path}")
    if not notices_path.is_file() or notices_path.stat().st_size == 0:
        raise SystemExit(f"missing or empty notices archive: {notices_path}")

    report = json.loads(report_path.read_text())
    if (
        report.get("profile") != profile
        or report.get("scope") != expected_scope
        or not report.get("packages")
    ):
        raise SystemExit(f"incomplete dependency report for {profile}")
    expected_python = profile.split("-cpython-", 1)[1].split("-linux", 1)[0]
    if report.get("python_version") != expected_python:
        raise SystemExit("dependency report Python version does not match matrix profile")
    if report.get("platform") != {"system": "Linux", "machine": "x86_64"}:
        raise SystemExit("dependency report platform does not match Linux x86_64 profile")
    archive = report.get("notices_archive", {})
    if archive.get("size_bytes") != notices_path.stat().st_size:
        raise SystemExit("notices archive size does not match dependency report")
    if archive.get("sha256") != hashlib.sha256(notices_path.read_bytes()).hexdigest():
        raise SystemExit("notices archive checksum does not match dependency report")

    with zipfile.ZipFile(notices_path) as notices:
        if notices.testzip() is not None:
            raise SystemExit("notices archive contains a corrupt member")
        manifest = json.loads(notices.read("manifest.json"))
        if manifest.get("profile") != profile or manifest.get("scope") != expected_scope:
            raise SystemExit("notices archive profile or scope does not match dependency report")
        report_packages = Counter(
            (package["name"], package["version"]) for package in report["packages"]
        )
        notice_packages = Counter(
            (package["name"], package["version"]) for package in manifest["packages"]
        )
        if report_packages != notice_packages:
            raise SystemExit("notices archive package inventory is incomplete")
        report_notices = Counter(
            (
                package["name"],
                package["version"],
                json.dumps(package["license_files"], sort_keys=True),
            )
            for package in report["packages"]
        )
        manifest_notices = Counter(
            (
                package["name"],
                package["version"],
                json.dumps(package["license_files"], sort_keys=True),
            )
            for package in manifest["packages"]
        )
        if report_notices != manifest_notices:
            raise SystemExit("dependency report and notices archive file inventories differ")
        report_evidence = Counter(
            (
                package["name"],
                package["version"],
                json.dumps(package.get("additional_license_evidence", []), sort_keys=True),
                json.dumps(package.get("source_provenance"), sort_keys=True),
            )
            for package in report["packages"]
        )
        manifest_evidence = Counter(
            (
                package["name"],
                package["version"],
                json.dumps(package.get("additional_license_evidence", []), sort_keys=True),
                json.dumps(package.get("source_provenance"), sort_keys=True),
            )
            for package in manifest["packages"]
        )
        if report_evidence != manifest_evidence:
            raise SystemExit("dependency report and notices archive evidence differ")

        expected_members = {"manifest.json"}
        for package in manifest["packages"]:
            for license_file in package["license_files"]:
                bundle_path = license_file["bundle_path"]
                parsed_path = PurePosixPath(bundle_path)
                package_path = re.sub(r"[-_.]+", "-", package["name"]).lower()
                expected_prefix = f"licenses/{package_path}/{package['version']}/"
                if (
                    parsed_path.is_absolute()
                    or ".." in parsed_path.parts
                    or not bundle_path.startswith(expected_prefix)
                    or parsed_path.as_posix() != bundle_path
                ):
                    raise SystemExit(f"unsafe bundled license path: {bundle_path}")
                expected_members.add(bundle_path)
                content = notices.read(bundle_path)
                if not content.strip():
                    raise SystemExit(f"empty bundled license: {bundle_path}")
                if len(content) != license_file["size_bytes"]:
                    raise SystemExit(f"license size mismatch: {bundle_path}")
                if hashlib.sha256(content).hexdigest() != license_file["sha256"]:
                    raise SystemExit(f"license checksum mismatch: {bundle_path}")

        for component in manifest["embedded_components"]:
            for license_file in component["license_files"]:
                bundle_path = license_file["bundle_path"]
                parsed_path = PurePosixPath(bundle_path)
                parent_distribution = component.get("parent_distribution")
                parent_version = component.get("parent_version")
                expected_prefix = None
                if parent_distribution and parent_version:
                    parent_name = re.sub(r"[-_.]+", "-", parent_distribution).lower()
                    expected_prefix = f"licenses/{parent_name}/{parent_version}/"
                if (
                    parsed_path.is_absolute()
                    or ".." in parsed_path.parts
                    or not bundle_path.startswith("licenses/")
                    or parsed_path.as_posix() != bundle_path
                    or (expected_prefix is not None and not bundle_path.startswith(expected_prefix))
                ):
                    raise SystemExit(f"unsafe embedded license path: {bundle_path}")
                expected_members.add(bundle_path)
                content = notices.read(bundle_path)
                if not content.strip():
                    raise SystemExit(f"empty embedded license: {bundle_path}")
                if len(content) != license_file["size_bytes"]:
                    raise SystemExit(f"embedded license size mismatch: {bundle_path}")
                if hashlib.sha256(content).hexdigest() != license_file["sha256"]:
                    raise SystemExit(f"embedded license checksum mismatch: {bundle_path}")

        actual_members = notices.namelist()
        if len(actual_members) != len(set(actual_members)):
            raise SystemExit("notices archive contains duplicate members")
        if set(actual_members) != expected_members:
            raise SystemExit("notices archive contains missing or unreferenced members")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing the report and archive")
    parser.add_argument("profile", help="expected profile label")
    parser.add_argument("scope", choices=("development", "product"), help="expected audit scope")
    args = parser.parse_args()
    verify_artifacts(args.directory, args.profile, args.scope)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
