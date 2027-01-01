#!/usr/bin/env python3
"""Audit Python wheel notices, framework profiles, and generated license artifacts."""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import importlib.metadata
import json
import re
import tomllib
import zipfile
from collections import Counter
from enum import Enum, auto
from pathlib import Path, PurePosixPath

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
WHEEL_LICENSE_FILES = {
    "furiosa_opt_models": (
        ROOT / "crates/furiosa-opt-python",
        {"LICENSE", "NOTICE", "THIRD-PARTY-LICENSES.md"},
    ),
    "furiosa_opt_vllm": (ROOT / "integrations/furiosa-opt-vllm", {"LICENSE", "NOTICE"}),
    "furiosa_opt_sglang": (ROOT / "integrations/furiosa-opt-sglang", {"LICENSE", "NOTICE"}),
}
TORCH_LICENSE_EXPRESSION = (
    "Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND "
    "BSD-3-Clause AND BSL-1.0 AND MIT"
)
SLEEF_BSL_SHA256 = "c9bff75738922193e67fa726fa225535870d2aa1059f91452c411736284ad566"
TORCH_VERSIONS = {"vllm": "2.13.0", "sglang": "2.14.1"}
TORCHVISION_VERSIONS = {"sglang": "0.29.2"}


class InstallProfile(Enum):
    FRAMEWORK_TEST = auto()
    PRODUCT_RUNTIME = auto()


def manifests() -> dict[str, dict]:
    result = {}
    for framework in ("vllm", "sglang"):
        path = ROOT / f"integrations/furiosa-opt-{framework}/pyproject.toml"
        result[framework] = tomllib.loads(path.read_text())
    return result


def requirements(metadata: email.message.Message) -> list[Requirement]:
    return [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]


def is_vendor_runtime(name: str) -> bool:
    name = canonicalize_name(name)
    return name == "intel-openmp" or name.startswith(("nvidia-", "cuda-"))


def check_wheel_licenses(products: Path) -> None:
    """Require source and built wheels to preserve the repository license notices."""
    root_notice = (ROOT / "NOTICE").read_bytes()
    for package, (source_dir, required) in WHEEL_LICENSE_FILES.items():
        package_notice = (source_dir / "NOTICE").read_bytes()
        if package_notice != root_notice:
            raise SystemExit(f"{source_dir / 'NOTICE'} differs from repository-root NOTICE")

        wheels = sorted(products.glob(f"{package}-*.whl"))
        if len(wheels) != 1:
            raise SystemExit(f"expected one {package} wheel in {products}, found {len(wheels)}")

        with zipfile.ZipFile(wheels[0]) as wheel:
            names = wheel.namelist()
            notice_files = {
                Path(name).name: name for name in names if ".dist-info/licenses/" in name
            }
            missing = required - notice_files.keys()
            if missing:
                raise SystemExit(
                    f"{wheels[0]} is missing dist-info/licenses files: {sorted(missing)}"
                )

            for name in required:
                packaged = wheel.read(notice_files[name])
                expected = root_notice if name == "NOTICE" else (source_dir / name).read_bytes()
                if packaged != expected:
                    raise SystemExit(f"{wheels[0]} contains a stale or modified {name}")

            if package == "furiosa_opt_models":
                third_party = wheel.read(notice_files["THIRD-PARTY-LICENSES.md"]).decode("utf-8")
                for expected in (
                    "generational-arena 0.2.9",
                    "https://crates.io/crates/generational-arena/0.2.9",
                    "MPL-2.0",
                    "Mozilla Public License 2.0",
                ):
                    if expected not in third_party:
                        raise SystemExit(
                            f"{wheels[0]} third-party inventory is missing {expected!r}"
                        )

        print(f"{wheels[0]} contains {', '.join(sorted(required))}")


def check_wheels(products: Path) -> None:
    for framework, manifest in manifests().items():
        project = manifest["project"]
        profile = manifest["tool"]["furiosa-opt"]["framework"]
        if profile["name"] != framework:
            raise SystemExit(f"{project['name']} names the wrong framework in pyproject.toml")

        package = canonicalize_name(project["name"]).replace("-", "_")
        wheel_files = sorted(products.glob(f"{package}-*.whl"))
        if len(wheel_files) != 1:
            raise SystemExit(
                f"expected one {project['name']} wheel in {products}, found {len(wheel_files)}"
            )

        with zipfile.ZipFile(wheel_files[0]) as wheel:
            metadata_files = [
                name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")
            ]
            if len(metadata_files) != 1:
                raise SystemExit(f"{wheel_files[0]} has {len(metadata_files)} METADATA files")
            metadata = email.parser.BytesParser().parsebytes(wheel.read(metadata_files[0]))

        declared = requirements(metadata)
        names = {canonicalize_name(item.name): item for item in declared}
        if framework in names:
            raise SystemExit(
                f"{wheel_files[0]} must not depend on stock {framework}; install the "
                f"{profile['profile']} profile before the plugin"
            )
        vendor_dependencies = sorted(item.name for item in declared if is_vendor_runtime(item.name))
        if vendor_dependencies:
            raise SystemExit(f"{wheel_files[0]} declares vendor runtimes: {vendor_dependencies}")

        expected_torch = TORCH_VERSIONS[framework]
        torch = names.get("torch")
        if torch is None or str(torch.specifier) != f"=={expected_torch}":
            raise SystemExit(
                f"{wheel_files[0]} must require torch=={expected_torch} for host operations"
            )
        if framework == "sglang":
            compressed = names.get("compressed-tensors")
            if compressed is None or str(compressed.specifier) != "==0.18.0":
                raise SystemExit(f"{wheel_files[0]} must require compressed-tensors==0.18.0")
            torchvision = names.get("torchvision")
            expected_torchvision = TORCHVISION_VERSIONS[framework]
            if torchvision is None or str(torchvision.specifier) != f"=={expected_torchvision}":
                raise SystemExit(
                    f"{wheel_files[0]} must require torchvision=={expected_torchvision}"
                )
            xgrammar = names.get("xgrammar")
            if (
                xgrammar is None
                or str(xgrammar.specifier) != "==0.2.7"
                or xgrammar.marker is not None
            ):
                raise SystemExit(f"{wheel_files[0]} must require xgrammar==0.2.7 by default")
        print(f"{wheel_files[0]} leaves {framework} to the documented {profile['profile']} profile")


def check_environment(framework: str, profile: InstallProfile) -> None:
    product_profile = profile is InstallProfile.PRODUCT_RUNTIME
    project_data = manifests()
    if framework not in project_data:
        raise SystemExit(f"unsupported framework environment: {framework}")
    installed = {
        canonicalize_name(distribution.metadata["Name"]): distribution
        for distribution in importlib.metadata.distributions()
        if distribution.metadata.get("Name")
    }
    forbidden = sorted(name for name in installed if is_vendor_runtime(name))
    if forbidden:
        scope = "plugin runtime profile" if product_profile else "framework test environment"
        raise SystemExit(f"{scope} contains vendor runtimes: {forbidden}")

    torch = installed.get("torch")
    if torch is None:
        raise SystemExit("profile has no PyTorch installation")
    torch_version = Version(torch.version)
    expected_torch = TORCH_VERSIONS[framework]
    if torch_version.public != expected_torch or torch_version.local != "cpu":
        raise SystemExit(f"expected CPU PyTorch {expected_torch}+cpu, found {torch.version}")
    if torch.metadata.get("License-Expression") != TORCH_LICENSE_EXPRESSION:
        raise SystemExit(
            "CPU PyTorch license expression changed; review it against deny.toml before updating"
        )
    sleef_license = next(
        (
            path.locate()
            for path in torch.files or ()
            if str(path).endswith(".dist-info/licenses/third_party/sleef/LICENSE.txt")
        ),
        None,
    )
    if sleef_license is None or not sleef_license.is_file():
        raise SystemExit("CPU PyTorch wheel is missing its SLEEF license file")
    if hashlib.sha256(sleef_license.read_bytes()).hexdigest() != SLEEF_BSL_SHA256:
        raise SystemExit("CPU PyTorch SLEEF license differs from the reviewed BSL-1.0 text")

    config = project_data[framework]["tool"]["furiosa-opt"]["framework"]
    if not product_profile:
        distribution = installed.get(framework)
        if distribution is None or distribution.version != config["version"]:
            found = None if distribution is None else distribution.version
            raise SystemExit(
                f"expected {framework} {config['version']} from its {config['profile']} profile; "
                f"found {found}"
            )
    xgrammar = installed.get("xgrammar")
    if framework == "sglang" and (xgrammar is None or xgrammar.version != "0.2.7"):
        raise SystemExit("SGLang plugin environment must include xgrammar==0.2.7")
    torchvision = installed.get("torchvision")
    if framework == "sglang" and (
        torchvision is None
        or Version(torchvision.version).public != TORCHVISION_VERSIONS[framework]
        or Version(torchvision.version).local != "cpu"
    ):
        found = None if torchvision is None else torchvision.version
        raise SystemExit(
            "SGLang plugin environment must use CPU "
            f"torchvision=={TORCHVISION_VERSIONS[framework]}; found {found}"
        )
    plugin_name = canonicalize_name(project_data[framework]["project"]["name"])
    if plugin_name not in installed:
        raise SystemExit(f"{plugin_name} is missing in the {framework} profile")
    if product_profile:
        print(f"{framework} plugin runtime profile uses CPU PyTorch and no vendor runtime")
    else:
        print(f"{framework} integration profile uses CPU PyTorch and no vendor runtime")


def verify_license_artifacts(directory: Path, profile: str, expected_scope: str) -> None:
    """Verify artifacts and translate malformed JSON/ZIP shapes into actionable errors."""
    try:
        _verify_license_artifacts(directory, profile, expected_scope)
    except SystemExit:
        raise
    except (KeyError, TypeError, AttributeError, OSError, zipfile.BadZipFile) as error:
        raise SystemExit(
            f"dependency report {directory / 'dependencies.json'} or notices archive "
            f"{directory / 'THIRD-PARTY-NOTICES.zip'} validation failed: {error}"
        ) from error


def _verify_license_artifacts(directory: Path, profile: str, expected_scope: str) -> None:
    """Verify a resolved Python dependency report and its notices archive."""
    report_path = directory / "dependencies.json"
    notices_path = directory / "THIRD-PARTY-NOTICES.zip"
    if not report_path.is_file() or report_path.stat().st_size == 0:
        raise SystemExit(f"missing or empty dependency report: {report_path}")
    if not notices_path.is_file() or notices_path.stat().st_size == 0:
        raise SystemExit(f"missing or empty notices archive: {notices_path}")

    try:
        report = json.loads(report_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SystemExit(f"dependency report JSON is invalid at {report_path}: {error}") from error
    if not isinstance(report, dict):
        raise SystemExit(f"dependency report must be a JSON object: {report_path}")
    if (
        report.get("profile") != profile
        or report.get("scope") != expected_scope
        or not report.get("packages")
    ):
        raise SystemExit(f"incomplete dependency report for {profile}")
    if "-cpython-" not in profile or not profile.endswith("-linux-x86_64"):
        raise SystemExit(f"invalid license matrix profile identity: {profile}")
    expected_python = profile.split("-cpython-", 1)[1].removesuffix("-linux-x86_64")
    if report.get("python_version") != expected_python:
        raise SystemExit("dependency report Python version does not match matrix profile")
    if report.get("platform") != {"system": "Linux", "machine": "x86_64"}:
        raise SystemExit("dependency report platform does not match Linux x86_64 profile")
    archive = report.get("notices_archive", {})
    if archive.get("size_bytes") != notices_path.stat().st_size:
        raise SystemExit("notices archive size does not match dependency report")
    if archive.get("sha256") != hashlib.sha256(notices_path.read_bytes()).hexdigest():
        raise SystemExit("notices archive checksum does not match dependency report")

    try:
        notices = zipfile.ZipFile(notices_path)
    except (OSError, zipfile.BadZipFile) as error:
        raise SystemExit(f"notices archive cannot be opened at {notices_path}: {error}") from error

    with notices:
        if notices.testzip() is not None:
            raise SystemExit(f"notices archive has a corrupt member: {notices_path}")
        try:
            manifest_bytes = notices.read("manifest.json")
        except KeyError as error:
            raise SystemExit(f"notices archive is missing manifest.json: {notices_path}") from error
        try:
            manifest = json.loads(manifest_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SystemExit(f"notices archive manifest JSON is invalid: {error}") from error
        if not isinstance(manifest, dict):
            raise SystemExit("notices archive manifest must be a JSON object")
        if manifest.get("profile") != profile or manifest.get("scope") != expected_scope:
            raise SystemExit("notices archive profile or scope does not match dependency report")
        if report.get("embedded_components") != manifest.get("embedded_components"):
            raise SystemExit(
                "dependency report and notices archive embedded component inventories differ"
            )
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

        license_fields = (
            "license_expression",
            "license_status",
            "distribution_obligation_status",
        )
        report_license_rows = Counter(
            (
                package["name"],
                package["version"],
                *(json.dumps(package[field], sort_keys=True) for field in license_fields),
            )
            for package in report["packages"]
        )
        manifest_license_rows = Counter(
            (
                package["name"],
                package["version"],
                *(json.dumps(package[field], sort_keys=True) for field in license_fields),
            )
            for package in manifest["packages"]
        )
        if report_license_rows != manifest_license_rows:
            raise SystemExit(
                "dependency report and notices archive package license terms, statuses, or "
                "obligations differ"
            )
        report_evidence = Counter(
            (
                package["name"],
                package["version"],
                json.dumps(package.get("source_reviewed_license_evidence"), sort_keys=True),
                json.dumps(package.get("additional_license_evidence", []), sort_keys=True),
                json.dumps(package.get("source_provenance"), sort_keys=True),
            )
            for package in report["packages"]
        )
        manifest_evidence = Counter(
            (
                package["name"],
                package["version"],
                json.dumps(package.get("source_reviewed_license_evidence"), sort_keys=True),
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
                package_path = re.sub(r"[-_.]+", "-", package["name"]).lower()
                expected_prefix = f"licenses/{package_path}/{package['version']}/"
                validate_archive_path(bundle_path, "bundled license", expected_prefix)
                expected_members.add(bundle_path)
                verify_archived_license(notices, license_file, bundle_path, "bundled")

        for component in manifest["embedded_components"]:
            for license_file in component["license_files"]:
                bundle_path = license_file["bundle_path"]
                parent_distribution = component.get("parent_distribution")
                parent_version = component.get("parent_version")
                expected_prefix = None
                if parent_distribution and parent_version:
                    parent_name = re.sub(r"[-_.]+", "-", parent_distribution).lower()
                    expected_prefix = f"licenses/{parent_name}/{parent_version}/"
                validate_archive_path(
                    bundle_path, "embedded license", expected_prefix or "licenses/"
                )
                expected_members.add(bundle_path)
                verify_archived_license(notices, license_file, bundle_path, "embedded")

        validate_source_evidence(report["packages"], "packages")
        validate_source_evidence(manifest["packages"], "notices manifest packages")
        validate_source_evidence(report["embedded_components"], "embedded components")
        validate_source_evidence(manifest["embedded_components"], "notices manifest components")

        actual_members = notices.namelist()
        if len(actual_members) != len(set(actual_members)):
            raise SystemExit("notices archive contains duplicate members")
        if set(actual_members) != expected_members:
            raise SystemExit(f"notices archive has missing or unreferenced members: {notices_path}")


def verify_archived_license(notices, license_file: dict, bundle_path: str, phase: str) -> None:
    """Verify one license member with a contextual error for absent or changed files."""
    try:
        content = notices.read(bundle_path)
    except KeyError as error:
        raise SystemExit(
            f"notices archive is missing {phase} license member {bundle_path}"
        ) from error
    if not content.strip():
        raise SystemExit(f"empty {phase} license member {bundle_path}")
    if len(content) != license_file.get("size_bytes"):
        raise SystemExit(f"{phase} license size mismatch for {bundle_path}")
    actual_hash = hashlib.sha256(content).hexdigest()
    if actual_hash != license_file.get("sha256"):
        raise SystemExit(f"{phase} license checksum mismatch for {bundle_path}")


def validate_archive_path(bundle_path: str, phase: str, expected_prefix: str) -> None:
    """Require a canonical archive member under its owning distribution path."""
    parsed_path = PurePosixPath(bundle_path)
    if (
        "\\" in bundle_path
        or parsed_path.is_absolute()
        or ".." in parsed_path.parts
        or parsed_path.as_posix() != bundle_path
        or not bundle_path.startswith(expected_prefix)
    ):
        raise SystemExit(f"unsafe {phase} path: {bundle_path}")


def validate_source_evidence(records: list[dict], phase: str) -> None:
    """Bind cited source license hashes and archive paths to the retained license files."""
    for record in records:
        license_files = record.get("license_files", [])
        by_bundle_path = {item.get("bundle_path"): item for item in license_files}
        evidence_sets = (
            record.get("source_reviewed_license_evidence"),
            record.get("additional_license_evidence", []),
        )
        for evidence_set in evidence_sets:
            if evidence_set is None:
                continue
            evidence_items = evidence_set if isinstance(evidence_set, list) else [evidence_set]
            for evidence in evidence_items:
                if not isinstance(evidence, dict):
                    raise SystemExit(f"{phase} source license evidence must be an object")
                evidence_hash = evidence.get("evidence_sha256", evidence.get("sha256"))
                if not isinstance(evidence_hash, str) or not re.fullmatch(
                    r"[0-9a-f]{64}", evidence_hash
                ):
                    raise SystemExit(f"{phase} source license evidence has an invalid SHA-256")
                bundle_path = evidence.get("bundle_path")
                if bundle_path is not None:
                    validate_archive_path(bundle_path, "source evidence", "licenses/")
                    license_file = by_bundle_path.get(bundle_path)
                    if license_file is None or license_file.get("sha256") != evidence_hash:
                        raise SystemExit(
                            f"{phase} source evidence hash does not match retained file "
                            f"{bundle_path}"
                        )
                elif not any(item.get("sha256") == evidence_hash for item in license_files):
                    raise SystemExit(f"{phase} source evidence hash has no retained license file")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("products", nargs="?", type=Path)
    environments = parser.add_mutually_exclusive_group()
    environments.add_argument("--environment", choices=("vllm", "sglang"))
    environments.add_argument("--product-environment", choices=("vllm", "sglang"))
    parser.add_argument("--license-audit-dir", type=Path)
    parser.add_argument("--license-profile")
    parser.add_argument("--license-scope", choices=("development", "product"))
    args = parser.parse_args()
    modes = sum(
        value is not None
        for value in (
            args.products,
            args.environment,
            args.product_environment,
            args.license_audit_dir,
        )
    )
    if modes != 1:
        parser.error("provide exactly one wheel, environment, or license-audit profile")
    if args.products is not None:
        check_wheel_licenses(args.products)
        check_wheels(args.products)
    if args.environment is not None:
        check_environment(args.environment, InstallProfile.FRAMEWORK_TEST)
    if args.product_environment is not None:
        check_environment(args.product_environment, InstallProfile.PRODUCT_RUNTIME)
    if args.license_audit_dir is not None:
        if args.license_profile is None or args.license_scope is None:
            parser.error("license-audit mode requires --license-profile and --license-scope")
        verify_license_artifacts(args.license_audit_dir, args.license_profile, args.license_scope)
    elif args.license_profile is not None or args.license_scope is not None:
        parser.error("--license-profile and --license-scope require --license-audit-dir")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
