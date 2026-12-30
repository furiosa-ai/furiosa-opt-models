#!/usr/bin/env python3
"""Check plugin wheel metadata and the separately installed CPU framework profile."""

from __future__ import annotations

import argparse
import email.parser
import hashlib
import importlib.metadata
import tomllib
import zipfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
TORCH_LICENSE_EXPRESSION = (
    "Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND "
    "BSD-3-Clause AND BSL-1.0 AND MIT"
)
SLEEF_BSL_SHA256 = "c9bff75738922193e67fa726fa225535870d2aa1059f91452c411736284ad566"
TORCH_VERSIONS = {"vllm": "2.13.0", "sglang": "2.14.1"}
TORCHVISION_VERSIONS = {"sglang": "0.29.2"}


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


def check_environment(framework: str, *, product_profile: bool) -> None:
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("products", nargs="?", type=Path)
    environments = parser.add_mutually_exclusive_group()
    environments.add_argument("--environment", choices=("vllm", "sglang"))
    environments.add_argument("--product-environment", choices=("vllm", "sglang"))
    args = parser.parse_args()
    if args.products is not None:
        check_wheels(args.products)
    if args.environment is not None:
        check_environment(args.environment, product_profile=False)
    if args.product_environment is not None:
        check_environment(args.product_environment, product_profile=True)
    if args.products is None and args.environment is None and args.product_environment is None:
        parser.error("provide a wheel directory or an environment profile")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
