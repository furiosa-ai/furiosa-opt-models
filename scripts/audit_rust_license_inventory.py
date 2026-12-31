#!/usr/bin/env python3
"""Generate or verify the Rust third-party license inventory and package notices."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

COPYRIGHT_LINE = re.compile(r"^\s*Copyright(?:\s|$)")
CARGO_ABOUT_FILE_SHA256 = {
    ("dma-heap@0.4.1", "LICENSE"): (
        "e8a7d9965899acdb689b6302eb703f2c85dcb5f052587eff113e4c989860cf8d"
    ),
}


def cargo_about_config(policy_path: Path) -> str:
    """Generate cargo-about's required config from deny.toml's single license policy."""
    policy = tomllib.loads(policy_path.read_text())["licenses"]
    accepted = set(policy["allow"])
    for exception in policy.get("exceptions", []):
        accepted.update(exception["allow"])

    lines = ["accepted = ["]
    lines.extend(f"    {json.dumps(license_id)}," for license_id in sorted(accepted))
    lines.extend(["]", "ignore-dev-dependencies = true"])

    for clarification in policy.get("clarify", []):
        crate = clarification["crate"]
        name = crate.split("@", 1)[0]
        lines.extend(
            ["", f"[{name}.clarify]", f"license = {json.dumps(clarification['expression'])}"]
        )
        for license_file in clarification.get("license-files", []):
            key = crate, license_file["path"]
            checksum = CARGO_ABOUT_FILE_SHA256.get(key)
            if checksum is None:
                raise ValueError(f"missing cargo-about checksum for {crate}:{license_file['path']}")
            lines.extend(
                [
                    "",
                    f"[[{name}.clarify.files]]",
                    f"path = {json.dumps(license_file['path'])}",
                    f"checksum = {json.dumps(checksum)}",
                ]
            )
    return "\n".join(lines) + "\n"


def normalize_text(text: str) -> str:
    """Normalize line endings and trailing padding without changing license wording."""
    return "\n".join(
        line.rstrip(" \t") for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    )


def package_label(package: dict[str, Any]) -> str:
    """Name one locked crate and its origin in the inventory."""
    name = package.get("name")
    version = package.get("version")
    source = package.get("source")
    if not all(isinstance(value, str) and value for value in (name, version)):
        raise ValueError("cargo-about returned an incomplete crate identity")
    origin = f"`{source}`" if source else "workspace"
    label = f"**{name} {version}** — {origin}"
    registry_url = f"https://crates.io/crates/{name}/{version}"
    if isinstance(source, str) and source.startswith("registry+"):
        label += f"; [crates.io release]({registry_url})"
    repository = package.get("repository")
    if isinstance(repository, str) and repository:
        label += f"; [upstream]({repository})"
    return label


def render(report: dict[str, Any]) -> str:
    """Share identical license texts while retaining package-specific attributions."""
    records = report.get("licenses")
    if not isinstance(records, list) or not records:
        raise ValueError("cargo-about returned no license records")

    groups: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("cargo-about returned a malformed license record")
        name, license_id, source_text = (
            record.get("name"),
            record.get("id"),
            record.get("text"),
        )
        used_by = record.get("used_by")
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(license_id, str)
            or not license_id
            or not isinstance(source_text, str)
            or not source_text
            or not isinstance(used_by, list)
            or not used_by
        ):
            raise ValueError("cargo-about returned an incomplete license record")

        full_text = normalize_text(source_text)
        lines = full_text.splitlines()
        notices = [line.strip() for line in lines if COPYRIGHT_LINE.match(line)]
        body = "\n".join(line for line in lines if not COPYRIGHT_LINE.match(line))
        variants = groups.setdefault((name, license_id), {})
        group = variants.setdefault(
            body, {"body": body, "packages": {}, "notices": defaultdict(set)}
        )
        for item in used_by:
            if not isinstance(item, dict) or not isinstance(item.get("crate"), dict):
                raise ValueError("cargo-about returned a malformed crate attribution")
            package = item["crate"]
            label = package_label(package)
            group["packages"][label] = None
            for notice in notices:
                group["notices"][notice].add(label)

    lines = [
        "# Third-party Rust licenses",
        "",
        "This inventory is generated from the locked, non-development dependency graph of the "
        "`furiosa-opt-models` Python engine package with all package features enabled. Each crate "
        "keeps its own license terms. Identical license bodies are shared; copyright lines moved "
        "from those bodies are listed with the crates they cover.",
        "",
    ]
    for (name, license_id), variants in sorted(groups.items()):
        lines.extend([f"## {name} (`{license_id}`)", ""])
        for index, body in enumerate(sorted(variants), start=1):
            group = variants[body]
            lines.extend([f"### License text variant {index}", "", "#### Used by", ""])
            lines.extend(f"- {label}" for label in sorted(group["packages"]))
            if group["notices"]:
                lines.extend(["", "#### Copyright notices", ""])
                for notice, packages in sorted(group["notices"].items()):
                    lines.append(f"- {notice}")
                    lines.extend(f"  - {package}" for package in sorted(packages))
            lines.extend(
                [
                    "",
                    "<details>",
                    "<summary>License text</summary>",
                    "",
                    "<pre>",
                    group["body"],
                    "</pre>",
                    "</details>",
                    "",
                ]
            )
    return "\n".join(lines)


def sync_file(source: Path, destination: Path, check: bool) -> None:
    """Copy one source of truth to package artifacts or require an exact copy."""
    source_bytes = source.read_bytes()
    if check:
        if destination.read_bytes() != source_bytes:
            raise SystemExit(f"{destination} differs from {source}")
    else:
        destination.write_bytes(source_bytes)


def update(root: Path, check: bool) -> None:
    engine = root / "crates/furiosa-opt-python"
    packages = (
        engine,
        root / "integrations/furiosa-opt-vllm",
        root / "integrations/furiosa-opt-sglang",
    )
    for package in packages:
        sync_file(root / "LICENSE", package / "LICENSE", check)
        sync_file(root / "NOTICE", package / "NOTICE", check)

    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        config = temporary / "about.toml"
        report_path = temporary / "cargo-about.json"
        output = temporary / "THIRD-PARTY-LICENSES.md"
        config.write_text(cargo_about_config(root / "deny.toml"))
        subprocess.run(
            [
                "cargo",
                "about",
                "generate",
                "--manifest-path",
                str(engine / "Cargo.toml"),
                "--config",
                str(config),
                "--all-features",
                "--locked",
                "--fail",
                "--format",
                "json",
                "--output-file",
                str(report_path),
            ],
            check=True,
            cwd=root,
        )
        report = json.loads(report_path.read_text())
        if not isinstance(report, dict):
            raise ValueError("cargo-about report root must be an object")
        output.write_text(render(report), encoding="utf-8", newline="")
        sync_file(output, engine / "THIRD-PARTY-LICENSES.md", check)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify instead of updating files")
    args = parser.parse_args()
    update(Path(__file__).resolve().parents[1], args.check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
