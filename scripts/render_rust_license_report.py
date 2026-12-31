#!/usr/bin/env python3
"""Render cargo-about JSON while sharing identical license text and retaining attributions."""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

COPYRIGHT_LINE = re.compile(r"^\s*Copyright(?:\s|$)")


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
    """Group only license texts identical after relocating copyright lines to attribution."""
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
        ordered = [variants[body] for body in sorted(variants)]
        for index, group in enumerate(ordered, start=1):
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


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: render_rust_license_report.py INPUT_JSON OUTPUT_MARKDOWN", file=sys.stderr)
        return 2
    input_path, output_path = map(Path, sys.argv[1:])
    try:
        report = json.loads(input_path.read_text())
        if not isinstance(report, dict):
            raise ValueError("cargo-about report root must be an object")
        output_path.write_text(render(report), encoding="utf-8", newline="")
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
