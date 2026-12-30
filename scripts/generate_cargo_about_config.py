#!/usr/bin/env python3
"""Derive cargo-about's report config from cargo-deny's single license policy."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

# cargo-about expects a SHA-256 for the same file that cargo-deny identifies with its
# separate license-file hash format. Extend this mapping if deny.toml clarifies more crates.
CARGO_ABOUT_FILE_SHA256 = {
    ("dma-heap@0.4.1", "LICENSE"): (
        "e8a7d9965899acdb689b6302eb703f2c85dcb5f052587eff113e4c989860cf8d"
    ),
}


def quote(value: str) -> str:
    return json.dumps(value)


def generate(policy_path: Path) -> str:
    policy = tomllib.loads(policy_path.read_text())["licenses"]
    accepted = set(policy["allow"])
    for exception in policy.get("exceptions", []):
        accepted.update(exception["allow"])

    lines = ["accepted = ["]
    lines.extend(f"    {quote(license_id)}," for license_id in sorted(accepted))
    lines.extend(["]", "ignore-dev-dependencies = true"])

    for clarification in policy.get("clarify", []):
        crate = clarification["crate"]
        name = crate.split("@", 1)[0]
        lines.extend(
            [
                "",
                f"[{name}.clarify]",
                f"license = {quote(clarification['expression'])}",
            ]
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
                    f"path = {quote(license_file['path'])}",
                    f"checksum = {quote(checksum)}",
                ]
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: generate_cargo_about_config.py DENY_TOML OUTPUT_TOML", file=sys.stderr)
        return 2
    policy_path, output_path = map(Path, sys.argv[1:])
    output_path.write_text(generate(policy_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
