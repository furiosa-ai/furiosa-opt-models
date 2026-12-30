#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
check=false
if [[ "${1:-}" == "--check" ]]; then
    check=true
elif [[ $# -ne 0 ]]; then
    echo "usage: $0 [--check]" >&2
    exit 2
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

for package in \
    "$root/crates/furiosa-opt-python" \
    "$root/integrations/furiosa-opt-vllm" \
    "$root/integrations/furiosa-opt-sglang"; do
    cp "$root/LICENSE" "$tmp/LICENSE"
    cp "$root/NOTICE" "$tmp/NOTICE"
    if [[ "$check" == true ]]; then
        cmp "$tmp/LICENSE" "$package/LICENSE"
        cmp "$tmp/NOTICE" "$package/NOTICE"
    else
        cp "$tmp/LICENSE" "$package/LICENSE"
        cp "$tmp/NOTICE" "$package/NOTICE"
    fi
done

engine="$root/crates/furiosa-opt-python"
python3 "$root/scripts/generate_cargo_about_config.py" "$root/deny.toml" "$tmp/about.toml"
cargo about generate \
    --manifest-path "$engine/Cargo.toml" \
    --config "$tmp/about.toml" \
    --all-features \
    --locked \
    --fail \
    "$root/.github/licenses/rust-third-party.hbs" \
    --output-file "$tmp/THIRD-PARTY-LICENSES.md"

# Upstream license files sometimes use CRLF and end lines with padding spaces. Normalize their
# presentation in the generated Markdown while preserving all license text and wording.
python3 - "$tmp/THIRD-PARTY-LICENSES.md" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
text = "\n".join(line.rstrip(" \t") for line in text.splitlines()) + "\n"
path.write_text(text, encoding="utf-8", newline="")
PY

if [[ "$check" == true ]]; then
    cmp "$tmp/THIRD-PARTY-LICENSES.md" "$engine/THIRD-PARTY-LICENSES.md"
else
    cp "$tmp/THIRD-PARTY-LICENSES.md" "$engine/THIRD-PARTY-LICENSES.md"
fi
