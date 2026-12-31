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
    --format json \
    --output-file "$tmp/cargo-about.json"
python3 "$root/scripts/render_rust_license_report.py" \
    "$tmp/cargo-about.json" "$tmp/THIRD-PARTY-LICENSES.md"

if [[ "$check" == true ]]; then
    cmp "$tmp/THIRD-PARTY-LICENSES.md" "$engine/THIRD-PARTY-LICENSES.md"
else
    cp "$tmp/THIRD-PARTY-LICENSES.md" "$engine/THIRD-PARTY-LICENSES.md"
fi
