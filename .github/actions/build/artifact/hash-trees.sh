#!/usr/bin/env bash
# Digest the git object hashes of one or more <rev>:<path> tree specs.
set -euo pipefail

if (( $# == 0 )); then
  echo "::error::hash-trees.sh requires at least one <rev>:<path> spec." >&2
  exit 1
fi

out=""
for spec in "$@"; do
  hash=$(git rev-parse --verify "$spec")
  out+="$spec=$hash"$'\n'
done
printf '%s' "$out" | sha256sum | cut -d' ' -f1
