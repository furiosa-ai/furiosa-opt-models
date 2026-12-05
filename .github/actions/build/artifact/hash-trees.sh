#!/usr/bin/env bash
# Digest git object hashes of <rev>:<path> specs, keyed by path rather than rev.
set -euo pipefail

if (( $# == 0 )); then
  echo "::error::hash-trees.sh requires at least one <rev>:<path> spec." >&2
  exit 1
fi

out=""
for spec in "$@"; do
  if [[ $spec != *:* ]] || [[ -z ${spec%%:*} ]] || [[ -z ${spec#*:} ]]; then
    echo "::error::hash-trees.sh expects <rev>:<path> specs, got '$spec'." >&2
    exit 1
  fi
  path="${spec#*:}"
  hash=$(git rev-parse --verify "$spec")
  out+="$path=$hash"$'\n'
done
printf '%s' "$out" | sha256sum | cut -d' ' -f1
