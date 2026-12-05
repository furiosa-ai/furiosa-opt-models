#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ( $1 != first && $1 != second ) ]]; then
  echo "usage: $0 first|second" >&2
  exit 2
fi

mapfile -t targets < <(
  cargo metadata --no-deps --format-version 1 |
    jq -r '.packages[] | select(.name == "furiosa-opt-engine") | .targets[] | select(.test and (.kind | index("test"))) | .name'
)
if ((${#targets[@]} == 0)); then
  echo "::error::cargo metadata found no furiosa-opt-engine integration tests"
  exit 1
fi

mkdir -p products/tests
step_index=0
artifact_file=tests-engine-first.jsonl
if [[ $1 == second ]]; then
  step_index=1
  artifact_file=tests-engine-second.jsonl
fi

args=(test -p furiosa-opt-engine --release --no-run --message-format=json-render-diagnostics)
if [[ $1 == first ]]; then
  args+=(--lib)
fi
for i in "${!targets[@]}"; do
  if ((i % 2 == step_index)); then
    args+=(--test "${targets[i]}")
  fi
done

timeout --kill-after=30s 35m cargo furiosa-opt "${args[@]}" > "$artifact_file"
artifact_count=$(jq -s '[.[] | select(.reason == "compiler-artifact" and .profile.test and .executable != null)] | length' "$artifact_file")
if ((artifact_count == 0)); then
  echo "::error::cargo furiosa-opt emitted no engine test executables for $1 build"
  exit 1
fi
jq -r 'select(.reason == "compiler-artifact" and .profile.test and .executable != null) | .executable' "$artifact_file" |
  while IFS= read -r binary; do cp "$binary" products/tests/; done
