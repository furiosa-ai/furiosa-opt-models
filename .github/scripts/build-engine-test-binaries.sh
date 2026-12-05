#!/usr/bin/env bash
set -euo pipefail

if (($# != 1)); then
  echo "usage: $0 base-first|base-second|qwen3_bf16|llama31_fp8" >&2
  exit 2
fi
case $1 in
  base-first|base-second|qwen3_bf16|llama31_fp8) ;;
  *)
    echo "usage: $0 base-first|base-second|qwen3_bf16|llama31_fp8" >&2
    exit 2
    ;;
esac

mapfile -t targets < <(
  cargo metadata --no-deps --format-version 1 |
    jq -r '.packages[] | select(.name == "furiosa-opt-engine") | .targets[] | select(.test and (.kind | index("test"))) | .name'
)
if ((${#targets[@]} == 0)); then
  echo "::error::cargo metadata found no furiosa-opt-engine integration tests"
  exit 1
fi

mkdir -p products/tests
artifact_file="tests-engine-$1.jsonl"

args=(test -p furiosa-opt-engine --release --no-run --message-format=json-render-diagnostics)
case $1 in
  base-first|base-second)
    if [[ $1 == base-first ]]; then
      args+=(--lib)
      target_group=0
    else
      target_group=1
    fi
    index=0
    for target in "${targets[@]}"; do
      if [[ $target == qwen3_bf16 || $target == llama31_fp8 ]]; then
        continue
      fi
      if ((index % 2 == target_group)); then
        args+=(--test "$target")
      fi
      ((index += 1))
    done
    ;;
  qwen3_bf16|llama31_fp8)
    if [[ ! " ${targets[*]} " == *" $1 "* ]]; then
      echo "::error::cargo metadata found no furiosa-opt-engine test target named $1"
      exit 1
    fi
    args+=(--test "$1")
    ;;
esac

timeout --kill-after=30s 35m cargo furiosa-opt "${args[@]}" > "$artifact_file"
artifact_count=$(jq -s '[.[] | select(.reason == "compiler-artifact" and .profile.test and .executable != null)] | length' "$artifact_file")
if ((artifact_count == 0)); then
  echo "::error::cargo furiosa-opt emitted no engine test executables for $1 build"
  exit 1
fi
jq -r 'select(.reason == "compiler-artifact" and .profile.test and .executable != null) | .executable' "$artifact_file" |
  while IFS= read -r binary; do cp "$binary" products/tests/; done
