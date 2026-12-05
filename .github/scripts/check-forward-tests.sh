#!/usr/bin/env bash
set -euo pipefail

fixture='{"models":[{"forward":"scalar_case"},{"forward":["array_case_one","array_case_two"]}]}'
expected='["scalar_case","array_case_one","array_case_two"]'
actual=$(jq -L .github -c 'include "forward-tests"; [.models[].forward | forward_tests]' <<< "$fixture")
if [[ "$actual" != "$expected" ]]; then
  printf 'unexpected flattened forward tests:\n%s\n' "$actual" >&2
  exit 1
fi

if jq -L .github -r 'include "forward-tests"; .models[].forward | forward_tests' \
    <<< '{"models":[{"forward":[["nested_case"]]}]}' >/dev/null 2>&1; then
  echo 'nested forward arrays must fail validation' >&2
  exit 1
fi

jq -e -L .github 'include "forward-tests"; [.models[].forward // empty | forward_tests] | length > 0' \
  .github/benchmarks.json >/dev/null
