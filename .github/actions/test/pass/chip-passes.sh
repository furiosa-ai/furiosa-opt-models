#!/usr/bin/env bash
# Run a test command once per chip class (1, 2, 4, 8) up to CHIPS, keeping failures across classes.
set -euo pipefail

mode=${1:?usage: chip-passes.sh <rust|python> <command...>}
shift
if (( $# == 0 )); then
  echo "::error::chip-passes.sh requires a test command." >&2
  exit 1
fi
if [[ ! ${CHIPS:-} =~ ^[1-9][0-9]*$ ]]; then
  echo "::error::CHIPS must be a positive integer, got '${CHIPS:-}'." >&2
  exit 1
fi

status=0
case "$mode" in
  rust)
    for n in 1 2 4 8; do
      (( n <= CHIPS )) || continue
      class="test(/::chips$n::/)"
      empty=()
      if (( n == 1 )); then class='not test(/::chips(2|4|8)::/)'; else empty=(--no-tests=pass); fi
      FURIOSA_TEST_CHIPS=$n "$@" --test-threads "$((CHIPS / n))" "${empty[@]}" -E "$class" || status=$?
    done
    ;;
  python)
    for n in 1 2 4 8; do
      (( n <= CHIPS )) || continue
      marker="chips$n"
      (( n > 1 )) || marker='not (chips2 or chips4 or chips8)'
      code=0
      FURIOSA_TEST_CHIPS=$n "$@" -m "$marker" -n "$((CHIPS / n))" || code=$?
      # A class above one chip may have no tests; an empty one-chip class is a failure.
      (( n > 1 && code == 5 )) || (( code == 0 )) || status=$code
    done
    ;;
  *)
    echo "::error::Unsupported chip-passes mode '$mode' (expected rust or python)." >&2
    exit 1
    ;;
esac
exit "$status"
