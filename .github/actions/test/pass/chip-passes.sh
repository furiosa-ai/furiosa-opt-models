#!/usr/bin/env bash
# Run a test command once per chip class (1, 2, 4, 8) up to CHIPS, keeping failures across classes.
set -euo pipefail

mode=${1:?usage: chip-passes.sh <rust|python> <command...>}
shift
if (( $# == 0 )); then
  echo "::error::chip-passes.sh requires a test command." >&2
  exit 1
fi
if [[ ! ${CHIPS:-} =~ ^[1-9][0-9]*$ ]] || (( ${#CHIPS} > 9 )); then
  echo "::error::CHIPS must be a positive integer within 9 digits, got '${CHIPS:-}'." >&2
  exit 1
fi
chips=$((10#$CHIPS))
if (( chips < 1 )); then
  echo "::error::CHIPS must be at least 1, got '${CHIPS:-}'." >&2
  exit 1
fi

status=0
ran=0
case "$mode" in
  rust)
    for n in 1 2 4 8; do
      (( n <= chips )) || continue
      ran=$((ran + 1))
      class="test(/::chips$n::/)"
      empty=()
      if (( n == 1 )); then class='not test(/::chips(2|4|8)::/)'; else empty=(--no-tests=pass); fi
      FURIOSA_TEST_CHIPS=$n "$@" --test-threads "$((chips / n))" "${empty[@]}" -E "$class" || status=$?
    done
    ;;
  python)
    for n in 1 2 4 8; do
      (( n <= chips )) || continue
      ran=$((ran + 1))
      marker="chips$n"
      (( n > 1 )) || marker='not (chips2 or chips4 or chips8)'
      code=0
      FURIOSA_TEST_CHIPS=$n "$@" -m "$marker" -n "$((chips / n))" || code=$?
      # A class above one chip may have no tests; an empty one-chip class is a failure.
      (( n > 1 && code == 5 )) || (( code == 0 )) || status=$code
    done
    ;;
  *)
    echo "::error::Unsupported chip-passes mode '$mode' (expected rust or python)." >&2
    exit 1
    ;;
esac
if (( ran == 0 )); then
  echo "::error::chip-passes.sh executed zero chip classes for CHIPS='$CHIPS'." >&2
  exit 1
fi
exit "$status"
