#!/usr/bin/env bash
# Installs one framework's plugin into its own environment and runs its device tests in passes by
# chip class: unmarked tests on one chip, then each chipsN marker with CHIPS / N workers.
set -euo pipefail

framework=$1
tests="integrations/furiosa-opt-$framework/tests"
wheel=(products/furiosa_opt_"$framework"-*.whl)
uv venv --python 3.11 ".venv-$framework"
uv pip install --python ".venv-$framework/bin/python" products/furiosa_opt_engine-*.whl "${wheel[0]}[test]"
export PATH="$PWD/.venv-$framework/bin:$PATH"

status=0
for n in 1 2 4 8; do
  ((n <= CHIPS)) || continue
  marker="chips$n"
  ((n > 1)) || marker='not (chips2 or chips4 or chips8)'
  code=0
  FURIOSA_TEST_CHIPS=$n pytest -m "$marker" -n "$((CHIPS / n))" --dist loadfile "$tests" || code=$?
  # A class above one chip may have no tests; an empty one-chip class is a failure.
  if ((n > 1 && code == 5)); then code=0; fi
  if ((code != 0)); then status=$code; fi
done
exit "$status"
