#!/usr/bin/env bash
set -euo pipefail

framework=$1
shift
venv=".venv-$framework"
tests="integrations/furiosa-opt-$framework/tests"
wheel=(products/furiosa_opt_"$framework"-*.whl)
uv venv --python 3.11 "$venv"
uv pip install --python "$venv/bin/python" products/furiosa_opt_engine-*.whl "${wheel[0]}[test]"
export PATH="$PWD/$venv/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ $framework == vllm ]]; then
  export PYTHONPATH="$PWD/$tests/placement:$PYTHONPATH"
fi

status=0
for required in 1 "$@"; do
  if ((required > CHIPS)); then
    continue
  fi
  marker="chips$required"
  if ((required == 1)); then
    marker='not (chips2 or chips4 or chips8)'
  fi
  FURIOSA_TEST_CHIPS=$required python -m pytest "$tests" -m "$marker" \
    -n "$((CHIPS / required))" --dist worksteal --max-worker-restart=0 || status=$?
done
exit "$status"
