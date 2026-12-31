#!/usr/bin/env bash
set -euo pipefail

[[ $SUITE =~ ^(cpu|npu|license)$ ]] || { echo "::error::Invalid suite '$SUITE' (expected cpu, npu, or license)." >&2; exit 1; }
read -ra frameworks <<< "$FRAMEWORKS"
(( ${#frameworks[@]} > 0 )) || { echo "::error::Expected at least one framework." >&2; exit 1; }

run_framework() {
  local fw=$1 workers=$2
  local profile="test,diffusion"
  export UV_PRERELEASE=if-necessary-or-explicit
  if [[ $SUITE == license && $fw == engine ]]; then
    echo "::error::The license profile requires vllm or sglang." >&2
    return 1
  fi

  local venv=".venv-$fw" target packages=()
  uv venv --python "$PYTHON_VERSION" "$venv"

  if [[ $fw == engine ]]; then
    uv export --frozen --only-group dev --no-hashes -o "$RUNNER_TEMP/dev-constraints-$fw.txt"
    uv pip install --python "$venv/bin/python" -c "$RUNNER_TEMP/dev-constraints-$fw.txt" \
      products/furiosa_opt_models-*.whl numpy pytest
    target="crates/furiosa-opt-python/python/tests"
    packages=(furiosa_opt_models)
  else
    local wheel
    wheel=$(compgen -G "products/furiosa_opt_${fw}-*.whl")
    [[ -f $wheel ]] || { echo "::error::Expected one wheel matching products/furiosa_opt_${fw}-*.whl." >&2; exit 1; }
    if [[ $SUITE != license || $LICENSE_PROFILE == test || $LICENSE_PROFILE == deployment ]]; then
      local framework_version
      framework_version=$("$venv/bin/python" - "$fw" <<'PY'
import pathlib, sys, tomllib
framework = sys.argv[1]
manifest = pathlib.Path(f"integrations/furiosa-opt-{framework}/pyproject.toml")
print(tomllib.loads(manifest.read_text())["tool"]["furiosa-opt"]["framework"]["version"])
PY
      )
      if [[ $fw == vllm ]]; then
        # Build in the target environment so vLLM's dynamic requirements
        # use CPU PyTorch and VLLM_TARGET_DEVICE=empty.
        uv pip install --python "$venv/bin/python" --torch-backend cpu \
          "cmake>=3.26.1" ninja "packaging>=24.2" "setuptools>=77,<81" \
          "setuptools-scm>=8.0" "setuptools-rust>=1.9.0" "torch==2.13.0" wheel jinja2
        local vllm_source="$RUNNER_TEMP/vllm-$framework_version"
        git clone --quiet --depth 1 --branch "v$framework_version" \
          https://github.com/vllm-project/vllm.git "$vllm_source"
        VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE="$framework_version" \
          uv pip install --python "$venv/bin/python" --torch-backend cpu \
          --no-build-isolation "$vllm_source"
      else
        local sglang_source="$RUNNER_TEMP/sglang-$framework_version"
        git clone --quiet --depth 1 --branch "v$framework_version" \
          https://github.com/sgl-project/sglang.git "$sglang_source"
        cp "$sglang_source/python/pyproject_other.toml" "$sglang_source/python/pyproject.toml"
        RUSTUP_TOOLCHAIN=1.92.0 uv pip install --python "$venv/bin/python" --torch-backend cpu \
          -e "$sglang_source/python[srt_empty]"
      fi
    fi
    uv pip install --python "$venv/bin/python" \
      products/furiosa_opt_models-*.whl "$wheel"
    if [[ $SUITE == license ]]; then
      license_extras=$("$venv/bin/python" - "$fw" "$LICENSE_PROFILE" <<'PY'
import pathlib, sys, tomllib
framework, profile = sys.argv[1:]
manifest = pathlib.Path(f"integrations/furiosa-opt-{framework}/pyproject.toml")
optional = tomllib.loads(manifest.read_text())["project"].get("optional-dependencies", {})
if profile == "base":
    extras = []
elif profile in {"test", "deployment"}:
    extras = sorted(set(optional) - {"test"})
    if profile == "test" and "test" in optional:
        extras.append("test")
elif profile in optional and profile != "test":
    extras = [profile]
else:
    raise SystemExit(f"unknown {framework} license profile: {profile}")
print(",".join(extras))
PY
      )
      if [[ -n $license_extras ]]; then
        uv pip install --python "$venv/bin/python" "${wheel}[$license_extras]"
      else
        uv pip install --python "$venv/bin/python" "$wheel"
      fi
      if [[ $LICENSE_PROFILE != test && $LICENSE_PROFILE != deployment ]]; then
        "$venv/bin/python" scripts/check_python_artifacts.py \
          --product-environment "$fw"
      fi
    else
      uv pip install --python "$venv/bin/python" "${wheel}[$profile]"
    fi
    target="integrations/furiosa-opt-${fw}/tests/$SUITE"
    packages=(furiosa_opt_models "furiosa_opt_${fw}")
  fi

  export PATH="$PWD/$venv/bin:$PATH"
  if [[ $SUITE != license ]]; then
    python - "$PWD/$venv" "${packages[@]}" <<'PY'
import importlib, pathlib, sys
venv = pathlib.Path(sys.argv[1]).resolve()
for name in sys.argv[2:]:
    mod = importlib.import_module(name)
    path = pathlib.Path(mod.__file__ or "").resolve()
    if not path.is_relative_to(venv):
        raise SystemExit(f"::error::{name} imported from {path}, outside venv {venv}")
PY
  fi

  if [[ $SUITE != license && $fw != engine ]]; then
    "$venv/bin/python" scripts/check_python_artifacts.py --environment "$fw"
  fi

  if [[ $SUITE != license && $fw == vllm ]]; then
    python -c 'import cv2'
  fi

  if [[ $SUITE != license ]]; then
    local flags=(-v)
    if [[ $SUITE == npu ]]; then
      export HF_HUB_OFFLINE=1
      flags+=(-n "$workers" --max-worker-restart=0 --dist loadgroup --durations=15 --timeout=600)
      if [[ $SCOPE == nightly ]]; then
        flags+=(--all-models)
      fi
    fi
    pytest "${flags[@]}" "$target"
  fi
}

if (( ${#frameworks[@]} == 1 )); then
  run_framework "${frameworks[0]}" 10
else
  # Share the 8-chip host flock pool across concurrent framework suites.
  while sleep 30 >/dev/null 2>&1; do echo "running ${frameworks[*]} $SUITE suites"; done &
  heartbeat=$!
  trap 'kill "$heartbeat" 2>/dev/null || true' EXIT

  declare -A pids=() logs=()
  for fw in "${frameworks[@]}"; do
    logs[$fw]="$RUNNER_TEMP/$SUITE-$fw.log"
    ( run_framework "$fw" 6 ) >"${logs[$fw]}" 2>&1 &
    pids[$fw]=$!
  done

  failed=0
  for fw in "${frameworks[@]}"; do
    rc=0
    wait "${pids[$fw]}" || rc=$?
    if (( rc == 0 )); then
      echo "::group::$fw $SUITE tests (passed)"
      cat "${logs[$fw]}"
      echo "::endgroup::"
    else
      echo "::error::$fw $SUITE tests failed (exit $rc)"
      cat "${logs[$fw]}"
      failed=1
    fi
  done
  (( failed == 0 )) || exit 1
fi

if [[ $SUITE == license ]]; then
  for fw in "${frameworks[@]}"; do
    audit_scope=product
    if [[ $LICENSE_PROFILE == test ]]; then
      audit_scope=development
    fi
    audit_dir="$RUNNER_TEMP/python-license-audit/$fw-$LICENSE_PROFILE-py$PYTHON_VERSION"
    mkdir -p "$audit_dir"
    audit_args=(
      --environment "$PWD/.venv-$fw"
      --label "$fw-$LICENSE_PROFILE-cpython-$PYTHON_VERSION-linux-x86_64"
      --scope "$audit_scope"
      --python-version "$PYTHON_VERSION"
      --json-output "$audit_dir/dependencies.json"
      --notices-output "$audit_dir/THIRD-PARTY-NOTICES.zip"
    )
    audit_status=0
    uv run --locked --only-group dev \
      python scripts/audit_python_environment.py "${audit_args[@]}" || audit_status=$?
    profile_status=0
    if [[ $LICENSE_PROFILE == deployment || $LICENSE_PROFILE == test ]]; then
      "$PWD/.venv-$fw/bin/python" scripts/check_python_artifacts.py \
        --environment "$fw" || profile_status=$?
    else
      "$PWD/.venv-$fw/bin/python" scripts/check_python_artifacts.py \
        --product-environment "$fw" || profile_status=$?
    fi
    if (( audit_status != 0 || profile_status != 0 )); then
      exit 1
    fi
  done
fi
echo "completed=true" >> "$GITHUB_OUTPUT"
