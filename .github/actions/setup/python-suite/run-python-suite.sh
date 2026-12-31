#!/usr/bin/env bash
# Shared by the CPU, NPU, and license profiles configured in action.yml.
# CPU/NPU retain their pytest flows; license mode audits a selected dependency profile and verifies
# its report artifacts. Success is reported only after every requested check passes.
set -euo pipefail

[[ $SUITE =~ ^(cpu|npu|license)$ ]] || { echo "::error::Invalid suite '$SUITE' (expected cpu, npu, or license)." >&2; exit 1; }
license_source_required=${PYTHON_LICENSE_SOURCE_REQUIRED:-false}
[[ $license_source_required =~ ^(true|false)$ ]] || {
  echo "::error::PYTHON_LICENSE_SOURCE_REQUIRED must be true or false." >&2
  exit 1
}
read -ra frameworks <<< "$FRAMEWORKS"
(( ${#frameworks[@]} > 0 )) || { echo "::error::Expected at least one framework." >&2; exit 1; }
if (( ${#frameworks[@]} > 1 )) && [[ $SUITE != npu ]]; then
  echo "::error::Multiple frameworks may share a suite only on the NPU chip pool." >&2
  exit 1
fi

run_framework() {
  local fw=$1 workers=$2
  # Keep pre-releases pinned to explicit dependency requests, while allowing required framework RCs.
  export UV_PRERELEASE=if-necessary-or-explicit
  if [[ $SUITE == license && $fw == engine ]]; then
    echo "::error::The license profile requires vllm or sglang." >&2
    return 1
  fi

  local venv="${PYTHON_SUITE_VENV:-$PWD/.venv-$fw}" target packages=()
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
    local framework_config framework_version framework_extras plugin_spec
    # Resolve the pinned framework version and requested extras from its package metadata.
    framework_config=$("$venv/bin/python" - "$fw" "$SUITE" "$LICENSE_PROFILE" \
      "${PYTHON_LICENSE_EXTRAS:-}" <<'PY'
import pathlib, sys, tomllib
framework, suite, license_profile, license_extras = sys.argv[1:]
manifest = pathlib.Path(f"integrations/furiosa-opt-{framework}/pyproject.toml")
data = tomllib.loads(manifest.read_text())
version = data["tool"]["furiosa-opt"]["framework"]["version"]
optional = data["project"].get("optional-dependencies", {})
if suite == "license":
    extras = license_extras.split(",") if license_extras else []
elif suite != "license":
    extras = ["test", "diffusion"]
else:
    if license_profile:
        raise SystemExit("license profile is only valid in license suite")
print(version)
print(",".join(extras) or "-")
PY
    )
    mapfile -t framework_config <<< "$framework_config"
    framework_version=${framework_config[0]}
    framework_extras=${framework_config[1]}
    [[ $framework_extras != - ]] || framework_extras=""
    if [[ $SUITE != license || $license_source_required == true ]]; then
      # Source-backed profiles install the exact pinned framework dependency closure.
      if [[ $fw == vllm ]]; then
        # Build in the target environment so vLLM's dynamic requirements
        # use CPU PyTorch and VLLM_TARGET_DEVICE=empty.
        uv pip install --python "$venv/bin/python" --torch-backend cpu \
          "cmake>=3.26.1" ninja "packaging>=24.2" "setuptools>=77,<81" \
          "setuptools-scm>=8.0" "setuptools-rust>=1.9.0" "torch==2.13.0" wheel jinja2
        local vllm_source
        if [[ $SUITE == license ]]; then
          vllm_source=${PYTHON_LICENSE_SOURCE_CHECKOUT:?missing pinned vLLM source worktree}
        else
          vllm_source="$RUNNER_TEMP/vllm-$framework_version"
          git clone --quiet --depth 1 --branch "v$framework_version" \
            https://github.com/vllm-project/vllm.git "$vllm_source"
        fi
        VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE="$framework_version" \
          uv pip install --python "$venv/bin/python" --torch-backend cpu \
          --no-build-isolation "$vllm_source"
      else
        local sglang_source
        if [[ $SUITE == license ]]; then
          sglang_source=${PYTHON_LICENSE_SOURCE_CHECKOUT:?missing pinned SGLang source worktree}
        else
          sglang_source="$RUNNER_TEMP/sglang-$framework_version"
          git clone --quiet --depth 1 --branch "v$framework_version" \
            https://github.com/sgl-project/sglang.git "$sglang_source"
        fi
        cp "$sglang_source/python/pyproject_other.toml" "$sglang_source/python/pyproject.toml"
        RUSTUP_TOOLCHAIN=1.92.0 uv pip install --python "$venv/bin/python" --torch-backend cpu \
          -e "$sglang_source/python[srt_empty]"
      fi
    fi
    plugin_spec=$wheel
    if [[ -n $framework_extras ]]; then
      plugin_spec="${wheel}[$framework_extras]"
    fi
    uv pip install --python "$venv/bin/python" \
      products/furiosa_opt_models-*.whl "$plugin_spec"
    target="integrations/furiosa-opt-${fw}/tests/$SUITE"
    packages=(furiosa_opt_models "furiosa_opt_${fw}")
  fi

  export PATH="$venv/bin:$PATH"
  if [[ $SUITE != license ]]; then
    python - "$venv" "${packages[@]}" <<'PY'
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
    "$venv/bin/python" scripts/audit_python_artifacts.py --environment "$fw"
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
  # Test/deployment audits use development scope; deployable profiles use product scope.
  fw=${frameworks[0]}
  venv="${PYTHON_SUITE_VENV:-$PWD/.venv-$fw}"
  audit_scope=${PYTHON_LICENSE_SCOPE:?license matrix scope must be supplied}
  audit_dir="$RUNNER_TEMP/python-license-audit/$fw-py$PYTHON_VERSION-$LICENSE_PROFILE"
  mkdir -p "$audit_dir"
  audit_args=(
    --environment "$venv"
    --label "$fw-$LICENSE_PROFILE-cpython-$PYTHON_VERSION-linux-x86_64"
    --scope "$audit_scope"
    --python-version "$PYTHON_VERSION"
    --json-output "$audit_dir/dependencies.json"
    --notices-output "$audit_dir/THIRD-PARTY-NOTICES.zip"
  )
  audit_status=0
  "$GITHUB_WORKSPACE/.venv/bin/python" "$GITHUB_WORKSPACE/scripts/audit_python_environment.py" \
    "${audit_args[@]}" || audit_status=$?
  profile_status=0
  if [[ $license_source_required == true ]]; then
    "$venv/bin/python" scripts/audit_python_artifacts.py \
      --environment "$fw" || profile_status=$?
  else
    "$venv/bin/python" scripts/audit_python_artifacts.py \
      --product-environment "$fw" || profile_status=$?
  fi
  if (( audit_status != 0 || profile_status != 0 )); then
    exit 1
  fi
fi
# The composite action consumes this output only after every requested check succeeds.
echo "completed=true" >> "$GITHUB_OUTPUT"
