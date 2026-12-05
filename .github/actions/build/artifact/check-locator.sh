#!/usr/bin/env bash
# Verify an artifact locator matches the exact canonical GHA name or configured S3 object URI.
set -euo pipefail

if (( $# != 4 )); then
  echo "::error::usage: check-locator.sh <models|engine|wheels> <64-hex-key> <artifact> <cache-uri>" >&2
  exit 1
fi

suite=$1
key=$2
artifact=$3
cache_uri=$4

if [[ ! $key =~ ^[0-9a-f]{64}$ ]]; then
  echo "::error::Invalid ${suite}-key '$key' (expected 64-hex SHA-256)." >&2
  exit 1
fi

case "$suite" in
  models)
    s3_subpath="builds/models/${key}.tar.zst"
    expected_gha="gha:build-models-${key}"
    ;;
  engine)
    s3_subpath="builds/engine/${key}.tar.zst"
    expected_gha="gha:build-engine-${key}"
    ;;
  wheels)
    s3_subpath="builds/wheels/${key}.tar.gz"
    expected_gha="gha:build-wheel-${key}"
    ;;
  *)
    echo "::error::Unsupported artifact suite '$suite' (expected models, engine, or wheels)." >&2
    exit 1
    ;;
esac

if [[ $artifact == "$expected_gha" ]]; then
  exit 0
fi

if [[ -n $cache_uri ]]; then
  if [[ ! $cache_uri =~ ^s3://[^/]+(/.*)?$ ]]; then
    echo "::error::Invalid CACHE_URI '$cache_uri' (expected s3://<bucket>[/<prefix>])." >&2
    exit 1
  fi
  expected_s3="${cache_uri%/}/${s3_subpath}"
  if [[ $artifact == "$expected_s3" ]]; then
    exit 0
  fi
  echo "::error::Invalid ${suite}-artifact '$artifact' (expected '$expected_s3' or '$expected_gha')." >&2
  exit 1
fi

echo "::error::Invalid ${suite}-artifact '$artifact' (expected '$expected_gha'; S3 locators require CACHE_URI)." >&2
exit 1
