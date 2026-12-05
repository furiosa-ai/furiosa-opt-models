#!/usr/bin/env bash
# Exit 0 if an S3 object exists, 1 on not-found/forbidden miss, 2 on unexpected errors.
set -euo pipefail

uri=${1:?usage: s3-exists.sh <s3-uri> [write]}
write=${2:-false}

if [[ $uri != s3://*/* ]]; then
  echo "::error::Invalid S3 URI: '$uri'" >&2
  exit 2
fi

location="${uri#s3://}"
bucket="${location%%/*}"
key="${location#*/}"
args=(--bucket "$bucket" --key "$key" --region "${AWS_REGION:?}")
[ "$write" = true ] || args+=(--no-sign-request)

if out=$(uvx --from awscli aws s3api head-object "${args[@]}" 2>&1); then
  exit 0
fi
if grep -qiE '404|Not Found|NoSuchKey|403|Forbidden|AccessDenied' <<< "$out"; then
  exit 1
fi
echo "::error::S3 head-object failed for $uri: $out" >&2
exit 2
