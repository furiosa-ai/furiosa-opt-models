#!/usr/bin/env bash
set -euo pipefail

version=0.9.108
if command -v cargo-nextest >/dev/null &&
    [[ $(cargo-nextest nextest --version | head -n 1) == "cargo-nextest $version "* ]]; then
    exit 0
fi

curl --fail --silent --show-error --location --retry 3 \
    "https://get.nexte.st/$version/linux" | tar xzf - -C "$1" cargo-nextest
