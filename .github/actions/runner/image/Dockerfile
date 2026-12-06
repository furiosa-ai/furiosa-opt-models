# The image a self-hosted job runs in: every package a job installs, so no job depends on reaching
# the Ubuntu mirrors. The runner itself stays GitHub's image; a job names this one as its container.
# The compiler and the Rust SDK are not here: a job fetches them per compiler pin from the
# `compiler` release.
FROM ubuntu:24.04

RUN apt-get -o Acquire::Retries=5 update \
    && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        ca-certificates \
        clang \
        curl \
        g++ \
        gcc \
        gcc-aarch64-linux-gnu \
        gh \
        git \
        ibverbs-providers \
        jq \
        libc6-dev-arm64-cross \
        libcurl4 \
        libgl1 \
        libglib2.0-0t64 \
        libibverbs1 \
        libnuma1 \
        python3-dev \
        sudo \
        zstd \
    && rm -rf /var/lib/apt/lists/*

RUN curl --fail --silent --show-error --location --retry 3 \
        "https://get.nexte.st/0.9.108/linux" \
    | tar xzf - -C /usr/local/bin cargo-nextest
