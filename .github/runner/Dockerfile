# The self-hosted runners' image: GitHub's runner with every package a job installs, so no job
# depends on reaching the Ubuntu mirrors.
FROM ghcr.io/actions/actions-runner:latest

USER root
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
        clang \
        g++ \
        gcc \
        gcc-aarch64-linux-gnu \
        gh \
        libc6-dev-arm64-cross \
        libgl1 \
        libglib2.0-0t64 \
        libnuma1 \
        python3-dev \
        zstd \
    && rm -rf /var/lib/apt/lists/*
USER runner
