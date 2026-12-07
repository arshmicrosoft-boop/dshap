# syntax=docker/dockerfile:1
#
# Reproducible verification image for dshap.
# Runs the full verification protocol:
#   cd contracts && forge test -vvv --fuzz-runs 10000
#   cargo test --all --release
#   cargo clippy -p dshap-core -- -D warnings
#   pytest
#
# Build:
#   docker build -t dshap:verify .
# Run:
#   docker run --rm -v $(pwd):/workspace -w /workspace dshap:verify

FROM ubuntu:24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    FOUNDRY_HOME=/root/.foundry \
    PATH=/root/.foundry/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        libssl-dev \
        pkg-config \
        python3 \
        python3-pip \
        python3-venv \
        && rm -rf /var/lib/apt/lists/*

# ---- Rust toolchain (stable) ----
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/rustup \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable && \
    rustup component add clippy rustfmt

# ---- Foundry ----
RUN --mount=type=cache,target=/root/.foundry \
    curl -L https://foundry.paradigm.xyz | bash && \
    foundryup

# ---- Python 3.12 + project deps ----
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir --upgrade pip uv

WORKDIR /workspace

# Copy manifests first for layer caching of dependency installation.
COPY pyproject.toml uv.lock ./
COPY crates/dshap-python/Cargo.toml crates/dshap-python/Cargo.lock ./
COPY crates/dshap-core/Cargo.toml crates/dshap-core/Cargo.lock ./

# Install Python deps (frozen, matches uv.lock) and maturin for the PyO3 build.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra api --python 3.12 && \
    uv pip install maturin

# Copy the rest of the repo.
COPY . .

# ---- Verification protocol ----
RUN cargo clippy -p dshap-core -- -D warnings && \
    cargo test --all --release && \
    cd contracts && forge test -vvv --fuzz-runs 10000 && \
    cd .. && pytest

CMD ["bash"]
