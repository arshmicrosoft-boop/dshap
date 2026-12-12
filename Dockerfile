# syntax=docker/dockerfile:1
#
# Reproducible verification image for dshap.
#
# Everything in this repository that can be verified is verified here:
#   ruff check .                     Python lint
#   mypy                             Python types (strict)
#   uv run pytest                    Python suite + coverage gate
#   cargo clippy -p dshap-core -- -D warnings
#   cargo test --all --release       Rust core, fuzz & numerical invariants
#   forge test -vvv --fuzz-runs 10000
#
# Build:
#   docker build -t dshap:verify .
# Run:
#   docker run --rm -v "$(pwd)":/workspace -w /workspace dshap:verify
#
# `linux/amd64` and `linux/arm64` both work; Foundry publishes both.

FROM ubuntu:24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    FOUNDRY_HOME=/root/.foundry

# One PATH assignment, with every tool directory in it. Two `PATH=` lines in the
# same ENV are legal but read as if the second replaces the first.
ENV PATH=/root/.foundry/bin:/usr/local/cargo/bin:/opt/venv/bin:$PATH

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

# ---- uv (drives the Python environment below) ----
RUN python3 -m venv /opt/venv \
    && pip install --no-cache-dir --upgrade pip uv

WORKDIR /workspace

# ---- Dependency layer (cache-friendly) ----
# Only manifests are copied, so editing source does not re-resolve dependencies.
# The wheel backend is hatchling (pure Python), so this step needs no Rust; only
# the `dshap_python` extension is compiled, and it is compiled below.
COPY pyproject.toml uv.lock Cargo.toml Cargo.lock ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra api --no-install-package dshap --python 3.12 && \
    uv pip install maturin

# ---- Source ----
COPY . .

# Installs the pure-Python package, then compiles and installs the PyO3
# extension into the same venv (the extension is a separate wheel; the package
# itself does not depend on it).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra api --python 3.12

RUN --mount=type=cache,target=/workspace/target \
    uv run --frozen maturin develop --release --manifest-path crates/dshap-python/Cargo.toml && \
    uv run --no-sync python -c "import dshap_python, dshap; print('extension OK')"

# ---- Verification protocol ----
# Lint and types first: they are seconds, the Rust build is minutes.
RUN uv run --no-sync ruff check . && \
    uv run --no-sync mypy

RUN --mount=type=cache,target=/workspace/target \
    uv run --no-sync pytest && \
    cargo clippy -p dshap-core -- -D warnings && \
    cargo test --all --release

RUN cd contracts && forge soldeer install && forge test -vvv --fuzz-runs 10000

CMD ["bash"]
