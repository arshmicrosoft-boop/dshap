# Contributing

Thanks for looking. This project optimizes for **claims that survive being
checked**, so the rules are mostly about evidence.

## Setup

```bash
python tools/bootstrap.py        # checks toolchains, builds the extension, smoke-tests
```

or by hand:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .                 # pure Python; numpy is the only runtime dep
pip install pytest pytest-cov ruff mypy httpx
pip install -e ".[api]"          # only if you are touching src/dshap/api.py
```

The Rust extension and the Solidity contracts are optional; skip them unless you
are changing them:

```bash
pip install maturin && maturin develop --release --manifest-path crates/dshap-python/Cargo.toml
cd contracts && forge soldeer install
```

## Before you open a PR

```bash
python -m pytest --cov=dshap     # must pass, and keep coverage at or above 75%
python -m ruff check .           # must be clean
python -m mypy                   # strict, must be clean
cargo test --all --release       # if you touched crates/
cd contracts && forge test --fuzz-runs 10000   # if you touched contracts/
```

CI runs exactly these, plus clippy and the Stylus `wasm32` type-check. A PR that
turns any of them red will not be merged, including one that only touches docs —
the doc claims are load-bearing.

## The bar

1. **A bug fix needs a test that fails before it and passes after.** Say so in
   the PR: "this test fails on `main` with `<assertion>`". A fix with no
   reproduction is a hypothesis.
2. **Numerical claims need a number.** "Faster", "accurate" and "equivalent" are
   not claims until there is a measurement or an invariant with a tolerance.
   Quote tolerance and scale.
3. **No silent fallbacks.** If a requested backend, file or verifier is
   unavailable, raise. Falling back quietly converts a configuration error into
   a wrong-but-plausible answer, which is the worst failure mode this project
   has.
4. **Invariants over examples.** A payout vector must sum to exactly 10,000 bps.
   Efficiency must conserve to machine precision. Prefer a property test to a
   fixture when the property is checkable.
5. **Never hand-edit generated artifacts.** `contracts/test/bench/PoseidonSolidity.sol`
   and the gas numbers in `BENCHMARKS.md` come from
   `scripts/gen_poseidon_solidity.py`; regenerate, do not patch.
6. **Untested changes are labelled untested.** If a golden vector or gas figure
   could not be regenerated in your environment, say which and why in the PR
   description. This has happened before (a missing toolchain), and hiding it
   costs more than admitting it.

## Style

- Python: ruff format-compatible, 100 columns, full type annotations (`mypy
  --strict`), docstrings on public functions. Google-ish sections are not
  required; saying something true is.
- Rust: `cargo fmt`, `cargo clippy -- -D warnings`.
- Solidity: Solidity 0.8.20, natSpec on external functions, custom errors
  instead of string reverts.
- Comments explain **why**. `// increment i` earns a review comment; "this is
  the order OpenZeppelin hashes pairs, sorted, and swapping them breaks
  verification" earns a merge.

## Commits and pull requests

- Conventional-ish subjects: `fix(knn): zero per-query accumulator`,
  `docs(readme): correct stale test counts`. Land one logical change per commit.
- Describe **what was broken, what you did, and how you know**. Include the
  failing assertion for a fix and the measurement for a performance change.
- Do not add a dependency without saying what it replaces or why the stdlib
  cannot do it. Nothing gets added that executes user-supplied code.

## Reporting bugs

Non-security bugs: open an issue with a minimal reproduction (the smallest input
that shows the problem) and the version from `dshap --version`.

Security issues: **do not open an issue.** Follow [`SECURITY.md`](SECURITY.md).

## Scope

See the "Scope and limitations" section of the README before proposing a feature.
The project deliberately does not run user-supplied models, does not host data,
and does not claim to be a decentralized dispute court. A PR that adds any of
those will be declined kindly.
