# CI / Packaging Hardening Plan (option 3)

## Goal
Continuously enforce the adversarial contract/bridge standard (SafeERC20,
ReentrancyGuard + CEI, BitMaps claims, OZ double-hashed leaves, sweepUnclaimed,
challenge bonds, IUltraVerifier gate) and make the verification protocol
reproducible.

## Why now
Layer 3 (contracts + bridge) at `62b2b7d` matches the valuation kernel's audit
standard, but CI does not yet gate the cross-language leaf/root parity or run
the full workspace test surface. A regression in `compute_oz_leaf_hash` or
`oz_hash_pair` would silently make every bridge-generated proof unclaimable.

## Scope (in order)
1. **CI hardening** (`.github/workflows/ci.yml`)
   - Add explicit cross-language parity step: `cargo test -p dshap-core test_oz_merkle_leaf_encoding test_oz_merkle_root_encoding`
   - Fix stale test counts (42 → 57 Rust, 189 → 210 Python)
   - Run `cargo test --all` (full workspace) not just `-p dshap-core`
   - Keep `forge test -vvv --fuzz-runs 10000`
2. **Dockerfile** — reproducible `forge test` + `cargo test` + `pytest` in one image
3. **Release build script** (`scripts/release.sh`) — standardized tag → build → release wheel flow
4. **Verification**: run the full protocol locally (`forge test -vvv`, `cargo test --all`, `pytest`) before committing

## Out of scope this pass
- HF ingestion / semantic embeddings (option 1)
- README/LITEPAPER rewrite beyond CI-related test-count fixes (option 2)

## Definition of done
- `forge test -vvv` green in CI on `main`
- `cargo test --all` green with clippy `-D warnings`
- `pytest` green
- Cross-language parity tests explicitly in CI
- Dockerfile builds and runs the full protocol
- Commit pushed to `origin/main`
