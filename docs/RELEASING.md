# Releasing dshap

This is the checklist for closing the last mile between "works on my machine"
and a tagged, published release. Steps marked **(interactive)** cannot be done
from CI and need a human with the right keys.

Prerequisites: a clean `main`, green CI, `uv sync --frozen --extra api`, and
`forge`, `nargo`, `cargo` on PATH (see `python setup.py --check-only`).

## 1. Deploy `DatasetRegistry` to Arbitrum Sepolia (interactive)

```bash
cd contracts
forge script script/DeployRegistry.s.sol \
  --rpc-url https://sepolia-rollup.arbitrum.io/rpc \
  --broadcast --verify \
  --private-key $DEPLOYER_KEY
```

Then record the address:

- write `deployments/arbitrum-sepolia.json` (chain id 421614, registry
  address, tx hash),
- update the `README.md` roadmap checkbox and `docs/ARCHITECTURE.md`.

## 2. Wire the Noir verifier into the escrow

The circuit (`zk/src/main.nr`) compiles and its witness test passes, but the
on-chain verifier is not wired. Steps:

```bash
cd zk
nargo compile
bb write_vk -b ./target/dshap_zk_claim.json -o ./target/  # toolchain per your Barretenberg version
bb contract -k ./target/proving_key -o ./target/contract   # ultrahonk verifier
cp ./target/contract/UltraVerifier.sol ../contracts/src/UltraVerifier.sol
```

Then add a Foundry test that executes `nargo execute` for the
`test_claim_flow_happy_path` witness, feeds the proof into
`ZkVerifiableDataEscrow.claimAnonymous`, and asserts the state transition.
Until this lands, **do not deploy either escrow with real value** — see
`docs/SECURITY.md` §§10–12.

## 3. Publish wheels to PyPI

`.github/workflows/publish.yml` builds `dshap-engine` (pure-Python sdist via
hatchling) and `dshap-python` (abi3 wheel via maturin, CPython ≥ 3.11) and
publishes both with trusted publishing (OIDC, no stored tokens).

One-time setup (interactive, on PyPI and test PyPI):

1. Sign in at <https://pypi.org> and add *pending publishers* for:
   - project `dshap-engine` — owner/repo `<owner>/dshap`, workflow `publish.yml`, environment `pypi`;
   - project `dshap-python` — same coordinates, same environment.
2. In GitHub → Settings → Environments, create an environment named `pypi`
   (optional: require reviewers).

Every tag matching `v*` then builds and publishes automatically. To cut a
release:

```bash
git tag v0.2.0 && git push origin v0.2.0
```

Verify afterwards:

```bash
pip install dshap-engine==0.2.0 dshap-python==0.1.0
python -c "import dshap, dshap_python; print(dshap.__version__)"
```

## Versioning

- `dshap-engine` follows semver; the Rust crate `dshap-core` and the PyO3
  crate `dshap-python` are versioned independently.
- ABI compatibility: `dshap-python` targets `abi3-py311`; per-feature changes
  to `knn_shapley_utility_py` must not break existing keyword arguments.

## Smoke checklist for any release

- [ ] `python setup.py --check-only` passes
- [ ] `cargo test -p dshap-core --release` green
- [ ] `python -m pytest` green (189+ tests)
- [ ] `cd contracts && forge test` green
- [ ] wheel imports and `stream_merkle_root_py` matches a known root
