# dshap-zk-claim

Anonymous-claim Noir circuit for `ZkVerifiableDataEscrow`. Not audited.

## What it proves

Given public inputs `(merkle_root, dataset_id, nullifier_hash, recipient, shapley_bps)`:

1. `shapley_bps` is in `(0, 10000]`.
2. `nullifier_hash = Poseidon(secret, dataset_id)` — one claim per (secret, dataset).
3. The leaf `Poseidon(secret, dataset_id, shapley_bps, recipient)` is inside the
   committed Merkle tree (`TREE_DEPTH = 20`, left-leaning, `0x00`-padded absent branches).
4. `recipient` is bound **inside the leaf**, so a payload captured from the mempool
   cannot be replayed to a different payout address.

`recipient` is deliberately **not** part of the nullifier: including it would let one
identity claim once per address and drain the pool.

Hash function: circomlib-compatible `Poseidon` over BN254 via
[Noir Poseidon](https://github.com/noir-lang/poseidon) (pinned to `poseidon v0.4.0`
in `Nargo.toml`). Do not swap for a different Poseidon instantiation without
re-deriving every published leaf.

## Layout

- `src/main.nr` — circuit entry point plus one `#[test]` witness test
  (`test_claim_flow_happy_path`)
- `Nargo.toml` — `dshap_zk_claim`, Noir 1.0 `bin` package

## Status / verification

- `nargo compile` — clean (tested with Noir v1.0.0).
- `nargo test` — passes the happy-path witness test.
- **Not done:** `nargo prove` against a real claim, verification-key generation,
  UltraHonk/Groth16 verifier wiring into `ZkVerifiableDataEscrow`, and any audit.
  Do not deploy with real value.

The earlier `recipient * recipient` no-op constraint was removed; any proofs
generated before that change are invalid.
