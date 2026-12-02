# Payout manifest — contract (Phase 4)

Nothing in this document is implemented yet. It is written down first because
the determinism requirements constrain the estimator, and discovering that after
the fact means rewriting the estimator.

## Row identity

A row's identity is the SHA-256 of its **raw source bytes** — the exact record as
it was ingested, not a re-serialised form. Re-serialising floats is how two
different pipelines quietly produce two different hashes for the same data.

## Merkle commitment (RFC 6962)

```
leaf(record)  = SHA256(0x00 || record_bytes)
node(l, r)    = SHA256(0x01 || l || r)
```

The tree splits at the largest power of two below the leaf count, matching
Certificate Transparency. `dshap manifest proof --row <id>` emits an inclusion
proof; `dshap manifest verify` recomputes the root and fails loudly.

## Value to payout

Shapley values can be negative; payouts cannot. Three policies, default
`shift`:

| Policy | Transform |
|---|---|
| `drop` | negatives are paid zero |
| `shift` | `phi' = phi - min(phi, 0)` |
| `clamp` | `phi' = max(phi, 0)` |

`shift` preserves relative distances between all contributors; `drop` and
`clamp` collapse every negative contributor to the same floor. The manifest
always reports

```
value_destroyed = sum(min(phi, 0))
```

because "how much of the budget this data destroyed" is the number a buyer
actually needs, and burying it in a footnote would be dishonest.

## Integer apportionment

Payouts are integer basis points summing to exactly `10000`, via largest
remainder:

1. `raw_i = phi'_i / sum(phi') * 10000`
2. `bps_i = floor(raw_i)`, `dust = 10000 - sum(bps_i)`
3. distribute `dust` one point at a time to the largest fractional remainders,
   ties broken by `row_id` so the outcome is stable.

If `sum(phi') == 0` the command fails with an explanation. It never silently
falls back to an equal split — that would be inventing a valuation.

## Manifest body

```json
{
  "schema": "dshap.manifest/1",
  "engine": {"name": "dshap-engine", "version": "0.1.0", "git_sha": "..."},
  "run": {"config_hash": "...", "seed": 0, "estimator": "tmc", "truncation": "performance"},
  "data": {"merkle_root": "...", "row_count": 1000},
  "diagnostics": {"truncation_rate": 0.0, "efficiency_residual": 3.1e-15},
  "rows": [{"row_id": "...", "row_sha256": "...", "phi": 0.031, "stderr": 0.002, "payout_bps": 412}],
  "totals": {"value_destroyed": -0.42, "phi_sum": 2.71},
  "self_sha256": "..."
}
```

Canonical form: `json.dumps(sort_keys=True, separators=(",", ":"),
ensure_ascii=True)`, floats written with `format(x, ".17g")` so the bytes do not
drift across platforms or Python versions. `self_sha256` covers the canonical
body with that field removed.

## Determinism requirements this imposes upstream

- The estimator must be seed-deterministic and worker-count invariant.
- `config_hash` must cover everything that can change a value: estimator,
  truncation policy, eps, seed, model spec, validation set hash.
- Row order in `rows` is by `row_id`, never by completion order.
