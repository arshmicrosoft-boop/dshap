# Payout manifest — contract

A manifest is the settlement primitive this project provides. It is deliberately
not a smart contract: a contract that streams value without an oracle cannot know
what a row contributed, and the one part of a marketplace that cannot be tested
here would be the part handling money. A canonical, Merkle-committed JSON
document can be verified offline by every party, which is the property that
matters first.

## Row identity

A row's identity is the SHA-256 of the **canonical JSON of its parsed field
values**, not of its raw source line.

```
row_sha256 = SHA256(canonical_json({column: value, ...}))
```

Re-quoting a CSV, changing line endings, or re-wrapping a record does not change
the row's identity, because the hash is taken over parsed field values and the
canonical form sorts keys, removes whitespace and writes ASCII. The fields are
the parsed **strings**, so textual numeric formatting is identity-bearing:
`1.50` and `1.5` are different records unless a pre-processing step normalises
them. That is deliberate — the parser does not invent a numeric normal form.

Embedding rows use `SHA256(label || 0x00 || float64_le(vector))`.

## Merkle commitment (RFC 6962)

```
leaf(record)  = SHA256(0x00 || row_sha256_bytes)
node(l, r)    = SHA256(0x01 || l || r)
```

The tree splits at the largest power of two below the leaf count, matching
Certificate Transparency. An empty tree uses the RFC 6962 empty root,
`SHA256("")`. Rows are sorted by `row_id` before the root is computed, so input
order and completion order cannot change the commitment.

`dshap manifest proof --manifest <file> --row <row_id>` emits an inclusion proof;
`dshap manifest verify --manifest <file>` recomputes the root and every payout,
and fails loudly on any divergence.

## Value to payout

Shapley values can be negative; payouts cannot. Two policies, default `shift`:

| Policy | Transform |
|---|---|
| `shift` | `phi' = phi - min(phi, 0)` (scalar shift; relative distances preserved) |
| `clamp` | `phi' = max(phi, 0)` (every negative contributor hits the same floor) |

`drop` was removed because it is numerically identical to `clamp`; two names for
one transform is a bug waiting to happen.

The manifest always reports

```
value_destroyed = sum(min(phi, 0))
```

because "how much validation value this data destroyed" is a number a buyer
needs, not a footnote.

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
  "run": {
    "config_hash": "...",
    "seed": 0,
    "estimator": "tmc",
    "truncation": "performance",
    "workers": 1,
    "model": "ridge",
    "validation_fraction": 0.2
  },
  "data": {"merkle_root": "...", "row_count": 1000, "file_sha256": "..."},
  "policy": "shift",
  "diagnostics": {"truncation_rate": 0.0, "efficiency_residual": 3.1e-15},
  "rows": [
    {
      "row_id": "row-000001",
      "row_sha256": "...",
      "phi": 0.031,
      "stderr": 0.002,
      "payout_bps": 412
    }
  ],
  "totals": {"value_destroyed": -0.42, "phi_sum": 2.71, "payout_bps": 10000},
  "self_sha256": "..."
}
```

Canonical form: sorted keys, no whitespace, ASCII only, and every float written
with `format(x, ".17g")` (negative zero normalised). `self_sha256` covers the
canonical body with that field removed. `dshap manifest verify` recomputes it,
then recomputes the Merkle root, the payout weights, the integer apportionment,
and the `totals` fields from the recorded values and policy. Totals are compared
with `rel_tol=1e-12, abs_tol=1e-12`; a looser tolerance would accept a settlement
that has been materially altered.

`diagnostics.nu_full` is present for KNN runs and is the measured full-coalition
utility, so `efficiency_residual` is `|sum(phi) - nu_full|` rather than a
hardcoded zero.

## What a manifest does not prove

It proves internal consistency: this body, these row hashes, this payout split.
It does not prove that a row hash corresponds to the dataset the buyer intended.
That check requires the source file and is done by recomputing the row hashes and
comparing them to the manifest.

## Determinism requirements this imposes upstream

- The estimator must be seed-deterministic and worker-count invariant.
- `config_hash` covers everything that can change a value: estimator, truncation
  policy, eps, seed, model spec, split fraction, and the SHA-256 of the data and
  label files.
- Row order in `rows` is by `row_id`, never by completion order.
