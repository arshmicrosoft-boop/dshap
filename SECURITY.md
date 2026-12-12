# Security Policy

## Reporting a vulnerability

**Please do not open a public issue for a security problem.**

Use GitHub's private vulnerability reporting on this repository:
**Security** tab → **Report a vulnerability**
(`https://github.com/soggybiscuits02/dshap/security/advisories/new`).

That opens a private advisory visible only to you and the maintainers. If you
want to verify the channel works before you send anything sensitive, submit an
empty report titled "channel test" and we will reply.

Private reporting has to be switched on once by a repository administrator
(**Settings → Code security → Private vulnerability reporting**) before the link
above accepts submissions. If the link 404s, that setting is off — open a
non-sensitive issue asking for it and do **not** put details in that issue.

Please include, as far as you can:

- the component (`dshap-core` Rust, `dshap-engine` Python, a Solidity contract,
  or the local HTTP API),
- the version or commit,
- what an attacker gains (payout inflation, fund loss, data disclosure, denial
  of service, ...),
- a reproduction — a failing test, a Foundry test, or a script is ideal.

**What to expect:** acknowledgement within 7 days, an assessment within 30 days,
and credit in the advisory once a fix ships, unless you prefer to stay anonymous.
This is a small project with no bug bounty; there is no monetary reward.

## Supported versions

| Version | Supported |
| :--- | :--- |
| `main` (unreleased) | Yes — fixes land here first |
| Tagged `0.x` releases | Best effort while the project is pre-1.0 |

Pre-1.0 there are no backports to older tags. A fix ships in the next release.

## What counts as a vulnerability

Anything that breaks a guarantee this project makes:

- **Payout integrity** — a contributor is paid more basis points than their
  valuation justifies, the payout vector does not sum to exactly 10,000 bps, a
  claim is accepted twice, or a Merkle proof verifies for a row that is not in
  the manifest.
- **Escrow safety** — funds can be moved, locked, or drained other than through
  the documented claim and settlement paths.
- **Registry integrity** — a dataset root can be invalidated or finalized
  without the bonded challenge process, or a challenge can be resolved by
  someone who is not the resolver.
- **Valuation correctness** — the oracle, the Monte Carlo estimator, or the KNN
  kernels return values that violate a documented invariant (efficiency,
  symmetry, dummy-player), for inputs within the documented bounds.
- **Sandbox escape** — the local HTTP API reaching outside its data root, or
  executing attacker-supplied code (arbitrary imports, pickle, object arrays).
- **Crashes** — a panic, abort, or unbounded allocation reachable from a request
  or from well-formed input. Denial of service counts.

Findings about the *quality* of the Shapley approximation (for example "TMC with
low sample counts ranks differently from the exact oracle") are expected
behavior, documented in [`docs/MATH.md`](docs/MATH.md) and
[`docs/PRIOR_ART.md`](docs/PRIOR_ART.md), and are not vulnerabilities. If you
think a documented bound is wrong, that is worth reporting.

## Production readiness

**The contracts are unaudited and pre-1.0. Do not put real funds in them.**

The escrow contracts have stateful invariant fuzzing (`forge test --fuzz-runs
10000`) and a written threat model, which is not the same thing as an audit by
someone with an incentive to break them. Before any deployment that can hold
value:

1. Get an independent audit of `contracts/src/*.sol` against the payout
   invariants in [`docs/MANIFEST.md`](docs/MANIFEST.md).
2. Deploy behind a multisig with a pause/circuit-breaker on deposits — the
   contracts deliberately do not carry an owner pause, so the Safe is the
   circuit breaker.
3. Run with a bonded, timelocked challenge window long enough that a wrong
   valuation cannot be resolved before it is contested.

## Hardening already in place

[`docs/SECURITY.md`](docs/SECURITY.md) is the full threat model. The short
version: loopback-only HTTP by default with a constant-time token comparison, no
user-supplied code or pickle in the API, admission control *before* compute,
streaming body limits, path containment by resolved path rather than string
prefix, no uploads, and one heavy job at a time under an OS-level advisory lock.
Hashing, Merkle construction and payout apportionment are cross-checked
byte-for-byte against OpenZeppelin's Solidity implementation in CI.
