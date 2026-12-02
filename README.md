# data-shapley

**A Data Shapley valuation engine that proves its own answers.**

Data Shapley attaches a price to each row of a training set: the average marginal
contribution of that row to a model's validation score, over every possible
subset of the other rows. It is the only attribution method that satisfies the
Shapley axioms, and it is brutally expensive — exact computation needs `2^n`
retrains.

This repository is the engine, not the notebook. The distinguishing feature is
that every approximation is checked against an exhaustive oracle, and every run
is bit-reproducible regardless of how many workers execute it.

---

## Status

| Phase | Scope | State |
|---|---|---|
| 0 | Scaffold, strict typing, CI | done |
| 1 | Exact oracle, permutation sampler, TMC-Shapley, G-Shapley | done |
| 2 | KNN-Shapley (exact O(N log N) + MC fallback), benchmarks | planned |
| 3 | Content-addressed cache, parallel workers, resume | planned |
| 4 | Job runner, CLI, Merkle payout manifest | planned |
| 5 | Local HTTP API | planned |
| 6 | Tabular + text demos, reproducible benchmark | planned |

## Install

```bash
uv sync
```

## Sixty-second check

```bash
uv run dshap demo --n 8 --permutations 20000
```

Prints exact Shapley values next to their Monte Carlo estimate on a synthetic
game where every coalition is an independent uniform draw — i.e. a game with no
additive structure to exploit. The two columns should agree to roughly the
standard error, and the efficiency residual should be at machine precision.

## What is implemented today

- `exact_shapley` — exhaustive `2^n` enumeration. The oracle. `n <= 16`.
- `tmc_shapley` — Truncated Monte Carlo permutation sampling with optional
  performance-based or marginal-based truncation, Welford running mean and
  variance, and per-run truncation diagnostics.
- `gshap_shapley` — Gradient Shapley: one gradient step per added point, with
  `theta_0` randomised per permutation exactly as in the paper.
- `scan_permutation` — the shared primitive: one ordering, `n + 1` value
  evaluations, one unbiased marginal sample per player.
- `DictCache` / `CachedValueFunction` — coalition memoisation (sqlite-backed
  version lands in Phase 3).

## Correctness strategy

1. **An oracle, not a vibe.** `exact_shapley` enumerates every coalition. Every
   estimator is compared against it on small games.
2. **Two independent definitions.** Exact values are checked against both the
   subset-weight formula and a direct average over all `n!` orderings.
3. **Axioms as tests.** Efficiency, symmetry, null player, additivity.
4. **Determinism as a contract.** Permutation `k` draws from
   `SeedSequence(entropy=seed, spawn_key=(k,))`, so worker count cannot change a
   value. Tested bit-for-bit.

## Honest limits

- **Exact only for `n <= 16`.** Beyond that, `2^n` is not a budget, it is a joke.
- **TMC is CPU-bound on retraining.** There is no GPU path and no parallel
  worker pool yet (Phase 3). It is meant for hundreds to thousands of rows.
- **G-Shapley is biased twice**: one gradient step is not a retrain, and the
  baseline is `V(theta_0)` for a *fresh random* `theta_0`, not `V(empty)`. It
  reports its own bias diagnostics and does not claim the efficiency axiom.
- **Truncation biases values downward** (the tail is forced to zero). It is
  opt-in, and `truncation_rate` / `mean_prefix_fraction` are reported every run.
- **No KNN-Shapley yet.** That is Phase 2.

## Design rules

- One execution path: CLI and HTTP both call the same runner. A second code path
  is a second set of bugs, and the determinism contract would stop covering it.
- `nu(())` is always evaluated, never assumed to be zero.
- Value functions receive subsets in scanning order, so they must be
  order-insensitive. This is documented in `dshap.value`.
- No silent fallbacks: an unsupported option raises with a message naming the
  phase that will implement it.

## Prior art

Three reference projects were studied as black boxes and are credited in
[NOTICE](NOTICE): the authors' original implementation, `opendataval` and
`pyDVL`. No code is copied — `pyDVL` is LGPL-3.0, so derivation would change
this project's licence obligations. The clean-room rule and the black-box
benchmark protocol are in [docs/PRIOR_ART.md](docs/PRIOR_ART.md).

## References

- Ghorbani, Zou. *Data Shapley: Equitable Valuation of Data for Machine
  Learning.* ICML 2019. [arXiv:1904.02868](https://arxiv.org/abs/1904.02868)
- Jia et al. *Efficient Task-Specific Data Valuation for Nearest Neighbor
  Algorithms.* VLDB 2019. [arXiv:1908.08619](https://arxiv.org/abs/1908.08619)

Algorithm definitions and citations are in [NOTICE](NOTICE); no upstream code
was copied.

## Licence

MIT.
