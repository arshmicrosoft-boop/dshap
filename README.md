# dshap-engine

**Data Shapley valuation that can be verified, reproduced, and paid out.**

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-2ea44f)
![Tests](https://img.shields.io/badge/tests-189%20passing-2ea44f)
![Typing](https://img.shields.io/badge/mypy-strict-4B8BBE)
![Status](https://img.shields.io/badge/status-alpha-orange)

**In three lines**

1. **Value every row.** An exact oracle for small games; TMC, G-Shapley and
   `O(N log N)` KNN-Shapley for real ones.
2. **Prove it.** The same seed is bit-identical for 1 or 12 workers, resume
   equals an uninterrupted run, and every job ends in a Merkle-committed manifest.
3. **Act on it.** `dshap prune` removes toxic rows, and a measured benchmark
   shows validation accuracy rising while the training set shrinks.

`dshap-engine` is an independent, clean-room implementation of Data Shapley: a
way to assign a principled price to every row of a training dataset. It ships an
exhaustive oracle, four estimator families, deterministic parallel execution,
crash-safe resume, a local HTTP API, and a canonical Merkle-committed payout
manifest.

It is built by a 14-year-old engineer, but the age is not the argument. The
argument is the test suite, the determinism contract, and the fact that every
approximation to a well-defined game is checked against brute force.

> **One sentence:** Data Shapley answers “what is this row worth?”; this project
> answers “how do you know, how do you reproduce it, and how do you pay it out?”

### Headline result: negative-Shapley rows are usually the noise

Synthetic 3-class dataset, 2,000 training rows, 20% corrupted labels, exact
KNN-Shapley (`k=10`), 500 clean held-out queries, seed 0. Remove the lowest-φ
rows first, then compare with removing the same number at random:

| Rows dropped | Rows left | Lowest-φ accuracy | Random-drop accuracy |
|---:|---:|---:|---:|
| 0% | 2,000 | 0.9740 | 0.9740 |
| 10% | 1,800 | 0.9780 | 0.9712 |
| 20% | 1,600 | **0.9820** | 0.9660 |
| 30% | 1,400 | 0.9820 | 0.9664 |
| 40% | 1,200 | 0.9860 | 0.9564 |

At 20% removal the model is **more accurate on 20% less data**, while random
removal loses accuracy. 381 of the 400 corrupted rows have negative Shapley
value. These are measured numbers from `benchmarks/results/pruning_lift.json`,
not a projection; reproduce them with:

```bash
uv run python benchmarks/pruning_lift.py --json benchmarks/results/pruning_lift.json
```

---

## Contents

1. [Overview](#1-overview)
2. [Mathematics](#2-mathematics)
3. [Architecture](#3-architecture)
4. [Features](#4-features)
5. [Usage](#5-usage)
6. [Benchmarks and correctness](#6-benchmarks-and-correctness)
7. [Security and production readiness](#7-security-and-production-readiness)
8. [Vision, limits and project](#8-vision-limits-and-project)

---

## 1. Overview

### 1.1 The problem

Data is the most valuable input to modern machine learning and the least
measurable. A dataset has a size, a schema, and a license, but no answer to the
question a buyer actually asks:

> If I remove this row, or add that one, how much does the model improve or
> degrade?

Data Shapley answers that question with the Shapley value from cooperative game
theory. Treat the rows as players, treat the validation score of a model trained
on a subset as the payoff of a coalition, and compute each row's average marginal
contribution over every possible coalition. The result satisfies efficiency,
symmetry, null-player, and additivity — and those four axioms uniquely determine
it. There is no knob to tune and no alternative definition that satisfies all
four.

The catch is cost: exact computation requires `2^n` model retrains. That is why
practical systems use Monte Carlo approximations. Approximations are easy to
write and hard to trust. This project exists to close that gap.

### 1.2 The answer

`dshap-engine` is built around five commitments:

| Commitment | What it means in practice |
|---|---|
| **Oracle-backed correctness** | TMC and KNN are compared to exhaustive enumeration on games small enough to solve exactly; G-Shapley is explicitly labelled a biased heuristic. |
| **Determinism as a contract** | The same seed produces bit-identical output for `workers=1` and `workers=12`, and a resumed run equals an uninterrupted one. |
| **One execution path** | CLI, HTTP, and library calls all reach `jobs.run_job`; transports only validate and serialise. |
| **Fail-closed security** | Loopback by default, whitelisted models only, path containment, admission control before training. |
| **Verifiable settlement** | Every run produces a canonical, Merkle-committed manifest whose payouts can be recomputed offline. |

### 1.3 What this is not

- **Not a blockchain project.** There are no smart contracts. A deterministic
  document that any party can verify offline is the settlement primitive.
- **Not a leaderboard model.** The bundled `ridge` and `centroid` models exist to
  make the valuation game concrete and deterministic, not to win benchmarks.
- **Not a wrapper.** No code is copied from `amiratag/DataShapley`,
  `opendataval`, or `pyDVL`. The algorithms are implemented from the papers.
- **Not a claim of external parity.** The black-box parity protocol is documented
  but not yet executed. See [docs/PRIOR_ART.md](docs/PRIOR_ART.md).
- **Not “production-ready” in the sense of a 1.0 SLA.** It is production-minded
  and alpha. Section 7.2 lists exactly what remains.

### 1.4 Design principles

1. **Correctness before speed.** A fast wrong number is worse than a slow right
   one.
2. **One execution path.** A second estimation loop is a second set of bugs.
3. **Determinism is a feature, not a footnote.** Worker count is a scheduling
   detail, never a mathematical parameter.
4. **No silent fallbacks.** Unsupported options raise with a message naming what
   is missing.
5. **Honest numbers.** Measured benchmarks state the machine. Unmeasured claims
   are labelled as unmeasured.
6. **Fail closed.** If the engine cannot prove it is safe, it refuses.

---

## 2. Mathematics

This section is the specification of record. If the code and this section
disagree, one of them is a bug — and the tests decide which. The longer
derivation lives in [docs/MATH.md](docs/MATH.md).

Notation:

| Symbol | Meaning |
|---|---|
| $D = \lbrace 0,\dots,n-1\rbrace$ | The dataset, viewed as a set of players. |
| $\nu(S)$ (`nu` in code) | Value of coalition $S \subseteq D$. |
| $\varphi_i$ (`phi` in code) | Shapley value of player $i$. |
| $\pi$ | A uniformly random ordering of $D$. |
| $P_\pi(i)$ | Players that appear before $i$ in $\pi$. |
| $\mathbf{1}[\cdot]$ | Indicator: 1 if true, 0 otherwise. |
| $\binom{a}{b}$ | Binomial coefficient. |

### 2.1 The cooperative game

A valuation problem is a set function

$$
\nu : 2^{D} \to \mathbb{R}
$$

with two non-negotiable contract rules:

1. **$\nu(\emptyset)$ is evaluated, never assumed to be zero.** The empty
   coalition is a real data point: a model with no training data. For the
   tabular task it is defined as accuracy `0.0`; for KNN it is `0.0` because no
   neighbour exists.
2. **$\nu$ is order-insensitive.** $\nu([2,0]) = \nu([0,2])$, because the engine
   hands subsets over in scan order. Implementations that depend on order are
   rejected by the contract, not silently normalised.

For tabular data:

$$
\nu(S) = \operatorname{accuracy}\left(
  \operatorname{fit}(X_S, y_S),\thinspace X_{\mathrm{val}},\thinspace y_{\mathrm{val}}
\right)
$$

where `fit` is one of the whitelisted deterministic models. For KNN-Shapley:

$$
\nu(S)
= \frac{1}{M} \sum_{q=1}^{M} \frac{1}{K}
  \sum_{k=1}^{\min(K,\lvert S\rvert)}
  \mathbf{1}\left[\thinspace y_{\alpha_k(S,q)} = y_q \thinspace\right]
$$

where `α_k(S, q)` is the `k`-th nearest training point to query `q` among the
points in `S`, and `M` is the number of queries.

**Why a set function matters.** The Shapley axioms apply to games, not to
pipelines. If training is stochastic, `ν` is a random variable and the “Shapley
value” is a random variable too. This engine uses deterministic models and
explicit seeds so that `φ` is a property of the data and the model, not of the
run.

### 2.2 The Shapley value: three equivalent definitions

**Subset form.** The value of player `i` is its weighted average marginal
contribution over all coalitions that do not contain it:

$$
\varphi_i
= \sum_{S \subseteq D \setminus \lbrace i\rbrace}
  \frac{\lvert S\rvert!\thinspace(n-\lvert S\rvert-1)!}{n!}
  \Bigl(\nu(S \cup \lbrace i\rbrace) - \nu(S)\Bigr)
$$

**Binomial form.** The same expression, written with a binomial coefficient:

$$
\varphi_i
= \frac{1}{n} \sum_{S \subseteq D \setminus \lbrace i\rbrace}
  \frac{\nu(S \cup \lbrace i\rbrace) - \nu(S)}
       {\binom{n-1}{\lvert S\rvert}}
$$

The equivalence is the identity

$$
\frac{\lvert S\rvert!\thinspace(n-\lvert S\rvert-1)!}{n!}
= \frac{1}{n\thinspace\binom{n-1}{\lvert S\rvert}}
$$

**Permutation form.** Average the marginal contribution of `i` over uniformly
random orderings:

$$
\varphi_i
= \mathbb{E}_{\pi}\left[
  \nu(P_\pi(i) \cup \lbrace i\rbrace) - \nu(P_\pi(i))
\right]
$$

**Why the forms agree.** Fix a coalition `S` of size `s` that does not contain
`i`. In a uniformly random ordering, the event “exactly the players in `S` come
before `i`” has probability

$$
\frac{s!\thinspace(n-s-1)!}{n!}
$$

because the `s` members of `S` can be arranged in `s!` ways, the `n − s − 1`
non-members can be arranged in `(n − s − 1)!` ways, and `i` sits immediately
after them. Summing over all `S` gives the subset form. The permutation form is
the one the Monte Carlo estimators use, because it turns a sum over `2^n`
coalitions into an average over orderings.

**Exact implementation.** `dshap.exact.exact_shapley` implements the subset form.
`tests/test_axioms.py` checks it against a direct average over all `n!` orderings
for small `n`. Two formulas, one answer, or the test fails.

### 2.3 Axioms and uniqueness

| Axiom | Formal statement | Consequence |
|---|---|---|
| **Efficiency** | $\sum_i \varphi_i = \nu(D) - \nu(\emptyset)$ | The whole value is distributed; nothing is created or destroyed. |
| **Symmetry** | If $\nu(S \cup \lbrace i\rbrace) = \nu(S \cup \lbrace j\rbrace)$ for every $S \subseteq D \setminus \lbrace i,j\rbrace$, then $\varphi_i = \varphi_j$. | Interchangeable rows get equal prices. |
| **Null player** | If $\nu(S \cup \lbrace i\rbrace) = \nu(S)$ for every $S$, then $\varphi_i = 0$. | A row that never changes the score is worthless, not “approximately worthless”. |
| **Additivity** | $\varphi(\nu + \mu) = \varphi(\nu) + \varphi(\mu)$ | Valuing two games and adding is the same as valuing their sum. |

Shapley (1953) proved that these four axioms **uniquely** determine `φ`. That is
the reason this project does not invent an attribution heuristic: any method
that satisfies the axioms *is* the Shapley value, and any method that does not is
answering a different question.

The axioms are tested directly, not inferred from the implementation:

- `test_efficiency_holds`
- `test_symmetric_players_get_equal_values`
- `test_null_player_gets_zero`
- `test_additivity_of_the_exact_estimator`

### 2.4 The exact oracle

`exact_shapley` enumerates every coalition mask `0 … 2^n − 1`:

1. Evaluate `ν` for every mask. `ν(∅)` is mask `0`; `ν(D)` is mask `2^n − 1`.
2. Precompute the coalition size of every mask.
3. Precompute the weight $w(s) = \frac{s!\thinspace(n-1-s)!}{n!}$ for each size $s < n$.
4. For each player $i$, sum
   $w(\lvert S\rvert)\thinspace\bigl(\nu(S \cup \lbrace i\rbrace) - \nu(S)\bigr)$ over masks
   without bit $i$.
5. Report
   $\text{efficiency_residual} = \lvert\sum_i \varphi_i - (\nu(D) - \nu(\emptyset))\rvert$.

Cost:

| Resource | Complexity |
|---|---|
| `ν` evaluations | `2^n` |
| Arithmetic | `O(n 2^n)` |
| Memory | `O(2^n)` (values, masks, counts, weights) |

The default gate is `n ≤ 16`, which is 65,536 coalitions. Above that the
function raises and points at `tmc_shapley`; it never silently switches to an
approximation. The oracle is deliberately the simplest correct implementation
possible. Cleverness here would defeat its purpose.

### 2.5 Truncated Monte Carlo (TMC-Shapley)

Algorithm 1 of Ghorbani & Zou (2019).

**One permutation.** Draw `π` uniformly. Walk the ordering and define

$$
X_i(\pi) = \nu(P_\pi(i) \cup \lbrace i\rbrace) - \nu(P_\pi(i))
$$

for each player. The empty coalition is evaluated once per run; one pass then
costs `n` value-function evaluations and produces one sample of every player's
marginal (`n + 1` if you count `ν(∅)`).

**Estimator.** For `T` independent orderings:

$$
\hat{\varphi}_i = \frac{1}{T} \sum_{t=1}^{T} X_i(\pi_t)
$$

**Unbiasedness.** By linearity of expectation and the permutation form,

$$
\mathbb{E}[\hat{\varphi}_i]
= \mathbb{E}_{\pi}[X_i(\pi)]
= \varphi_i
$$

so TMC without truncation is unbiased for the exact Shapley value.

**Telescoping and efficiency.** For any fixed ordering, the marginals telescope:

$$
\sum_i X_i(\pi) = \nu(D) - \nu(\emptyset)
$$

Therefore the sample mean satisfies efficiency *exactly*, up to floating-point
rounding, even though individual values are random. Randomness changes the
variance, not the sum. This is tested as
`test_untruncated_efficiency_residual_is_zero`.

**Variance and standard error.** With Welford's online algorithm, no
`T × n` matrix is stored:

$$
\begin{aligned}
\delta &= x - \mu \\
\mu &\leftarrow \mu + \delta / t \\
M_2 &\leftarrow M_2 + \delta\thinspace(x - \mu) \\
\mathrm{se}_i &= \sqrt{\frac{M_{2,i}}{(T-1)\thinspace T}}
\end{aligned}
$$

Memory is `O(n)` instead of `O(T n)`. The per-player standard error is reported
on every result, and `estimator.py` provides normal-approximation confidence
intervals and split-half rank stability.

**Diagnostics.** Every run reports:

- `truncation_rate`: fraction of permutations that stopped early;
- `mean_prefix_fraction`: average fraction of the dataset scanned;
- `efficiency_residual`: `|Σφ̂ − (ν(D) − ν(∅))|`;
- `nu_empty`, `nu_full`: the two endpoints, measured rather than assumed.

### 2.6 Truncation: what it buys and what it costs

Two policies are implemented; both are opt-in, and the default is `none`.

**Performance truncation** (Ghorbani & Zou, Algorithm 1). Stop at the first
prefix `S_k` with

$$
\nu(S_k) \ge \nu(D) - \varepsilon
$$

and credit every remaining player zero. The intuition is that once the model is
within `ε` of its full-data score, the rest of the ordering cannot matter much.

**Marginal truncation.** Stop after `patience` consecutive marginals below `ε`.
This is a heuristic for “the ordering has stopped producing useful signal”; it
has no efficiency guarantee.

**The honest bias statement.** Truncation changes the estimand. For a truncated
permutation the total credited value is

$$
\nu(S_{\mathrm{stop}}) - \nu(\emptyset)
$$

rather than `ν(D) − ν(∅)`. Performance truncation guarantees
`ν(S_stop) ≥ ν(D) − ε`, so the aggregate can lose at most `ε` per permutation
(and can exceed the full value if the prefix overshoots). **Individual player
values can move either way**: a truncated player is credited zero, which may be
above or below its true marginal. There is no per-player sign guarantee.
Marginal truncation has no such bound at all.

That is why truncation is off by default, why the rate is reported, and why the
manifest records the truncation policy. It is a speed/bias trade-off, not a free
lunch.

### 2.7 Gradient Shapley (G-Shapley)

Algorithm 2 of Ghorbani & Zou (2019). Replace “retrain on the subset” with a
single gradient step per added point:

```
θ_0 ~ random initialisation
for j = 1 … n:
    θ_j = θ_{j−1} − α · ∇ℓ(π_j; θ_{j−1})
    φ_{π_j} += V(θ_j) − V(θ_{j−1})
```

Average over permutations. G-Shapley is cheap: one gradient step and one score
evaluation per player, instead of a full retrain.

It is also biased, and the biases are stated rather than hidden:

1. **One gradient step is not a retrain.** The “value of a subset” is
   path-dependent, so there is no fixed set function `ν` for which this is the
   Shapley value.
2. **The baseline is `V(θ_0)`, not `ν(∅)`.** `θ_0` is freshly randomised per
   permutation, so `Σφ` estimates `E[V(θ_n) − V(θ_0)]`, not
   `ν(D) − ν(∅)`. The efficiency axiom does not hold with respect to the empty
   coalition.
3. **The random baseline adds variance.** Two permutations start from different
   points, which is intentional in the paper but makes the estimator noisier.

`gshap.py` reports `mean_initial_score`, `mean_final_score`, and the residual as
diagnostics. G-Shapley is a cheap screening column, not a settlement primitive.

### 2.8 KNN-Shapley

Jia et al. (2019), Theorem 1. For one query `(x_test, y_test)`:

$$
\nu(S) = \frac{1}{K} \sum_{k=1}^{\min(K,\lvert S\rvert)}
  \mathbf{1}\left[\thinspace y_{\alpha_k(S)} = y_{\mathrm{test}} \thinspace\right]
$$

where `α_k(S)` is the `k`-th nearest training point to the query among `S`.

**Why the denominator is `K`, not `min(K, |S|)`.** The denominator fixes the
scale: every coalition is scored out of the same `K` slots. A subset smaller
than `K` is not rescaled to “100% of its own neighbours”; unfilled slots count as
incorrect. This is what makes the marginal contributions telescope into a closed
recurrence, and it is the utility for which Theorem 1 is stated. Using
`min(K, |S|)` would produce a different game and different values.

**Sorted recurrence.** Sort the training points by distance to the query:
`α_1, …, α_N`. For `N ≥ K`:

$$
\begin{aligned}
s_{\alpha_N} &= \frac{\mathbf{1}[y_{\alpha_N} = y_{\mathrm{test}}]}{N}, \\
s_{\alpha_i} &= s_{\alpha_{i+1}}
  + \Bigl(\mathbf{1}[y_{\alpha_i} = y_{\mathrm{test}}]
           - \mathbf{1}[y_{\alpha_{i+1}} = y_{\mathrm{test}}]\Bigr)
    \frac{\min(K,i)}{K\thinspace i}, \\
\varphi_{\alpha_i} &= s_{\alpha_i}.
\end{aligned}
$$

for `i = N − 1, …, 1`. No binomial coefficients appear, so overflow at
`N = 10^6` is structurally impossible.

**Boundary cases.**

- `N = K`: the ratio `min(K, i)/i` is `1` for every `i ≤ N`, and the recurrence
  reduces to the additive case. It is still exact.
- `N < K`: no point is ever pushed out of the neighbourhood, so `ν` is additive:

$$
\nu(S) = \frac{1}{K} \sum_{i \in S} \mathbf{1}[y_i = y_{\mathrm{test}}],
\qquad
\varphi_i = \frac{1}{K}\thinspace\mathbf{1}[y_i = y_{\mathrm{test}}]
$$

Averaged over `M` queries:

$$
\varphi_i = \frac{1}{M K} \sum_{q=1}^{M} \mathbf{1}[y_i = y_q]
$$

The implementation computes this from class counts, not by enumerating subsets.
The recurrence is **not** used for `N < K`: it violates efficiency there (for
`N=2, K=3` it gives `Σφ = 0.667` against `ν(D) = 0.333`).

**Multi-query.** The value of a coalition is the mean over queries. Shapley is
additive, so the per-query values are averaged:

$$
\varphi_i = \frac{1}{M} \sum_{q=1}^{M} \varphi_i^{(q)}
$$

**Vectorised evaluation.** For a batch of `B` queries, the implementation:

1. computes squared distances with the expansion
   $\lVert x-q\rVert^2 = \lVert x\rVert^2 - 2x\cdot q + \lVert q\rVert^2$
   (never ranks by raw dot product, which is only equivalent when all norms are
   equal);
2. performs one stable `argsort` per query;
3. builds the indicator vector `1[y = y_q]`;
4. evaluates the recurrence as a reverse cumulative sum of
   `(ind_i − ind_{i+1}) · min(K, i)/(K i)`;
5. scatters the per-sorted-position values back to training indices with
   `bincount`.

Cost:

| Resource | Complexity |
|---|---|
| Time | `O(M N log N)` for `M` queries and `N` training rows |
| Memory | `O(N B)` for query batch `B` |
| Peak estimate | `N · B · (itemsize + 37)` bytes |

The 37 bytes/cell is a conservative accounting: `int64` argsort (8) + `int32`
gather order (4) + `bool` indicator (1) + three `float64` buffers (24). The
default similarity dtype is `float32`; `float64` is available when near-ties
matter.

**Verification.** The recurrence is checked against brute-force enumeration over
`N = 2 … 7`, `K = 1, 2, 3, 5`, with absolute tolerance `1e-10`. It is also
checked against the generic permutation engine on the same utility for
`N = 8, 10, 12`, against per-query efficiency, and against itself under
different batch sizes. In the validated range the observed error is `0.0` at the
test tolerance.

**Diagnostics.** KNN reports the measured full-coalition utility
$$
\nu(D) = \frac{1}{M} \sum_{q=1}^{M} \frac{1}{K} \sum_{k \le K}
\mathbf{1}[y_{\alpha_k} = y_q]
$$
(the `nu_full` field), not an assumed endpoint. The efficiency residual is then
$\lvert\sum_i \varphi_i - \nu(D)\rvert$, and $\nu(\emptyset) = 0$ is stated
rather than inferred. This matters because an earlier version reported
a hardcoded residual of `0.0`, which was a claim, not a measurement.

**Monte Carlo fallback.** `dshap.knn.mc` builds the same utility as a plain
`ValueFunction` and runs the generic permutation sampler on it. It is not a
speed-up — the recurrence is already `O(N log N)` per query — it is an
independent estimator used to cross-check the recurrence on datasets larger than
brute-force enumeration can reach.

### 2.9 Determinism

The contract is:

```
SeedSequence(entropy=base_seed, spawn_key=(k,)) → PCG64 → ordering k
```

Permutation `k` depends only on `(base_seed, k)`. Derivation is `O(1)` and
independent of execution order. Therefore:

- **Worker count cannot change a value.** Workers compute per-permutation
  marginals and ship them back; the parent applies Welford's recurrence in
  ascending permutation index.
- **Resume equals an uninterrupted run.** An interrupted run replays the
  checkpointed permutations and recomputes `k ≥ checkpoint` from the same
  streams.
- **Linux and Windows agree.** `PCG64` and `SeedSequence` are
  platform-independent, and cache/checkpoint encodings are explicitly
  little-endian.

No module touches the global NumPy random state.

**Checkpoint format.** `runner.py` writes an append-only binary log:

```
magic "DSHCK1\0\0" | int64 n
record: int64 k | int64 n | int64 truncated | int64 prefix_len | n × float64
```

A short trailing record is discarded on load — exactly what a killed process
leaves behind — and the file is truncated to the last complete record before the
next append. Truncating matters: appending after a partial tail would misalign
every later record and the next load would silently decode garbage as marginals.
Malformed headers (negative permutation index, duplicate index, or a
`prefix_len` outside `[0, n]`) are rejected rather than trusted. The record size
is fixed, so a torn write cannot be mistaken for a valid one.

**KNN caveat.** KNN batching changes floating-point summation order. A fixed
batch size is part of the run configuration and repeated runs are bit-identical;
different batch sizes are numerically equivalent (`1e-12` in tests) but not
necessarily bit-identical. The manifest records the batch size in the
diagnostics.

### 2.10 The coalition cache

Retraining on a coalition is the expensive operation, and permutation sampling
revisits coalitions constantly. The cache is exact memoisation, not an
approximation.

Key construction:

```
subset_key(S)   = little-endian int64 bytes of sorted(S)
namespace       = SHA256(canonical_json(config))
cache_key(S)    = SHA256(namespace_digest || subset_key(S))
```

`config` includes the estimator, input file SHA-256 digests, label and feature
columns, model and `alpha`, validation fraction, and seed. For KNN it also folds
in `k` and `max_queries`, because both change the game; those fields are `None`
for tabular estimators, so a tabular cache is not fragmented by irrelevant
parameters. It deliberately **excludes `n_permutations`**, because the value of a
coalition does not depend on how many orderings will eventually be sampled.

The SQLite store uses WAL mode and batched commits (`commit_every=256`), because
an fsync per coalition would dominate runtime. A shared cache is only used with
`workers=1`; a live SQLite connection is not safely picklable across processes.

### 2.11 The payout manifest

A manifest is the settlement primitive. It is deliberately not a smart contract:
it has no runtime, and any party can recompute every byte and every proof
offline.

**Row identity.**

- CSV: `SHA256(canonical_json({column: raw_string_value, …}))` over all columns.
  Re-quoting, changing line endings, or re-wrapping a record does not change the
  identity. Textual numeric formatting is identity-bearing (`"1.50"` and
  `"1.5"` are different records), because the parser does not invent a numeric
  normal form.
- Embeddings:
  `SHA256(label_utf8 || 0x00 || float64_le(vector))`. Vectors are stored as
  `float64` regardless of input dtype, so identity is defined on the expanded
  values.

**Merkle commitment (RFC 6962).**

```
leaf(record) = SHA256(0x00 || row_sha256_bytes)
node(l, r)   = SHA256(0x01 || l || r)
```

The tree splits at the largest power of two strictly below the leaf count,
matching Certificate Transparency. An empty tree uses `SHA256("")`; a single
leaf is its leaf hash. Rows are sorted by `row_id` before the root is computed,
so input order and completion order cannot change the commitment.

An inclusion proof is the list of sibling hashes with their side. Verification
recomputes the path from the leaf to the root; any tampering fails.

**Canonical JSON.** Sorted keys, no whitespace, ASCII only, floats formatted with
`format(x, ".17g")`, negative zero normalised, NaN and infinity rejected. The
manifest body includes `self_sha256`, the SHA-256 of the canonical body with that
field removed. `verify_manifest` recomputes the self-hash, the Merkle root, every
row, and the payout arithmetic.

**Value to payout.** Shapley values can be negative; payouts cannot. Two
policies:

| Policy | Transform | Property |
|---|---|---|
| `shift` (default) | `φ' = φ − min(min(φ), 0)` | Scalar shift; all pairwise differences preserved. |
| `clamp` | `φ' = max(φ, 0)` | Every negative contributor hits the same floor. |

`drop` was removed because it is numerically identical to `clamp`; two names for
one transform is a bug waiting to happen.

The manifest always reports

```
value_destroyed = Σ min(φ_i, 0)
```

because “how much validation value this data destroyed” is a number a buyer
needs, not a footnote.

**Integer apportionment.** Payouts are integer basis points summing to exactly
`10000`, by largest remainder:

```
raw_i = φ'_i / Σφ' · 10000
bps_i = floor(raw_i)
dust  = 10000 − Σ bps_i
```

Distribute `dust` one point at a time to the largest fractional remainders, ties
broken by `row_id`. The result is stable under input order, and each row's
payout differs from its exact quota by less than one basis point. If
`Σφ' = 0`, the builder fails; it never invents an equal split.

**What a manifest proves.** Internal consistency: this body, these row hashes,
this payout split, this policy. Verification recomputes the self-hash, the Merkle
root, the integer apportionment, and the `phi_sum` / `value_destroyed` totals with
`rel_tol=1e-12, abs_tol=1e-12` — NumPy's default tolerance is far too loose for a
settlement artifact. It does **not** prove that a row hash corresponds to the
dataset a buyer intended. That check requires the source file and is done by
recomputing row hashes from it.

**Verification is not optional.** Reusing a completed job and serving an inclusion
proof both call `verify_manifest` before trusting the artifacts. A job row that
says `completed` is not evidence that the bytes on disk are intact.

### 2.12 The models

The model surface is a closed set of two deterministic implementations. This is a
security decision as much as a scope decision: “load this pickle” is an RCE with
extra steps.

**Ridge (one-vs-rest least squares with L2).** With design matrix
`X̃ = [X, 1]`, one-hot targets `Y`, and penalty `α` on the feature weights only
(the intercept is not penalised):

```
W = argmin_W ‖X̃W − Y‖² + α‖W_{1:d}‖²
  = (X̃ᵀX̃ + αI_d)⁻¹ X̃ᵀY
```

Predictions are `argmax([Q, 1] W)`. The implementation uses `lstsq` on the Gram
system so a rank-deficient coalition (for example, one constant feature) still
has a defined answer. A class absent from the coalition has a zero target column
and therefore a zero score, and zero can beat genuinely negative scores for a
present class; absent classes are masked to `−∞` so the model never predicts a
label it has not seen. Labels outside `[0, n_classes)` are rejected. Determinism
is structural: there is no randomness in the fit.

*Honest numerical note:* solving the normal equations squares the condition
number. For the small feature dimensions this engine targets, that is
acceptable; a future version can use QR or SVD for better conditioning.

**Centroid.** The class mean is `μ_c`; the score is `−‖q − μ_c‖²`; the prediction
is the `argmax`. A class absent from a coalition gets centroid `+∞`, so its score
is `−∞` and it is never predicted. There is no fitting and therefore no fitting
variance.

**Empty coalition.** `ν(∅) = 0.0`. That is a real score: a model with no training
data can only guess, and the engine refuses to pretend the guess is a fitted
model.

### 2.13 Ingestion and splits

**CSV.** Numeric feature columns plus one label column. Non-numeric values,
non-finite values (`nan`, `inf`, `-inf`), missing fields, extra fields, and
duplicate column names are rejected with a line number; there is no imputation,
because filling a missing value silently would change the game being valued. Row
ids are `row-000000` style; labels are encoded in sorted unique order.

**Embeddings.** A `.npy` matrix of shape `(n, d)` with at least two rows and one
feature, and labels from `.npy` or a text file. Non-finite values are rejected.
Row ids are stable and content hashes are defined as above.

**Split.** With `n` rows and validation fraction `f`:

```
v = clip(round(n · f), 1, n − 1)
order = default_rng(seed).permutation(n)
validation = sorted(order[:v])
training   = sorted(order[v:])
```

The split is a seeded uniform permutation, **not stratified**. That is stated
because class balance materially changes valuation numbers. Both sides preserve
original row order, and both sides carry their original row ids and hashes.

**Job identity.** `JobSpec.config_hash()` folds in the resolved absolute paths
and the SHA-256 of every input file. Submitting the same request twice returns
the same job; editing a file creates a new one.

### 2.14 Admission control

Admission is checked before any training. The estimates are conservative, not
measurements.

**Tabular:**

```
bytes ≈ (3 + 2 · workers) · n_rows · dim · 8   # parent frame + per-worker splits
      + (dim + 1)² · 8                          # ridge Gram system
      + n_train · (dim + 1) · 8                 # design matrix
      + n_train · n_classes · 8                 # one-hot targets
      + n_queries · n_classes · 8               # score block
      + 16 MiB                                  # working margin
```

`workers` is `1` for exact/tabular and the configured worker count for TMC, so a
12-worker job is not admitted under a single-worker estimate. `n_classes` is the
number of distinct labels in the input, not a constant.

**KNN:**

```
base       = (n_train + n_queries) · dim · 8
per_query  = n_train · 45                # conservative bytes per query cell
estimate   = base + n_train · batch · 45
```

The engine's own `estimated_peak_bytes` is
`n_train · batch · (itemsize + 37)` on the recurrence branch, where 37 is the
per-cell accounting from Section 2.8. Admission uses 45 to leave headroom.

**Caps.** `DSHAP_MAX_MEMORY` (default 60% of physical RAM) and
`DSHAP_MAX_ROWS` (default 1,000,000). A job over budget is rejected with an
explanation before a single model is fit. An OOM kill halfway through a long run
is a worse outcome than a fast rejection.

### 2.15 Numerical policy

| Decision | Rationale |
|---|---|
| `float64` for accumulation, means, variances | Shapley values are small differences of scores; `float32` accumulation loses them. |
| `float32` for KNN similarity ranking by default | Ranking is decided by orders of magnitude, not the eighth decimal; halves memory. `float64` is available. |
| `format(x, ".17g")` in manifests | 17 significant digits round-trip a `float64`; the committed bytes cannot drift through a parser. |
| Negative zero normalised to `0` | `-0.0` and `0.0` must not produce different hashes. |
| Non-finite floats rejected in JSON | NaN/Infinity are not valid JSON and make hashes platform-dependent. |
| Absolute tolerances in tests | `pytest.approx` defaults are relative and hide small-value errors badly. |
| No global NumPy random state | Every stream is derived from `(seed, k)`; global state is a determinism leak. |
| Atomic writes | A crash must not leave a half-written manifest that looks valid. |

---

## 3. Architecture

### 3.1 Layering

```
        CLI (argparse)          HTTP API (FastAPI)          library
                 \                    |                       /
                  \                   |                      /
                   +-------- jobs.run_job(spec) -------------+
                                     |
                              jobs.execute(spec)
                                     |
            +------------------------+------------------------+
            |                                                 |
       dshap.knn                                      dshap.tmc / dshap.exact
            |                                                 |
   similarity batches                              runner.iter_serial / iter_parallel
            |                                                 |
     exact recurrence                                permutation.scan_permutation
                                                              |
                                                        value.nu(subset)

  ingest (CSV / .npy) -> canonical row ids + hashes -> models.TabularTask
  results.ValuesTable -> manifest.build_manifest -> values.json + manifest.json
```

The single execution path is the point. `jobs.execute` is the only place that
decides what to compute; transports only validate input, enforce access rules,
and serialise output. If the API grew its own estimation loop, the determinism
tests would stop covering it, and determinism is a contract, not a feature.

### 3.2 Module map

| Module | Responsibility |
|---|---|
| `dshap.value` | `ValueFunction` protocol, cache protocol, canonical coalition keys |
| `dshap.exact` | exhaustive enumeration — the oracle |
| `dshap.permutation` | per-permutation seeding, ordering scan, truncation policies |
| `dshap.runner` | serial and process-pool execution, append-only checkpoints |
| `dshap.tmc` | Monte Carlo driver: Welford mean/variance, diagnostics |
| `dshap.gshap` | single-gradient-step driver |
| `dshap.knn` | exact KNN recurrence and MC fallback |
| `dshap.cache` | SQLite/WAL coalition-value cache, namespaced by configuration |
| `dshap.ingest` | CSV and `.npy` readers, canonical row hashes, deterministic splits |
| `dshap.models` | whitelisted deterministic `ridge` and `centroid` models |
| `dshap.results` | values-file schema, atomic writes |
| `dshap.prune` | explicit keep masks, filtered datasets, pruning reports |
| `dshap.manifest` | canonical JSON, Merkle tree/proofs, payout apportionment |
| `dshap.jobs` | `JobSpec`, job store, admission, `execute`, `run_job`, artifacts |
| `dshap.cli` | console entry point |
| `dshap.api` | FastAPI transport (optional `[api]` extra) |
| `dshap.estimator` | confidence intervals, Spearman, split-half stability |
| `dshap.games` | synthetic games used by tests and the demo |

### 3.3 Execution flow

1. A transport parses a `JobSpec`. Unknown fields are rejected, not ignored.
2. `JobSpec.config_hash()` folds in the resolved absolute input paths and the
   SHA-256 of every input file. Identical content produces the same job id;
   editing a file produces a new one.
3. `run_job` inserts the job into `jobs.db`. A completed identical job is loaded
   from disk and returned with `reused=True`; a failed job is retried; a
   `running` row left by a crash is reclaimed.
4. `execute` reads and splits the data, checks admission, runs the estimator,
   then writes `spec.json`, `values.json`, and `manifest.json` under
   `runs/<job_id>/`.
5. The manifest is built from the same values table that is written to disk;
   `dshap manifest verify` recomputes every field offline. A run that cannot
   build a manifest is a failed run.

The API serialises steps 3–4 under a global lock. That is a deliberate v1
trade-off: one heavy job at a time beats an OOM kill halfway through a long run.

### 3.4 State layout

```
$DSHAP_HOME/                   # default: ./.dshap/
  cache.sqlite                 # coalition value cache, WAL
  jobs.db                      # job specs, status, idempotency keys
  data/                        # default API data root
  runs/<job_id>/
    spec.json                  # canonical job request
    checkpoint.bin             # per-permutation checkpoint log (TMC)
    values.json                # row ids, hashes, phi, stderr, metadata
    manifest.json              # Merkle-committed payout manifest
    pruned/                    # optional: filtered data, values and prune report
      data.csv | vectors.npy
      labels.npy
      values.json
      report.json
```

`DSHAP_HOME` overrides the default. The CLI writes only under it; the API reads
only under `--data-root` and writes only under `DSHAP_HOME`.

### 3.5 Transports

| Transport | Entry point | What it may do |
|---|---|---|
| CLI | `dshap` console script | validate, call `run_job`, print/serialise |
| HTTP | `dshap.api.create_app` | authenticate, contain paths, call `run_job`, serialise |
| Library | `dshap.jobs.run_job` | call `execute` directly |

All three share `execute`, `JobSpec`, `ValuesTable`, and `build_manifest`. There
is no second estimator, no second serialiser, and no second payout policy.

---

## 4. Features

### 4.1 Phase history

| Phase | Scope | State |
|---|---|---|
| 0 | Scaffold, strict typing, CI | done |
| 1 | Exact oracle, permutation sampler, TMC-Shapley, G-Shapley | done |
| 2 | KNN-Shapley (exact `O(N log N)` + MC fallback), benchmarks | done |
| 3 | Content-addressed cache, parallel workers, checkpoint/resume | done |
| 4 | Job runner, CLI, Merkle payout manifest | done |
| 5 | Local HTTP API | done |
| 6 | Tabular + text examples, reproducible benchmark, docs | done |
| 7 | Pruning command + API, accuracy-lift benchmark | done |

### 4.2 Estimators

- **Exact Shapley** — exhaustive `2^n` enumeration; the oracle; `n ≤ 16`.
- **TMC-Shapley** — permutation sampling with optional performance or marginal
  truncation, Welford mean/variance, per-run diagnostics.
- **G-Shapley** — one gradient step per added point, randomised `θ_0`, explicit
  bias diagnostics.
- **KNN-Shapley** — exact `O(N log N)` recurrence per query, `N < K` closed form,
  multi-query averaging, deterministic query subsampling.
- **KNN Monte Carlo** — the same utility through the generic sampler, used as an
  independent cross-check.

### 4.3 Execution and state

- **Deterministic parallel workers** — `workers=1` and `workers=12` are
  bit-identical.
- **Crash-safe checkpoints** — append-only binary log; a torn trailing record is
  discarded.
- **Content-addressed jobs** — same inputs and config return the same job;
  editing a file creates a new one.
- **SQLite coalition cache** — namespaced by configuration, WAL, batched commits.
- **Admission control** — memory and row caps checked before training.
- **Atomic artifacts** — `spec.json`, `values.json`, `manifest.json`, and the
  pruning report are written through a temporary file and renamed; pruned CSVs
  are streamed row-by-row.
- **Pruning** — `dshap prune` and `POST /v1/jobs/{id}/prune` turn a valuation into
  a filtered dataset plus a report. The policy is explicit and ties are broken by
  `row_id`, so the same values file always produces the same keep mask. Source
  files are never overwritten, and a failed CSV write leaves no partial
  destination.

### 4.4 Interfaces

- **CLI** — `value knn|tmc|exact`, `prune`, `manifest build|verify|proof`,
  `cache stats`, `serve`, `demo`.
- **HTTP API** — health, submit, list, get, values, manifest, proof, prune; bearer
  auth; path containment; idempotent submission.
- **Library** — `exact_shapley`, `tmc_shapley`, `gshap_shapley`, `knn_shapley`,
  `plan_prune`, `filter_values`, `run_job`, `build_manifest`, `verify_manifest`.
- **Values file** — portable JSON with row ids, row hashes, `phi`, `stderr`, and
  provenance metadata.
- **Manifest** — canonical JSON, RFC 6962 Merkle root and proofs, integer basis
  points, self-hash.

### 4.5 Pruning

A valuation is only useful if it changes a decision. `dshap prune` makes the
decision explicit and reproducible:

```bash
dshap prune \
  --values runs/<job_id>/values.json \
  --data data.csv \
  --drop-bottom-pct 20 \
  --out-data data.pruned.csv \
  --report prune-report.json
```

Exactly one policy applies:

| Policy | Removes | Guarantee |
|---|---|---|
| `--drop-negative` (default) | `phi_i < 0` | Zero and positive rows are kept. |
| `--drop-bottom-pct PCT` | the lowest `ceil(n · PCT / 100)` rows | Exact count; ties broken by `row_id`. |
| `--threshold T` | `phi_i < T` | Inclusive threshold, stated in the report. |

The report records `rows_total`, `rows_kept`, `rows_removed`,
`removed_fraction`, `phi_sum_before`, `phi_sum_after`, `value_removed`,
`value_recovered = Σ max(−φ_removed, 0)`, and the effective `threshold`.
`value_recovered` is the headline number: how much negative contribution the
pruned rows were imposing. The filtered dataset contains the **valued rows**
(the training split); validation rows were never scored and are not included.

The API exposes the same operation as
`POST /v1/jobs/{job_id}/prune` with a body such as
`{"policy": "bottom-pct", "drop_bottom_pct": 20}`. It writes
`pruned/data.csv` (or `vectors.npy` + `labels.npy`), `pruned/values.json` and
`pruned/report.json` under the run directory.

### 4.6 What is deliberately absent

Web UI, blockchain adapters, GPU kernels, multi-tenant auth, distributed
scheduling, plugin loading of arbitrary model code. The last one is a security
decision, not a scope decision.

---

## 5. Usage

### 5.1 Install

The core library pulls NumPy only.

```bash
uv sync                     # development environment
uv sync --extra api         # + FastAPI/Uvicorn for `dshap serve`
uv sync --extra text        # + sentence-transformers for the text example
```

`import dshap` never imports FastAPI, Uvicorn, or a model download.

### 5.2 Sixty-second check

```bash
uv run dshap demo --n 8 --permutations 20000
```

Prints exact Shapley values next to their Monte Carlo estimate on a synthetic
game where every coalition is an independent uniform draw — a game with no
additive structure to exploit. The two columns should agree to roughly the
standard error, and the efficiency residual should be at machine precision.

### 5.3 CLI

KNN-Shapley over embeddings:

```bash
uv run dshap value knn \
  --data vectors.npy --labels labels.npy \
  --k 10 --validation-fraction 0.2 \
  --output values.json --manifest manifest.json
```

TMC-Shapley over a CSV:

```bash
uv run dshap value tmc \
  --data train.csv --label-column label \
  --model ridge --permutations 2000 --workers 4 \
  --truncation performance --eps 1e-3 \
  --output values.json --manifest manifest.json
```

Exact Shapley (training split must have at most 16 rows):

```bash
uv run dshap value exact \
  --data small.csv --label-column label --model centroid \
  --output values.json --manifest manifest.json
```

Manifest operations:

```bash
uv run dshap manifest verify --manifest manifest.json
uv run dshap manifest proof --manifest manifest.json --row row-000003
uv run dshap manifest build --values values.json --out manifest.json --policy clamp
```

Cache inspection:

```bash
uv run dshap cache stats
```

Prune a completed valuation and write the filtered dataset plus report:

```bash
uv run dshap prune \
  --values values.json --data train.csv \
  --drop-bottom-pct 20 \
  --out-data train.pruned.csv --report prune-report.json
```

### 5.4 HTTP API

```bash
uv sync --extra api
export DSHAP_AUTH_TOKEN=change-me            # PowerShell: $env:DSHAP_AUTH_TOKEN="change-me"
uv run dshap serve --host 127.0.0.1 --port 8787 --data-root ./data
```

```bash
curl -H "Authorization: Bearer $DSHAP_AUTH_TOKEN" \
  http://127.0.0.1:8787/health

curl -X POST http://127.0.0.1:8787/v1/jobs \
  -H "Authorization: Bearer $DSHAP_AUTH_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"estimator":"knn","data":"./data/vectors.npy","labels":"./data/labels.npy","k":10}'
```

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Version, data root, whitelisted models |
| `POST` | `/v1/jobs` | Submit (or reuse) a job |
| `GET` | `/v1/jobs` | List recent jobs |
| `GET` | `/v1/jobs/{id}` | Job record |
| `GET` | `/v1/jobs/{id}/values` | Values table |
| `GET` | `/v1/jobs/{id}/manifest` | Payout manifest |
| `GET` | `/v1/jobs/{id}/proof/{row_id}` | Merkle inclusion proof |
| `POST` | `/v1/jobs/{id}/prune` | Filter low-value rows; write dataset + report |

The API refuses to bind a non-loopback address without a token, refuses paths
outside `--data-root`, and rejects over-budget jobs before training starts.

### 5.5 Library

```python
import numpy as np

from dshap import exact_shapley, tmc_shapley, SyntheticGame
from dshap.knn import knn_shapley
from dshap.manifest import build_manifest, verify_manifest
from dshap.results import ValuesTable

game = SyntheticGame(n=8, seed=0)
exact = exact_shapley(game, 8)
mc = tmc_shapley(game, 8, n_permutations=20_000, seed=0)

print(exact.phi)
print(mc.phi, mc.stderr)

# KNN-Shapley
result = knn_shapley(
    train_vectors,
    train_labels,
    query_vectors,
    query_labels,
    k=10,
)
print(result.phi, result.branch)

# Manifest
table = ValuesTable(
    row_ids=tuple(f"row-{i:06d}" for i in range(len(result.phi))),
    row_sha256=tuple(row_hashes),
    phi=result.phi,
    stderr=np.zeros_like(result.phi),
    metadata={"run": {"estimator": "knn", "seed": 0}},
)
manifest = build_manifest(table)
verify_manifest(manifest)
```

### 5.6 Examples

```bash
uv run python examples/02_noise_detection.py
uv run python examples/03_text_embeddings_knn.py
uv run --extra text python examples/03_text_embeddings_knn.py
```

`02_noise_detection.py` corrupts four labels in a 16-row dataset and shows the
exact oracle ranking them below the clean rows. `03_text_embeddings_knn.py`
values text rows with KNN-Shapley and prints whether it used MiniLM or the
deterministic offline hashed embedding fallback.

---

## 6. Benchmarks and correctness

### 6.1 Measured KNN benchmark

`benchmarks/bench_knn.py`, Windows 11, Intel Core i5-1235U (10C/12T), 7.7 GB
RAM, Python 3.12.13, NumPy 2.5.5, `dim=32`, `queries=100`, `k=10`:

| N | seconds | rows/s | estimated peak | query batch |
|---:|---:|---:|---:|---:|
| 1,000 | 0.010 | 96,383 | 3.9 MiB | 100 |
| 5,000 | 0.046 | 109,725 | 19.6 MiB | 100 |
| 20,000 | 0.237 | 84,306 | 78.2 MiB | 100 |

Raw output: `benchmarks/results/knn.json`.

```bash
uv run python benchmarks/bench_knn.py \
  --n 1000,5000,20000 --json benchmarks/results/knn.json
```

These are wall-clock numbers on one laptop, not a scaling promise. The measured
range stops at 20k rows and 100 queries; one million rows is a different
experiment. Run the benchmark on the machine you care about.

### 6.2 Pruning lift benchmark

`benchmarks/pruning_lift.py` asks a falsifiable question: does removing
negative/low-value rows improve a model? The protocol is fixed before looking at
the result:

1. Sample 2,000 training rows from 3 Gaussian classes (`dim=8`).
2. Corrupt 20% of training labels (400 rows).
3. Score every row with exact KNN-Shapley (`k=10`, 100 clean queries used as the
   coalition utility, 500 held-out queries for evaluation).
4. Remove rows in ascending φ order and measure KNN accuracy on the held-out set.
5. Repeat with random removal of the same size, 5 seeds, as the control.

| Rows dropped | Rows left | Lowest-φ accuracy | Random-drop accuracy | Lift vs random |
|---:|---:|---:|---:|---:|
| 0% | 2,000 | 0.9740 | 0.9740 | +0.0000 |
| 5% | 1,900 | 0.9760 | 0.9704 | +0.0056 |
| 10% | 1,800 | 0.9780 | 0.9712 | +0.0068 |
| 15% | 1,700 | 0.9800 | 0.9696 | +0.0104 |
| 20% | 1,600 | **0.9820** | 0.9660 | **+0.0160** |
| 25% | 1,500 | 0.9800 | 0.9664 | +0.0136 |
| 30% | 1,400 | 0.9820 | 0.9664 | +0.0156 |
| 35% | 1,300 | 0.9800 | 0.9628 | +0.0172 |
| 40% | 1,200 | **0.9860** | 0.9564 | **+0.0296** |

The default `--drop-negative` policy removes 414 rows and scores 0.9820. Of the
400 corrupted rows, **381 have negative Shapley value** — the valuation found the
noise without being told where it was. Random removal never beats the baseline.

Raw output: `benchmarks/results/pruning_lift.json` (Windows 11, Python 3.12.13,
NumPy 2.5.5). Reproduce:

```bash
uv run python benchmarks/pruning_lift.py \
  --json benchmarks/results/pruning_lift.json
```

This is a synthetic, separable classification result. It demonstrates that the
pipeline is wired end to end; it is not evidence that every dataset improves
after pruning. Treat it as a protocol to rerun on your data, not a universal
claim.

### 6.3 Complexity

| Estimator | Time | Memory |
|---|---|---|
| Exact | `O(n 2^n)` value evaluations | `O(2^n)` |
| TMC | `O(T n)` value evaluations | `O(n)`, plus on-disk cache/checkpoint |
| G-Shapley | `O(T n)` gradient steps + scores | `O(n)` |
| KNN exact | `O(M N log N)` | `O(N B)` for query batch `B` |
| KNN MC | `O(T n)` value evaluations, each `O(\|S\| M)` | `O(N M)` for the match matrix |
| Manifest | `O(N log N)` (sort + apportionment) | `O(N)` |
| Proof | `O(log N)` verification | `O(log N)` |

### 6.4 Correctness strategy

1. **An oracle, not a vibe.** `exact_shapley` enumerates every coalition. Every
   estimator that targets a fixed game (TMC, KNN, KNN MC) is compared against it
   on small games; G-Shapley is a different, explicitly biased heuristic.
2. **Two independent definitions.** Exact values are checked against both the
   subset-weight formula and a direct average over all `n!` orderings.
3. **Axioms as tests.** Efficiency, symmetry, null player, additivity.
4. **Determinism as a contract.** Worker count and resume are tested bit-for-bit.
5. **Independent cross-checks.** The KNN recurrence is compared to brute force,
   to the generic permutation engine on the same utility, and to its own MC
   fallback.
6. **Negative tests.** Malformed inputs, path escapes, over-budget jobs, unknown
   fields, and tampered manifests must fail.
7. **Actions are reproducible.** Pruning is tested for exact drop counts,
   deterministic tie-breaks, policy exclusivity, and byte-stable reports, so the
   same values file always yields the same filtered dataset.

### 6.5 Test matrix

| Test file | What it proves |
|---|---|
| `test_axioms.py` | Efficiency, symmetry, null player, additivity |
| `test_exact.py` | Oracle correctness against the permutation definition |
| `test_permutation.py` | Seeding, ordering scan, truncation bookkeeping |
| `test_tmc.py` | Unbiasedness, efficiency residual, convergence, diagnostics |
| `test_runner.py` | Serial vs parallel identity, checkpoint replay, torn records |
| `test_gshap.py` | Algorithm shape, determinism, bias diagnostics |
| `test_knn.py` | Recurrence vs brute force, `N < K`, efficiency, batching |
| `test_cache.py` | Namespacing, hits/misses, persistence, prune |
| `test_estimator.py` | Confidence intervals, Spearman, split-half stability |
| `test_ingest.py` | Record hashing, splits, malformed CSV/embeddings |
| `test_models.py` | Whitelist, determinism, empty coalition, accuracy |
| `test_manifest.py` | Canonical bytes, Merkle proofs, payouts, tamper detection |
| `test_prune.py` | Policy exclusivity, exact drop counts, tie-breaks, filtered artifacts |
| `test_jobs.py` | Idempotency, admission, reuse verification, artifacts, worker invariance |
| `test_api.py` | Auth, containment, body limit (413), 400, 404, proof, prune |
| `test_cli.py` | End-to-end commands, prune, and non-zero exits |

**189 tests** pass locally. CI runs the same suite on Ubuntu and Windows with
Python 3.11 and 3.12.

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

`mypy` is strict, `ruff` includes `ANN`, `D`, `S`, `PTH`, and `RET`, and
`filterwarnings = ["error"]` turns deprecation warnings into failures.

---

## 7. Security and production readiness

### 7.1 Threat model and controls

| Asset | Threat | Control |
|---|---|---|
| Proprietary data | Exfiltration through path traversal | Every path is resolved and checked with `relative_to` against the data root; no string prefix checks. |
| The host | RCE through model loading | Only `ridge` and `centroid`; no pickles, import paths, or dotted class names. |
| The host | Memory exhaustion | Admission estimate before training; `DSHAP_MAX_MEMORY`; row cap. |
| The service | Unauthorised access | Loopback default; bearer token required off-loopback; `hmac.compare_digest`. |
| Results | Silent tampering | Canonical manifest with self-hash, Merkle root, and recomputed payouts. |
| Reproducibility | Worker/order drift | Counter-based seeding; fixed accumulation order; little-endian checkpoints. |
| Dependencies | Supply-chain bloat | NumPy-only core; web and text stacks behind extras. |

Full policy: [docs/SECURITY.md](docs/SECURITY.md).

### 7.2 Production readiness

This is an alpha release. “Production-minded” means the failure modes are known
and the invariants are tested; it does not mean a 1.0 SLA.

| Area | Status | Evidence | Remaining before 1.0 |
|---|---|---|---|
| Correctness | Strong | Oracle, axioms, 189 tests | External parity run |
| Determinism | Strong | Worker/resume bit-identity tests | Soak test across platforms |
| API safety | Strong | Auth, containment, admission tests | TLS/multi-tenant design |
| Data safety | Strong | Atomic writes, canonical hashes | Fuzzing of parsers |
| Packaging | Basic | `uv`, hatchling, console script | PyPI release, versioning policy |
| Observability | Basic | Diagnostics in values/manifest | Structured logs, metrics |
| Performance | Measured | KNN benchmark to 20k rows; pruning-lift study | Larger-N benchmark, profiling |
| Documentation | Strong | README, MATH, ARCHITECTURE, SECURITY, MANIFEST, PRIOR_ART | API reference |

**Before calling it 1.0:**

1. Run the black-box parity protocol against external implementations.
2. Fuzz CSV, `.npy`, manifest, and job-spec parsers.
3. Add a long-running soak test for checkpoint/resume and cache growth.
4. Publish to PyPI with a semantic-versioning and schema-migration policy.
5. Add TLS and multi-tenant identity if the API leaves loopback.
6. Benchmark at `N = 10^6` and document the memory ceiling honestly.

---

## 8. Vision, limits and project

### 8.1 Why this exists

Data has no price because contribution has no measurement. Attribution methods
exist in research papers, but the infrastructure to make them trustworthy —
reproducible runs, verified approximations, portable outputs, and a settlement
format — is missing. That is the gap this project targets.

The motive is not “build another Shapley library.” It is:

> Make data contribution measurable, reproducible, and payable.

Three consequences follow:

1. **Measurement must be auditable.** An approximation without an oracle is a
   guess with a confidence interval.
2. **Reproduction must be exact.** A payout that changes when you add workers is
   not a payout.
3. **Settlement must be portable.** A manifest that requires this codebase to
   interpret is not a settlement primitive.

### 8.2 Approximation ledger

Every approximation and every source of error, in one table:

| Feature | Exact? | What is approximated | Error / bias | Control |
|---|---|---|---|---|
| Exact Shapley | Yes (up to fp) | Nothing | `~1e-15` residual | Oracle; `n ≤ 16` |
| TMC (no truncation) | No | Permutation average | Unbiased; variance `σ²/T` | `stderr`, efficiency residual |
| TMC + performance truncation | No | Tail of each ordering | Aggregate loses ≤ `ε` per permutation; per-player sign not guaranteed | Opt-in; `truncation_rate`, `mean_prefix_fraction` |
| TMC + marginal truncation | No | Tail after `patience` low marginals | Heuristic bias, no bound | Opt-in; diagnostics |
| G-Shapley | No | Retrain replaced by one gradient step; baseline random `θ_0` | Biased; not a fixed game; no efficiency vs `ν(∅)` | Diagnostics; not for settlement |
| KNN exact | Yes for the stated utility | Nothing, except `float32` ranking ties | `0.0` at `1e-10` in validated range | `float64` available; brute-force tests |
| KNN MC | No | Permutation average | Unbiased; variance `σ²/T` | Independent cross-check |
| Cache | Yes | Nothing | None | Exact key; namespace isolation |
| Manifest bps | Rounded | Largest-remainder apportionment | `< 1 bps` per row; total exactly `10000` | Integer arithmetic; verify |
| Admission | Estimated | Peak memory | Conservative | Reject before training |
| Train/validation split | Random | Holdout sampling | Valuation is conditional on the split | Seed recorded in manifest |
| Row identity | Yes | Nothing | Textual CSV formatting is identity-bearing | Canonical JSON; documented |

### 8.3 Honest limits

- **Exact Shapley is only for `n ≤ 16`.** Beyond that, `2^n` is not a budget.
- **KNN-Shapley is unweighted classification only.** No distance-weighted KNN,
  no KNN regression, no thresholded utility. The denominator is `K`, not
  `min(K, |S|)`.
- **The measured KNN range is 20k rows, 100 queries.** The recurrence is
  `O(N log N)` per query and memory grows with `N × batch`.
- **TMC is CPU-bound on retraining.** There is no GPU path. `workers > 1` uses
  processes and requires a picklable value function.
- **Truncation is a bias/variance trade-off**, not a free speed-up.
- **G-Shapley is a heuristic**, not a Shapley value of a fixed game.
- **Only `ridge` and `centroid` are accepted.** Arbitrary model loading is
  deliberately absent.
- **A manifest proves internal consistency**, not dataset provenance.
- **External parity is not claimed.** The protocol exists; the run does not.
- **The API is single-token and single-job.** It is a local service, not a
  multi-tenant queue.

### 8.4 Roadmap

**Near term (0.2) — trust**

- Execute the black-box parity protocol (Spearman `ρ ≥ 0.95` target).
- Add property-based tests and parser fuzzing.
- Publish to PyPI with signed releases.
- Add schema-migration and deprecation policy.

**Medium term (0.3–0.4) — scale**

- Out-of-core / streaming KNN with approximate nearest neighbours and explicit
  error bounds.
- Distance-weighted KNN and KNN regression as declared variants.
- GPU backend for tabular retraining; keep the CPU path as the reference.
- Larger-N benchmarks and a memory-ceiling calculator.
- **Optional v1.2 Rust/PyO3 kernel.** Ship `dshap._core` as an opt-in extra
  (Rayon parallel query loops, partial top-K instead of a full argsort) for
  100k+ row workloads. The NumPy path remains the default zero-build reference;
  the Rust kernel must reproduce it bit-for-bit on the test fixtures before it
  is advertised.

**Long term (1.0+) — platform**

- Multi-tenant API with quotas, TLS, audit logs, and per-user keys.
- Signed manifests (Ed25519) and optional timestamp anchoring. No chain
  required; anchoring is an integration, not a dependency.
- Adapters for pandas, Polars, Arrow, and HuggingFace datasets.
- Federated valuation: compute contributions without centralising raw data.
- Differential-privacy-aware valuation for sensitive datasets.

**Research questions**

- Variance-aware stopping rules that are unbiased under optional stopping.
- Stratified and antithetic permutation sampling.
- Shapley for data mixtures and synthetic-data attribution.
- Hybrids with influence functions for cheap pre-screening.
- Valuation under distribution shift: which rows help on *which* target
  distribution?

### 8.5 What would make this fail

Honesty includes failure modes:

- **External parity may reveal a definitional mismatch.** That would be a
  finding, not something to tune away.
- **KNN at `10^6` may be memory-bound** on ordinary machines. Approximate
  nearest neighbours with error bounds is the honest answer.
- **Adoption requires trust.** A single-author alpha needs external review,
  reproducible benchmarks, and a stable schema.
- **Security review is not a test suite.** The API’s threat model needs an
  independent audit before exposure beyond loopback.

### 8.6 Repository tour

```
src/dshap/
  exact.py          # exhaustive oracle
  permutation.py    # seeding, scanning, truncation
  runner.py         # serial/parallel execution, checkpoints
  tmc.py            # TMC driver
  gshap.py          # G-Shapley driver
  knn/              # exact recurrence + MC fallback
  cache.py          # SQLite coalition cache
  ingest/           # CSV / embeddings, hashing, splits
  models.py         # ridge / centroid
  results.py        # values schema
  prune.py          # pruning policies, filtered datasets, reports
  manifest.py       # canonical JSON, Merkle, payouts
  jobs.py           # job spec, store, admission, execute
  cli.py            # console entry point
  api.py            # FastAPI transport
  estimator.py      # intervals, rank correlation, stability

tests/              # 189 tests, oracle-backed
docs/               # MATH, ARCHITECTURE, SECURITY, MANIFEST, PRIOR_ART
examples/           # noise detection, text embeddings
benchmarks/         # KNN + pruning-lift benchmarks, measured JSON
```

### 8.7 Contributing

Development commands:

```bash
uv sync --extra api
uv run ruff format .
uv run ruff check .
uv run mypy
uv run pytest
```

Rules:

1. **Clean-room only.** Do not copy code from `amiratag/DataShapley`,
   `opendataval`, or `pyDVL` (LGPL-3.0). Implement from equations and cite.
2. **Every approximation to a fixed game needs an oracle test.** If it cannot be
   checked on a small game, it is not ready; heuristics must be labelled as such.
3. **Determinism is a gate.** New execution paths must pass worker-count and
   resume identity tests.
4. **No silent fallbacks.** Unsupported options raise with an actionable message.
5. **Honest benchmarks.** State the machine, the command, and the measured
   range. Do not generalise beyond it.
6. **Typed and documented.** `mypy --strict`, Google-style docstrings, and a
   rationale for non-obvious numerical choices.

### 8.8 Citation

```bibtex
@software{dshap_engine,
  title        = {dshap-engine: Verifiable Data Shapley valuation},
  author       = {{dshap-engine contributors}},
  year         = {2026},
  version      = {0.1.0},
  license      = {MIT},
  note         = {Independent clean-room implementation of Data Shapley,
                  KNN-Shapley, and a Merkle-committed payout manifest}
}
```

### 8.9 References

- Shapley, L. S. *A Value for n-Person Games.* Contributions to the Theory of
  Games II, Annals of Mathematics Studies 28, 1953.
- Ghorbani, A., Zou, J. *Data Shapley: Equitable Valuation of Data for Machine
  Learning.* ICML 2019. [arXiv:1904.02868](https://arxiv.org/abs/1904.02868)
- Jia, R. et al. *Efficient Task-Specific Data Valuation for Nearest Neighbor
  Algorithms.* VLDB 2019. [arXiv:1908.08619](https://arxiv.org/abs/1908.08619)
- Merkle, R. C. *A Digital Signature Based on a Conventional Encryption
  Function.* CRYPTO 1987.
- Laurie, B., Langley, A., Kasper, E. *Certificate Transparency.* RFC 6962.
- Welford, B. P. *Note on a Method for Calculating Corrected Sums of Squares and
  Products.* Technometrics 4(3), 1962.

### 8.10 Prior art and licence

Three reference projects were studied as black boxes and are credited in
[NOTICE](NOTICE): the authors' original implementation, `opendataval`, and
`pyDVL`. No code is copied. `pyDVL` is LGPL-3.0, so derivation would change this
project's licence obligations; the clean-room rule and the black-box benchmark
protocol are in [docs/PRIOR_ART.md](docs/PRIOR_ART.md).

MIT. See [LICENSE](LICENSE).

### 8.11 About the author

This project was designed and written by a 14-year-old independent developer.

The interest is not in a certificate or a competition. It is in a specific
question: why is the most valuable input to machine learning the only one without
a price? Data Shapley is the principled answer, but a principled answer is not
enough — it has to be reproducible, verifiable, and payable. That is the work
this repository does.

The standard applied here is the one that matters: every approximation to a
well-defined game is checked against brute force, every claim is measured or
labelled, and every failure mode is written down. Judge the work, not the age.
