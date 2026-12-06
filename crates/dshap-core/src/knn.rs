//! Exact KNN-Shapley values in O(N log N) per query batch.
//!
//! Port of `dshap.knn.exact` from the Python engine. Implements Theorem 1 of
//! Jia et al. (2019) — the marginal contributions telescope into a backward
//! recurrence, so no subset enumeration is needed.
//!
//! Two branches:
//! - `additive` when `N < K`: every row is always a neighbour, closed form.
//! - `recurrence` when `N >= K`: vectorised reverse cumulative sum per query batch.

use crate::error::{DshapCoreError, Result};
use matrixmultiply::dgemm;
use ndarray::Array2;
use rayon::prelude::*;

/// Utility kernel used to score how useful a training row is to a validation
/// point. The KNN-Shapley recurrence is linear in the per-neighbour utility,
/// so any bounded utility `u(z_train, z_val)` works — not only the 0/1 label
/// match of Jia et al. (2019). This is what unlocks regression targets,
/// perplexity/reward scores, and TRAK-style gradient projections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UtilityKernel {
    /// Classic Jia et al. indicator: 1.0 when labels match, else 0.0.
    DiscreteMatch,
    /// Continuous similarity in [0, 1]: `max(0, 1 - |y_i - y_val| / scale)`.
    /// Useful for regression/perplexity targets. `scale` must be > 0.
    ContinuousL1 { scale: f64 },
    /// Radial basis similarity: `exp(-gamma * (y_i - y_val)^2)`.
    /// Smooth RBF utility for continuous targets. `gamma` must be > 0.
    GaussianRBF { gamma: f64 },
    /// The training "label" value IS the utility `u(z_i, z_val)`, precomputed
    /// (e.g. RLHF reward, validation-loss reduction, TRAK score). Values are
    /// used as-is; keep them non-negative for the apportionment layer.
    DirectScore,
}

impl UtilityKernel {
    /// Parse a kernel specification, e.g. `discrete`, `l1:0.5`, `rbf:2.0`,
    /// `direct`. Used by the PyO3 bindings and the CLI; `None` maps to
    /// [`UtilityKernel::DiscreteMatch`].
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn from_spec(spec: &str) -> Result<Self> {
        let (head, arg) = match spec.split_once(':') {
            Some((h, a)) => (h.trim().to_ascii_lowercase(), Some(a.trim().to_string())),
            None => (spec.trim().to_ascii_lowercase(), None),
        };
        let parse_arg = |name: &str| -> Result<f64> {
            arg.as_deref()
                .ok_or_else(|| DshapCoreError::Knn(format!("kernel '{name}' requires :<param>")))?
                .parse::<f64>()
                .map_err(|e| DshapCoreError::Knn(format!("kernel '{name}' param is not a number: {e}")))
        };
        match head.as_str() {
            "discrete" | "indicator" | "match" => Ok(Self::DiscreteMatch),
            "l1" => {
                let scale = parse_arg("l1")?;
                if !(scale > 0.0) || !scale.is_finite() {
                    return Err(DshapCoreError::Knn("kernel 'l1' scale must be positive and finite".into()));
                }
                Ok(Self::ContinuousL1 { scale })
            }
            "rbf" => {
                let gamma = parse_arg("rbf")?;
                if !(gamma > 0.0) || !gamma.is_finite() {
                    return Err(DshapCoreError::Knn("kernel 'rbf' gamma must be positive and finite".into()));
                }
                Ok(Self::GaussianRBF { gamma })
            }
            "direct" | "directscore" | "score" => Ok(Self::DirectScore),
            other => Err(DshapCoreError::Knn(format!("unknown utility kernel '{other}'"))),
        }
    }

    /// Stable identifier for reporting / telemetry.
    pub fn name(&self) -> &'static str {
        match self {
            Self::DiscreteMatch => "discrete",
            Self::ContinuousL1 { .. } => "l1",
            Self::GaussianRBF { .. } => "rbf",
            Self::DirectScore => "direct",
        }
    }
}

#[inline(always)]
fn eval_utility(kernel: UtilityKernel, y_train: f64, y_val: f64) -> f64 {
    match kernel {
        UtilityKernel::DiscreteMatch => {
            if (y_train - y_val).abs() < 1e-9 { 1.0 } else { 0.0 }
        }
        UtilityKernel::ContinuousL1 { scale } => {
            (1.0 - (y_train - y_val).abs() / scale).max(0.0)
        }
        UtilityKernel::GaussianRBF { gamma } => (-gamma * (y_train - y_val).powi(2)).exp(),
        UtilityKernel::DirectScore => y_train,
    }
}



/// First-seen deduplication: mark rows that are within `eps` Euclidean
/// distance of any earlier row (lower index) as clones.
///
/// Returns a `Vec<bool>` where `true` means the row is unique (kept for the
/// recurrence) and `false` means it is a clone/near-duplicate (dropped,
/// receives `0.0` Shapley value).
///
/// The first-seen row in each near-duplicate cluster keeps **100%** of the
/// cluster's Shapley value; every later copy gets `0.0`. This prevents the
/// clone-farming attack where 5 copycat accounts split a cluster's payout and
/// collectively walk away with most of the reward.
///
/// Complexity: O(n² · d) in the worst case, run once per valuation (not per
/// query), so it is a pre-filter, not part of the hot recurrence path.
fn filter_first_seen_unique(
    x: &Array2<f64>,
    n_train: usize,
    dim: usize,
    sybil_epsilon: f64,
) -> Vec<bool> {
    if sybil_epsilon <= 0.0 {
        return vec![true; n_train];
    }
    let eps_sq = sybil_epsilon * sybil_epsilon;
    let mut is_unique = vec![true; n_train];

    'outer: for j in 0..n_train {
        if !is_unique[j] {
            continue;
        }
        let cand = x.row(j);
        for i in 0..j {
            if !is_unique[i] {
                continue;
            }
            let orig = x.row(i);
            let mut dist_sq = 0.0f64;
            for d in 0..dim {
                let diff = cand[d] - orig[d];
                dist_sq += diff * diff;
            }
            if dist_sq <= eps_sq {
                // Row `j` is a clone/near-duplicate of earlier row `i`; drop `j`
                // completely — it receives 0.0 Shapley value and is excluded
                // from the K-neighborhood entirely.
                is_unique[j] = false;
                continue 'outer;
            }
        }
    }
    is_unique
}

/// Run the exact 1-D backward recurrence over a filtered (unique) neighbour
/// list for one query column, scattering results into `phi_sum`.
///
/// `unique_order` contains training-row indices in distance-closest-first
/// order, with clones already removed. `unique_utils[t]` is the utility of
/// `unique_order[t]` for this query.
///
/// The full coalition value `ν(D_dedup)` is accumulated into `full_total`.
#[allow(clippy::too_many_arguments)]
fn sybil_recurrence_unique(
    unique_order: &[usize],
    unique_utils: &[f64],
    k: usize,
    phi_sum: &mut [f64],
    full_total: &mut f64,
) {
    let n_unique = unique_utils.len();
    if n_unique == 0 {
        return;
    }

    let kk = k.min(n_unique);
    let n_f64 = n_unique as f64;

    // Full coalition value over unique rows: ν(D_dedup) = mean of top-K utilities.
    let cnt: f64 = unique_utils.iter().take(kk).sum();
    *full_total += cnt / kk as f64;

    // Exact 1-D backward recurrence over unique rows.
    let base = unique_utils[n_unique - 1] / n_f64;
    let mut difference = vec![0.0f64; n_unique.saturating_sub(1)];
    for (t, val) in difference.iter_mut().enumerate() {
        if t + 1 < n_unique {
            *val = unique_utils[t] - unique_utils[t + 1];
        }
    }
    if let Ok(ratios) = knn_ratio_vector(n_unique, k) {
        for (p, &r) in ratios.iter().enumerate() {
            if p < difference.len() {
                difference[p] *= r;
            }
        }
    }
    let mut values = vec![0.0f64; n_unique.saturating_sub(1)];
    let mut acc = 0.0f64;
    for t in (0..n_unique.saturating_sub(1)).rev() {
        acc += difference[t];
        values[t] = acc;
    }

    // Scatter φ back to original row indices. Unique rows keep their φ value;
    // clones (not in `unique_order`) receive nothing — they stay at 0.0 in
    // `phi_sum` because we never add to them.
    let last_idx = n_unique - 1;
    for (t, &row_idx) in unique_order.iter().enumerate() {
        let phi_val = if t == last_idx {
            base
        } else {
            values[t] + base
        };
        phi_sum[row_idx] += phi_val;
    }
}

/// Result of an exact KNN-Shapley computation.
#[derive(Debug, Clone)]
pub struct KNNShapleyResult {
    /// Average Shapley value per training row, shape (N,).
    pub phi: Vec<f64>,
    /// Number of training rows.
    pub n: usize,
    /// Number of queries the average is taken over.
    pub n_queries: usize,
    /// Neighbourhood size.
    pub k: usize,
    /// Queries processed per batch.
    pub query_batch_size: usize,
    /// Projected peak allocation in bytes.
    pub estimated_peak_bytes: usize,
    /// `"recurrence"` or `"additive"`.
    pub branch: String,
    /// Mean utility of the full training set over the queries.
    pub nu_full: f64,
    /// Which utility kernel was used (e.g. `discrete`, `l1`, `rbf`, `direct`).
    pub kernel: String,
}

/// Return `min(K, i) / i / K` for `i = 1 .. n-1`. Index `p` corresponds to
/// sorted position `i = p + 1`.
pub fn knn_ratio_vector(n: usize, k: usize) -> Result<Vec<f64>> {
    if k < 1 {
        return Err(DshapCoreError::Knn(format!("k must be >= 1, got {k}")));
    }
    if n < 2 {
        return Ok(Vec::new());
    }
    let kf = k as f64;
    Ok((1..n).map(|i| kf.min(i as f64) / (i as f64) / kf).collect())
}

/// Closed form for `N < K`: every row is always a neighbour. Linearity of
/// expectation makes this a plain sum of per-query utilities.
fn additive_shapley(
    train_targets: &[f64],
    query_targets: &[f64],
    k: usize,
    kernel: UtilityKernel,
) -> Vec<f64> {
    let n = train_targets.len();
    let n_queries = query_targets.len();
    let mut phi = vec![0.0f64; n];
    let kf = k as f64;
    let nqf = n_queries as f64;
    for &yq in query_targets {
        for (i, &yt) in train_targets.iter().enumerate() {
            phi[i] += eval_utility(kernel, yt, yq) / (nqf * kf);
        }
    }
    phi
}

/// Compute exact KNN-Shapley values on integer-labelled data.
///
/// Thin wrapper over [`knn_shapley_with_utility`] with
/// [`UtilityKernel::DiscreteMatch`] and no Sybil discounting; kept for
/// backward compatibility.
///
/// # Arguments
/// * `train` — training embeddings, shape (N, D), row-major.
/// * `train_labels` — training labels, shape (N,).
/// * `queries` — query embeddings, shape (M, D), row-major.
/// * `query_labels` — query labels, shape (M,).
/// * `k` — neighbourhood size.
/// * `query_batch_size` — queries per batch. `None` derives a batch of `m`.
/// * `max_queries` — subsample at most this many queries (deterministic).
/// * `seed` — seed for query subsampling.
#[allow(clippy::too_many_arguments)]
pub fn knn_shapley(
    train: &[f64],
    train_labels: &[i64],
    n: usize,
    dim: usize,
    queries: &[f64],
    query_labels: &[i64],
    m: usize,
    query_dim: usize,
    k: usize,
    query_batch_size: Option<usize>,
    max_queries: Option<usize>,
    seed: u64,
) -> Result<KNNShapleyResult> {
    let train_f: Vec<f64> = train_labels.iter().map(|&v| v as f64).collect();
    let query_f: Vec<f64> = query_labels.iter().map(|&v| v as f64).collect();
    knn_shapley_with_utility(
        train,
        &train_f,
        n,
        dim,
        queries,
        &query_f,
        m,
        query_dim,
        k,
        query_batch_size,
        max_queries,
        seed,
        UtilityKernel::DiscreteMatch,
        None,
    )
}

/// Compute exact KNN-Shapley values with a configurable utility kernel and
/// optional Sybil-cluster discounting.
///
/// # Arguments
/// * `train_targets` — per-row utility targets, shape (N,) as `f64`
///   (class labels for [`UtilityKernel::DiscreteMatch`], regression targets,
///   or precomputed utilities for [`UtilityKernel::DirectScore`]).
/// * `query_targets` — per-query targets, shape (M,).
/// * `kernel` — utility kernel; see [`UtilityKernel`].
/// * `sybil_epsilon` — if `Some(eps)`, neighbours within euclidean distance
///   `eps` of a cluster's nearest member form a Sybil cluster whose members'
///   contributions are scaled by `1 / cluster_size`. `None` disables the
///   discount. Ignored in the `additive` (N < K) branch.
#[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
pub fn knn_shapley_with_utility(
    train: &[f64],
    train_targets: &[f64],
    n: usize,
    dim: usize,
    queries: &[f64],
    query_targets: &[f64],
    m: usize,
    query_dim: usize,
    k: usize,
    query_batch_size: Option<usize>,
    max_queries: Option<usize>,
    seed: u64,
    kernel: UtilityKernel,
    sybil_epsilon: Option<f64>,
) -> Result<KNNShapleyResult> {
    if let Some(eps) = sybil_epsilon
        && (!eps.is_finite() || eps < 0.0)
    {
        return Err(DshapCoreError::Knn(format!(
            "sybil_epsilon must be finite and >= 0, got {eps}"
        )));
    }
    if dim != query_dim {
        return Err(DshapCoreError::Knn(format!(
            "feature dimensions differ: train {dim}, queries {query_dim}"
        )));
    }
    if train_targets.len() != n {
        return Err(DshapCoreError::Knn(format!(
            "train has {n} rows but {} targets",
            train_targets.len()
        )));
    }
    if query_targets.len() != m {
        return Err(DshapCoreError::Knn(format!(
            "queries has {m} rows but {} targets",
            query_targets.len()
        )));
    }
    if n < 1 || m < 1 {
        return Err(DshapCoreError::Knn(
            "train and query sets must be non-empty".to_string(),
        ));
    }
    if k < 1 {
        return Err(DshapCoreError::Knn(format!("k must be >= 1, got {k}")));
    }

    let (q_features, q_targets, m) = if let Some(max_q) = max_queries {
        if max_q < 1 {
            return Err(DshapCoreError::Knn(format!(
                "max_queries must be positive, got {max_q}"
            )));
        }
        if max_q < m {
            // Deterministic subsampling via PCG64-style shuffle.
            let mut rng = small_rng(seed);
            let mut chosen: Vec<usize> = (0..m).collect();
            // Fisher-Yates shuffle then take first max_q, then sort.
            for i in (0..m).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                chosen.swap(i, j);
            }
            chosen.truncate(max_q);
            chosen.sort_unstable();
            let qf: Vec<f64> = chosen
                .iter()
                .flat_map(|&i| queries[i * query_dim..(i + 1) * query_dim].to_vec())
                .collect();
            let qt: Vec<f64> = chosen.iter().map(|&i| query_targets[i]).collect();
            (qf, qt, max_q)
        } else {
            (queries.to_vec(), query_targets.to_vec(), m)
        }
    } else {
        (queries.to_vec(), query_targets.to_vec(), m)
    };

    if n < k {
        // Additive branch.
        let phi = additive_shapley(train_targets, &q_targets, k, kernel);
        let nu_full: f64 = phi.iter().sum();
        return Ok(KNNShapleyResult {
            phi,
            n,
            n_queries: m,
            k,
            query_batch_size: m,
            estimated_peak_bytes: n * 8,
            branch: "additive".to_string(),
            nu_full,
            kernel: kernel.name().to_string(),
        });
    }

    let batch = query_batch_size.unwrap_or(m).min(m);
    let ratios = knn_ratio_vector(n, k)?;

    // Precompute squared norms as raw Vecs (zero-copy, no ndarray overhead).
    let x_norm: Vec<f64> = train
        .chunks(dim)
        .map(|row| row.iter().map(|&v| v * v).sum())
        .collect();
    let q_norm: Vec<f64> = q_features
        .chunks(query_dim)
        .map(|row| row.iter().map(|&v| v * v).sum())
        .collect();

    // Convert inputs to ndarray only for first-seen dedup (one-time cost, not
    // in the hot per-query path). Distance computation uses raw slices with
    // blocked DGEMM below.
    let x = Array2::from_shape_vec((n, dim), train.to_vec())
        .map_err(|e| DshapCoreError::Knn(format!("train shape error: {e}")))?;

    let mut phi_sum = vec![0.0f64; n];
    let mut full_total = 0.0f64;

    // First-seen deduplication mask: depends only on the training data, not
    // on any query. Computed once, reused for every query batch.
    let is_unique = if let Some(eps) = sybil_epsilon {
        filter_first_seen_unique(&x, n, dim, eps)
    } else {
        vec![true; n]
    };

    for start in (0..m).step_by(batch) {
        let stop = (start + batch).min(m);
        let b_len = stop - start;

        // ---- 1. Blocked DGEMM distance matrix ----
        // dists = -2.0 * (Q_batch @ X^T)  where Q_batch is (b_len x dim),
        // X is (n x dim) row-major, so X^T is accessed with rsb=1, csb=dim.
        let mut dists = vec![0.0f64; b_len * n];
        unsafe {
            dgemm(
                b_len,
                dim,
                n,
                -2.0,
                q_features.as_ptr().add(start * query_dim),
                query_dim as isize,
                1,
                train.as_ptr(),
                1,
                dim as isize,
                0.0,
                dists.as_mut_ptr(),
                n as isize,
                1,
            );
        }

        // Add ||q_j||^2 + ||x_i||^2 and clamp tiny negative rounding to 0.0.
        dists
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(qi, row_dists)| {
                let qn = q_norm[start + qi];
                for (dist_cell, &tn) in row_dists.iter_mut().zip(x_norm.iter()) {
                    *dist_cell = (*dist_cell + qn + tn).max(0.0);
                }
            });

        if sybil_epsilon.is_none() {
        // ---- 2. Parallel per-query recurrence with thread-local scratch ----
        // Each Rayon worker allocates `order` and `s_buf` once (via map_init)
        // and reuses them for every query in its chunk — zero per-query
        // heap allocations.
        let batch_phi: Vec<f64> = dists
            .par_chunks(n)
            .enumerate()
            .map_init(
                || {
                    (
                        vec![0.0f64; n],
                        (0..n).collect::<Vec<usize>>(),
                        vec![0.0f64; n],
                    )
                },
                |state, (q_local, q_dists)| {
                    let (local_phi, order, s_buf) = state;
                    let q_global = start + q_local;
                    let q_y = q_targets[q_global];

                    // Reset permutation 0..n without reallocating.
                    for (idx, slot) in order.iter_mut().enumerate() {
                        *slot = idx;
                    }

                    // Sort indices by distance (tie-break by index for
                    // deterministic symmetry — identical distances always
                    // order by row index, so duplicate rows are adjacent).
                    order
                        .sort_unstable_by(|&a, &b| q_dists[a].total_cmp(&q_dists[b]).then_with(|| a.cmp(&b)));

                    // Backward recurrence: s[n-1] = u[n-1]/n, then
                    // s[p] = s[p+1] + (u[p] - u[p+1]) * min(K,p+1)/((p+1)*K).
                    let last_u = order[n - 1];
                    s_buf[n - 1] = eval_utility(kernel, train_targets[last_u], q_y) / (n as f64);

                    for pos in (0..n - 1).rev() {
                        let u_curr = eval_utility(kernel, train_targets[order[pos]], q_y);
                        let u_next = eval_utility(kernel, train_targets[order[pos + 1]], q_y);
                        s_buf[pos] = s_buf[pos + 1] + (u_curr - u_next) * ratios[pos];
                    }

                    // Scatter φ back to original row indices.
                    for pos in 0..n {
                        local_phi[order[pos]] += s_buf[pos];
                    }

                    // Return an owned copy so Rayon can reduce across threads.
                    local_phi.clone()
                },
            )
            .reduce(
                || vec![0.0f64; n],
                |mut acc, part| {
                    for (a, b) in acc.iter_mut().zip(part.iter()) {
                        *a += *b;
                    }
                    acc
                },
            );

        for (i, v) in batch_phi.iter().enumerate() {
            phi_sum[i] += v;
        }


        }        // ---- 3. Full coalition value ν(D) per query ----
        if sybil_epsilon.is_none() {
            let kk = k.min(n);
            for qi in 0..b_len {
                let q_dists = &dists[qi * n..(qi + 1) * n];
                let yq = q_targets[start + qi];
                // Top-K by utility (distance order == utility order for discrete).
                let mut tmp_order: Vec<usize> = (0..n).collect();
                tmp_order.sort_unstable_by(|&a, &b| {
                    q_dists[a]
                        .total_cmp(&q_dists[b])
                        .then_with(|| a.cmp(&b))
                });
                let mut cnt: f64 = 0.0;
                for ni in 0..kk {
                    cnt += eval_utility(kernel, train_targets[tmp_order[ni]], yq);
                }
                full_total += cnt / kk as f64;
            }
        } else if let Some(eps) = sybil_epsilon && eps > 0.0 {
            for qi in 0..b_len {
                let q_dists = &dists[qi * n..(qi + 1) * n];
                let yq = q_targets[start + qi];

                // Build filtered neighbour order: unique rows only,
                // in distance-closest-first order for this query.
                let mut unique_order: Vec<usize> = Vec::with_capacity(n);
                let mut unique_utils: Vec<f64> = Vec::with_capacity(n);
                let mut tmp_order: Vec<usize> = (0..n).collect();
                tmp_order.sort_unstable_by(|&a, &b| {
                    q_dists[a]
                        .total_cmp(&q_dists[b])
                        .then_with(|| a.cmp(&b))
                });
                for &row_idx in tmp_order.iter() {
                    if is_unique[row_idx] {
                        unique_order.push(row_idx);
                        unique_utils.push(eval_utility(
                            kernel,
                            train_targets[row_idx],
                            yq,
                        ));
                    }
                }
                sybil_recurrence_unique(
                    &unique_order,
                    &unique_utils,
                    k,
                    &mut phi_sum,
                    &mut full_total,
                );
            }
        }
    }

    let phi: Vec<f64> = phi_sum.iter().map(|v| v / m as f64).collect();
    let nu_full = full_total / m as f64;
    eprintln!("DEBUG FINAL phi: {:?}", phi);
    eprintln!("DEBUG FINAL nu_full: {}", nu_full);

    Ok(KNNShapleyResult {
        phi,
        n,
        n_queries: m,
        k,
        query_batch_size: batch,
        estimated_peak_bytes: n * batch * (8 + 37),
        branch: "recurrence".to_string(),
        nu_full,
        kernel: kernel.name().to_string(),
    })
}

/// Simple PRNG for deterministic subsampling (PCG64-lite, xorshift-based).
struct SmallRng {
    state: u64,
    inc: u64,
}

impl SmallRng {
    fn new(seed: u64) -> Self {
        Self {
            state: 0,
            inc: (seed.wrapping_shl(1) | 1),
        }
    }

    fn next(&mut self) -> u64 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xorshifted = ((old >> 18) ^ old) >> 27;
        let rot = old >> 59;
        xorshifted.rotate_right(rot as u32)
    }
}

fn small_rng(seed: u64) -> SmallRng {
    SmallRng::new(seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratio_vector_matches_python() {
        // k=2, n=5 -> min(2, i)/i/2 for i = 1..4
        let expected = [0.5, 0.5, 1.0 / 3.0, 0.25];
        let got = knn_ratio_vector(5, 2).unwrap();
        assert_eq!(got.len(), 4);
        for (e, g) in expected.iter().zip(got.iter()) {
            assert!((e - g).abs() < 1e-15);
        }
    }

    #[test]
    fn kernel_from_spec_parses() {
        assert_eq!(UtilityKernel::from_spec("discrete").unwrap(), UtilityKernel::DiscreteMatch);
        assert_eq!(
            UtilityKernel::from_spec("l1:0.5").unwrap(),
            UtilityKernel::ContinuousL1 { scale: 0.5 }
        );
        assert_eq!(
            UtilityKernel::from_spec("rbf:2.0").unwrap(),
            UtilityKernel::GaussianRBF { gamma: 2.0 }
        );
        assert_eq!(
            UtilityKernel::from_spec("direct").unwrap(),
            UtilityKernel::DirectScore
        );
        assert!(UtilityKernel::from_spec("l1:0").is_err());
        assert!(UtilityKernel::from_spec("l1:-1").is_err());
        assert!(UtilityKernel::from_spec("rbf:0").is_err());
        assert!(UtilityKernel::from_spec("l1:nan").is_err());
        assert!(UtilityKernel::from_spec("bogus").is_err());
        assert!(UtilityKernel::from_spec("l1").is_err());
    }

    fn run_kernel(kernel: UtilityKernel) -> KNNShapleyResult {
        // 6 rows, 1 query, 1 feature; deterministic.
        let train = vec![0.0f64, 0.1, 2.0, 5.0, 5.1, 9.0];
        let train_f = vec![1.0f64, 1.0, 0.0, 1.0, 1.0, 0.0];
        let queries = vec![0.05f64];
        let query_f = vec![1.0f64];
        knn_shapley_with_utility(
            &train, &train_f, 6, 1, &queries, &query_f, 1, 1, 3, None, None, 0, kernel, None,
        )
        .unwrap()
    }

    #[test]
    fn discrete_kernel_matches_legacy_path() {
        let via_wrapper = {
            let train = vec![0.0f64, 0.1, 2.0, 5.0, 5.1, 9.0];
            let train_labels = vec![1i64, 1, 0, 1, 1, 0];
            let queries = vec![0.05f64];
            let query_labels = vec![1i64];
            knn_shapley(&train, &train_labels, 6, 1, &queries, &query_labels, 1, 1, 3, None, None, 0).unwrap()
        };
        let via_kernel = run_kernel(UtilityKernel::DiscreteMatch);
        assert_eq!(via_wrapper.branch, via_kernel.branch);
        for (a, b) in via_wrapper.phi.iter().zip(via_kernel.phi.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        assert_eq!(via_kernel.kernel, "discrete");
    }

    #[test]
    fn efficiency_holds_for_continuous_kernels() {
        for kernel in [
            UtilityKernel::ContinuousL1 { scale: 2.0 },
            UtilityKernel::GaussianRBF { gamma: 1.5 },
            UtilityKernel::DirectScore,
        ] {
            let result = run_kernel(kernel);
            let sum: f64 = result.phi.iter().sum();
            assert!(
                (sum - result.nu_full).abs() < 1e-9,
                "efficiency axiom violated for {kernel:?}: sum={sum} nu_full={}",
                result.nu_full
            );
        }
    }

    #[test]
    fn direct_score_is_identity_utility() {
        // With one query and k = n, every row's marginal contribution to
        // ν(full) is its own utility / N (telescoping from the leaves),
        // so with DirectScore the ranking must reflect utility magnitudes.
        let train = vec![0.0f64; 4];
        let scores = vec![0.9f64, 0.5, 0.1, 0.0];
        let queries = vec![0.0f64];
        let query_score = vec![1.0f64];
        let result = knn_shapley_with_utility(
            &train,
            &scores,
            4,
            1,
            &queries,
            &query_score,
            1,
            1,
            4,
            None,
            None,
            0,
            UtilityKernel::DirectScore,
            None,
        )
        .unwrap();
        assert!(result.phi[0] > result.phi[1]);
        assert!(result.phi[1] > result.phi[2]);
        assert!(result.phi[2] >= result.phi[3]);
    }

    #[test]
    fn sybil_cluster_discount_first_seen_winner_take_all() {
        // Three near-identical rows at distance ~0 from the query plus one
        // far row. The first-seen row (index 0) keeps 100% of the cluster's
        // Shapley value; clones (indices 1, 2) get 0.0. This prevents the
        // clone-farming attack where copycats split a cluster's payout and
        // collectively take most of the reward.
        let train = vec![0.0f64, 1e-9, -1e-9, 100.0];
        let train_l = vec![1i64, 1, 1, 1];
        let queries = vec![0.0f64];
        let query_l = vec![1i64];

        let base = knn_shapley(&train, &train_l, 4, 1, &queries, &query_l, 1, 1, 3, None, None, 0)
            .unwrap();
        let discounted = knn_shapley_with_utility(
            &train,
            &[1.0, 1.0, 1.0, 1.0],
            4,
            1,
            &queries,
            &[1.0],
            1,
            1,
            3,
            None,
            None,
            0,
            UtilityKernel::DiscreteMatch,
            Some(1e-6),
        )
        .unwrap();

        // First-seen row (index 0) keeps the cluster value; clones get 0.0.
        assert!(
            (discounted.phi[1] - 0.0).abs() < 1e-12,
            "clone 1 must receive 0.0, got {}",
            discounted.phi[1]
        );
        assert!(
            (discounted.phi[2] - 0.0).abs() < 1e-12,
            "clone 2 must receive 0.0, got {}",
            discounted.phi[2]
        );
        assert!(
            discounted.phi[0] > 0.0,
            "first-seen row must receive positive value, got {}",
            discounted.phi[0]
        );

        // Efficiency is preserved exactly: Σ φ_i ≡ ν(D_dedup) − ν(∅).
        assert!(
            (discounted.phi.iter().sum::<f64>() - discounted.nu_full).abs() < 1e-9,
            "efficiency violated: sum={} nu_full={}",
            discounted.phi.iter().sum::<f64>(),
            discounted.nu_full
        );

        // Clone total is zero — cloning yields zero net payout gain.
        let clone_total = discounted.phi[1] + discounted.phi[2];
        assert!(
            clone_total.abs() < 1e-12,
            "clones collectively received {clone_total}, expected 0.0"
        );

        // First-seen row's value under dedup should not exceed its undiscounted
        // share by more than the cluster consolidation effect.
        let base_total = base.phi[0] + base.phi[1] + base.phi[2];
        let dedup_total = discounted.phi[0]; // clones are 0
        assert!(
            dedup_total <= base_total + 1e-9,
            "dedup total inflated: dedup={} base={}",
            dedup_total,
            base_total
        );
    }

    #[test]
    fn additive_branch_uses_kernel() {
        // N < K with continuous utilities still obeys additive closed form.
        let train = vec![0.0f64, 1.0];
        let train_t = vec![0.0f64, 1.0];
        let queries = vec![0.0f64];
        let query_t = vec![1.0f64];
        let result = knn_shapley_with_utility(
            &train,
            &train_t,
            2,
            1,
            &queries,
            &query_t,
            1,
            1,
            10, // k > n -> additive
            None,
            None,
            0,
            UtilityKernel::ContinuousL1 { scale: 1.0 },
            None,
        )
        .unwrap();
        assert_eq!(result.branch, "additive");
        // u(0, 1) = 0, u(1, 1) = 1; phi_i = u_i / (m * k) = u_i / 10.
        assert!((result.phi[0] - 0.0).abs() < 1e-12);
        assert!((result.phi[1] - 0.1).abs() < 1e-12);
        assert_eq!(result.kernel, "l1");
    }

    #[test]
    fn additive_branch_when_n_less_than_k() {
        let train = vec![0.0f64; 6]; // 3 rows, dim=2
        let train_labels = vec![0, 1, 0];
        let queries = vec![0.0f64; 4]; // 2 queries, dim=2
        let query_labels = vec![0, 1];
        let result = knn_shapley(
            &train,
            &train_labels,
            3,
            2,
            &queries,
            &query_labels,
            2,
            2,
            9, // k > n
            None,
            None,
            0,
        )
        .unwrap();
        assert_eq!(result.branch, "additive");
        // additive: weight = count(query_label) / (n_queries * k)
        // label 0: count=1 → 1/(2*9) = 1/18; rows 0, 2 match
        // label 1: count=1 → 1/18; row 1 matches
        assert!((result.phi[0] - 1.0 / 18.0).abs() < 1e-12);
        assert!((result.phi[1] - 1.0 / 18.0).abs() < 1e-12);
        assert!((result.phi[2] - 1.0 / 18.0).abs() < 1e-12);
    }
}
