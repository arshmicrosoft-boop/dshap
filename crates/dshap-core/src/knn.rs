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
use ndarray::{Array1, Array2, Axis};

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



/// Case-B Sybil resistance: pre-recurrence cluster coalescing for a single
/// query column.
///
/// Groups contiguous near-duplicate neighbours (within `eps` euclidean
/// distance of the cluster anchor) into representative clusters, computes
/// each cluster's mean utility `ū(C_r) = (1/|C_r|) Σ u(z, z_val)`, runs the
/// exact 1-D backward recurrence over the `n_clusters` unique clusters, and
/// scatters `φ(C_r) / |C_r|` back to every member row.
///
/// This preserves the Efficiency Axiom exactly
/// (`Σ φ_i ≡ ν(D_dedup) − ν(∅)`) and prevents K-neighborhood griefing: 100
/// Sybil clones occupy only **one** slot in the top-`K`, so honest neighbours
/// at ranks `2..K` cannot be pushed out.
///
/// `phi_sum` and `full_total` are accumulated in place.
#[allow(clippy::neg_cmp_op_on_partial_ord, clippy::too_many_arguments)]
fn sybil_col_recurrence(
    order: &Array2<usize>,
    dist: &Array2<f64>,
    x: &Array2<f64>,
    indicators: &Array2<f64>,
    eps: f64,
    k: usize,
    qi: usize,
    phi_sum: &mut [f64],
    full_total: &mut f64,
) {
    let n = order.nrows();
    let dim = x.ncols();

    // 1. Coalesce column `qi` into contiguous clusters.
    let mut i = 0;
    let mut cluster_of = vec![0usize; n];
    let mut cluster_utils: Vec<f64> = Vec::new();
    let mut cluster_sizes: Vec<usize> = Vec::new();
    let mut next_cluster = 0usize;
    while i < n {
        let anchor_idx = order[[i, qi]];
        let anchor_row = x.row(anchor_idx);
        let anchor_dist = dist[[i, qi]].max(0.0).sqrt();
        let mut j = i + 1;
        while j < n {
            if dist[[j, qi]].max(0.0).sqrt() > anchor_dist + eps {
                break;
            }
            let cand_idx = order[[j, qi]];
            let cand_row = x.row(cand_idx);
            let mut d2 = 0.0f64;
            for d in 0..dim {
                let diff = anchor_row[d] - cand_row[d];
                d2 += diff * diff;
            }
            if d2.sqrt() <= eps {
                j += 1;
            } else {
                break;
            }
        }
        let cluster_size = j - i;
        let mut util_sum = 0.0f64;
        for t in i..j {
            cluster_of[t] = next_cluster;
            util_sum += indicators[[t, qi]];
        }
        cluster_utils.push(util_sum / cluster_size as f64);
        cluster_sizes.push(cluster_size);
        next_cluster += 1;
        i = j;
    }

    let n_clusters = cluster_utils.len();
    let kk = k.min(n_clusters);
    let n_f64 = n_clusters as f64;

    // 2. Full coalition value over coalesced clusters: ν(D_dedup).
    let cnt: f64 = cluster_utils.iter().take(kk).sum();
    *full_total += cnt / kk as f64;

    // 3. Exact 1-D backward recurrence over clusters.
    let base = cluster_utils[n_clusters - 1] / n_f64;
    let mut difference = vec![0.0f64; n_clusters - 1];
    for (t, val) in difference.iter_mut().enumerate() {
        *val = cluster_utils[t] - cluster_utils[t + 1];
    }
    if let Ok(ratios) = knn_ratio_vector(n_clusters, k) {
        for (p, &r) in ratios.iter().enumerate() {
            difference[p] *= r;
        }
    }
    let mut values = vec![0.0f64; n_clusters - 1];
    let mut acc = 0.0f64;
    for t in (0..n_clusters - 1).rev() {
        acc += difference[t];
        values[t] = acc;
    }
    let mut cluster_stack = vec![0.0f64; n_clusters];
    for (t, val) in cluster_stack.iter_mut().enumerate().take(n_clusters - 1) {
        *val = values[t] + base;
    }
    cluster_stack[n_clusters - 1] = base;

    // 4. Scatter φ(C_r) / |C_r| back to every member row: every row in cluster
    // r receives cluster_stack[r] / |C_r|.
    for t in 0..n {
        let row_idx = order[[t, qi]];
        let c = cluster_of[t];
        phi_sum[row_idx] += cluster_stack[c] / cluster_sizes[c] as f64;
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

    // Convert inputs to ndarray for vectorised ops.
    let x = Array2::from_shape_vec((n, dim), train.to_vec())
        .map_err(|e| DshapCoreError::Knn(format!("train shape error: {e}")))?;
    let q_all = Array2::from_shape_vec((m, query_dim), q_features)
        .map_err(|e| DshapCoreError::Knn(format!("queries shape error: {e}")))?;

    let x_norm: Array1<f64> = x.mapv(|v| v * v).sum_axis(Axis(1));
    let q_norm: Array1<f64> = q_all.mapv(|v| v * v).sum_axis(Axis(1));

    let mut phi_sum = vec![0.0f64; n];
    let mut full_total = 0.0f64;

    for start in (0..m).step_by(batch) {
        let stop = (start + batch).min(m);
        let q = q_all.slice(ndarray::s![start..stop, ..]).to_owned();
        let y_batch = q_targets[start..stop].to_vec();

        // Squared distance: ||x - q||^2 = ||x||^2 - 2 x·q + ||q||^2
        let distance = -(2.0 * &x.dot(&q.t()))
            + x_norm.view().insert_axis(Axis(1))
            + q_norm.view().insert_axis(Axis(0));

        // Argsort per query column (axis=0): order of training rows by distance.
        // Build index matrix order[[ni, qi]] = training-row index that is the
        // ni-th closest to query column qi.
        let mut order = Array2::<usize>::zeros((n, stop - start));
        for qi in 0..(stop - start) {
            let mut col_indices: Vec<usize> = (0..n).collect();
            col_indices
                .sort_by(|&a, &b| distance[[a, qi]].total_cmp(&distance[[b, qi]]));
            for (ni, &idx) in col_indices.iter().enumerate() {
                order[[ni, qi]] = idx;
            }
        }
        let order32: Vec<i32> = order
            .iter()
            .map(|&v| {
                let clamped = v.min(i32::MAX as usize);
                clamped as i32
            })
            .collect::<Vec<_>>();

        // Utility values: u(neighbour, query) for every (neighbour, query) pair.
        // indicators shape (n, batch)
        let mut indicators = Array2::<f64>::zeros((n, stop - start));
        for qi in 0..(stop - start) {
            let yq = y_batch[qi];
            for ni in 0..n {
                let train_idx = order[[ni, qi]];
                indicators[[ni, qi]] = eval_utility(kernel, train_targets[train_idx], yq);
            }
        }

        // Full coalition: top-K neighbours for every query.
        // Skipped in sybil mode — `sybil_col_recurrence` accumulates the
        // coalesced-cluster `full_total` (ν(D_dedup)) per column instead.
        if sybil_epsilon.is_none() {
            let kk = k.min(n);
            for qi in 0..(stop - start) {
                let yq = y_batch[qi];
                let mut cnt: f64 = 0.0;
                for ni in 0..kk {
                    let train_idx = order[[ni, qi]];
                    cnt += eval_utility(kernel, train_targets[train_idx], yq);
                }
                full_total += cnt / kk as f64;
            }
        }

        let n_f64 = n as f64;
        // base = indicators[-1] / n   (shape: batch)
        let mut base = Array1::<f64>::zeros(stop - start);
        for qi in 0..(stop - start) {
            base[qi] = indicators[[n - 1, qi]] / n_f64;
        }

        // difference = indicators[:-1] - indicators[1:]   (shape: n-1, batch)
        let mut difference = indicators.slice(ndarray::s![0..n - 1, ..]).to_owned()
            - indicators.slice(ndarray::s![1..n, ..]).to_owned();

        // difference *= ratios[:, None]
        for (pi, &r) in ratios.iter().enumerate() {
            for qi in 0..(stop - start) {
                difference[[pi, qi]] *= r;
            }
        }

        // values = reverse_cumsum(difference, axis=0) then add base
        let mut values = Array2::<f64>::zeros((n - 1, stop - start));
        for qi in 0..(stop - start) {
            let mut acc = 0.0f64;
            for pi in (0..n - 1).rev() {
                acc += difference[[pi, qi]];
                values[[pi, qi]] = acc;
            }
        }
        // values += base
        for qi in 0..(stop - start) {
            for pi in 0..n - 1 {
                values[[pi, qi]] += base[qi];
            }
        }

        // stack = empty (n, batch); stack[-1] = base; stack[:-1] = values
        let mut stack = Array2::<f64>::zeros((n, stop - start));
        for qi in 0..(stop - start) {
            stack[[n - 1, qi]] = base[qi];
            for pi in 0..n - 1 {
                stack[[pi, qi]] = values[[pi, qi]];
            }
        }

        // Sybil-cluster handling: Case B — pre-recurrence cluster coalescing.
        if let Some(eps) = sybil_epsilon {
            // Coalesce near-duplicates, run the 1-D recurrence over clusters,
            // and scatter φ(C_r)/|C_r| back to rows. Skips the vectorized
            // stack scatter below.
            for qi in 0..(stop - start) {
                sybil_col_recurrence(
                    &order, &distance, &x, &indicators, eps, k, qi,
                    &mut phi_sum, &mut full_total,
                );
            }
        } else {
            // phi_sum += bincount(order32.reshape(-1), weights=stack.reshape(-1), minlength=n)
            for qi in 0..(stop - start) {
                for ni in 0..n {
                    let train_idx = order32[ni * (stop - start) + qi] as usize;
                    phi_sum[train_idx] += stack[[ni, qi]];
                }
            }
        }
    }

    let mf = m as f64;
    let phi: Vec<f64> = phi_sum.iter().map(|v| v / mf).collect();
    let nu_full = full_total / mf;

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
        let expected = vec![0.5, 0.5, 1.0 / 3.0, 0.25];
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
    fn sybil_cluster_discount_splits_clone_payout() {
        // Three near-identical rows at distance ~0 from the query plus one
        // far row. Without the discount, clones each capture the same share;
        // with it, each captures 1/3 of the shared slice.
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

        // Clones remain symmetric: coalescing treats them as one cluster.
        assert!((discounted.phi[0] - discounted.phi[1]).abs() < 1e-12);
        assert!((discounted.phi[1] - discounted.phi[2]).abs() < 1e-12);
        // Efficiency is preserved EXACTLY even with sybil discounting:
        // Σ φ_i ≡ ν(D_dedup) − ν(∅). Case A (post-recurrence division)
        // would violate this.
        assert!(
            (discounted.phi.iter().sum::<f64>() - discounted.nu_full).abs() < 1e-9,
            "efficiency violated: sum={} nu_full={}",
            discounted.phi.iter().sum::<f64>(),
            discounted.nu_full
        );
        // The sybil defense prevents clone inflation: the clone group's total
        // under coalescing does not exceed the undiscounted total. Without the
        // defense, 3 clones grab 0.75; with coalescing they occupy one K-slot
        // and grab only 0.5 — cloning yields zero net gain.
        let discounted_total = discounted.phi[0] + discounted.phi[1] + discounted.phi[2];
        let base_total = base.phi[0] + base.phi[1] + base.phi[2];
        assert!(
            discounted_total <= base_total + 1e-9,
            "clone total inflated: discounted={} base={}",
            discounted_total,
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
