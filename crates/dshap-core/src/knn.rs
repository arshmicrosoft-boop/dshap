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
    Ok((1..n)
        .map(|i| kf.min(i as f64) / (i as f64) / kf)
        .collect())
}

/// Closed form for `N < K`: every row is always a neighbour.
fn additive_shapley(
    train_labels: &[i64],
    query_labels: &[i64],
    k: usize,
) -> Vec<f64> {
    let n = train_labels.len();
    let n_queries = query_labels.len();
    let mut phi = vec![0.0f64; n];
    let kf = k as f64;
    let nqf = n_queries as f64;
    // For each distinct query label, add (count / (n_queries * k)) to all
    // training rows with that label.
    let mut label_counts: std::collections::HashMap<i64, f64> =
        std::collections::HashMap::new();
    for &ql in query_labels {
        *label_counts.entry(ql).or_insert(0.0) += 1.0;
    }
    for (label, count) in &label_counts {
        let weight = count / (nqf * kf);
        for (i, &tl) in train_labels.iter().enumerate() {
            if tl == *label {
                phi[i] += weight;
            }
        }
    }
    phi
}

/// Compute exact KNN-Shapley values.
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
    if dim != query_dim {
        return Err(DshapCoreError::Knn(format!(
            "feature dimensions differ: train {dim}, queries {query_dim}"
        )));
    }
    if train_labels.len() != n {
        return Err(DshapCoreError::Knn(format!(
            "train has {n} rows but {} labels",
            train_labels.len()
        )));
    }
    if query_labels.len() != m {
        return Err(DshapCoreError::Knn(format!(
            "queries has {m} rows but {} labels",
            query_labels.len()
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

    let (q_features, q_labels, m) = if let Some(max_q) = max_queries {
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
            let ql: Vec<i64> = chosen.iter().map(|&i| query_labels[i]).collect();
            (qf, ql, max_q)
        } else {
            (queries.to_vec(), query_labels.to_vec(), m)
        }
    } else {
        (queries.to_vec(), query_labels.to_vec(), m)
    };

    if n < k {
        // Additive branch.
        let phi = additive_shapley(train_labels, &q_labels, k);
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
        let y_batch = q_labels[start..stop].to_vec();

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
            col_indices.sort_by(|&a, &b| {
                distance[[a, qi]]
                    .partial_cmp(&distance[[b, qi]])
                    .unwrap()
            });
            for (ni, &idx) in col_indices.iter().enumerate() {
                order[[ni, qi]] = idx;
            }
        }
        let order32: Vec<i32> = order
            .iter()
            .map(|&v| v as i32)
            .collect::<Vec<_>>();

        // Indicators: 1 if neighbour label matches query label.
        // indicators shape (n, batch)
        let mut indicators = Array2::<f64>::zeros((n, stop - start));
        for qi in 0..(stop - start) {
            let ql = y_batch[qi];
            for ni in 0..n {
                let train_idx = order[[ni, qi]];
                if train_labels[train_idx] == ql {
                    indicators[[ni, qi]] = 1.0;
                }
            }
        }

        // Full coalition: top-K neighbours for every query.
        let kk = k.min(n);
        for qi in 0..(stop - start) {
            let mut cnt: f64 = 0.0;
            for ni in 0..kk {
                let train_idx = order[[ni, qi]];
                if train_labels[train_idx] == y_batch[qi] {
                    cnt += 1.0;
                }
            }
            full_total += cnt / kk as f64;
        }

        let n_f64 = n as f64;
        // base = indicators[-1] / n   (shape: batch)
        let mut base = Array1::<f64>::zeros(stop - start);
        for qi in 0..(stop - start) {
            base[qi] = indicators[[n - 1, qi]] / n_f64;
        }

        // difference = indicators[:-1] - indicators[1:]   (shape: n-1, batch)
        let mut difference =
            indicators.slice(ndarray::s![0..n - 1, ..]).to_owned()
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

        // phi_sum += bincount(order32.reshape(-1), weights=stack.reshape(-1), minlength=n)
        for qi in 0..(stop - start) {
            for ni in 0..n {
                let train_idx = order32[ni * (stop - start) + qi] as usize;
                phi_sum[train_idx] += stack[[ni, qi]];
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
        self.state = old
            .wrapping_mul(6364136223846793005)
            .wrapping_add(self.inc);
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
    fn additive_branch_when_n_less_than_k() {
        let train = vec![0.0f64; 6]; // 3 rows, dim=2
        let train_labels = vec![0, 1, 0];
        let queries = vec![0.0f64; 4]; // 2 queries, dim=2
        let query_labels = vec![0, 1];
        let result = knn_shapley(
            &train, &train_labels, 3, 2,
            &queries, &query_labels, 2, 2,
            9, // k > n
            None, None, 0,
        ).unwrap();
        assert_eq!(result.branch, "additive");
        // additive: weight = count(query_label) / (n_queries * k)
        // label 0: count=1 → 1/(2*9) = 1/18; rows 0, 2 match
        // label 1: count=1 → 1/18; row 1 matches
        assert!((result.phi[0] - 1.0 / 18.0).abs() < 1e-12);
        assert!((result.phi[1] - 1.0 / 18.0).abs() < 1e-12);
        assert!((result.phi[2] - 1.0 / 18.0).abs() < 1e-12);
    }
}
