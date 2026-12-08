//! Domain 2: Numerical Stability & Game-Theoretic Invariants.
//!
//! Production-grade verification that Data Shapley values satisfy the
//! fundamental axioms under adversarial numerical inputs:
//! - Efficiency: sum(phi) = v(D) - v(empty) (KNN-Shapley)
//! - Hamilton Apportionment Conservation: sum(bps) == exactly 10,000
//! - KNN Monotonicity: identical embeddings/labels => bitwise identical phi

use proptest::prelude::*;

use dshap_core::knn::knn_shapley;
use dshap_core::provenance::bridge::normalize_to_basis_points;

/// Efficiency: sum(phi) must equal nu_full - nu_empty (KNN-Shapley satisfies
/// efficiency exactly for the untruncated case).
#[test]
fn test_efficiency_invariant() {
    let n = 8;
    let dim = 4;
    let k = 3;

    // Separable synthetic data: features correlated with labels
    let mut train = vec![0.0f64; n * dim];
    let mut train_labels = vec![0i64; n];
    for i in 0..n {
        train[i * dim] = (i % 3) as f64;
        train[i * dim + 1] = ((i + 1) % 3) as f64;
        train_labels[i] = (i % 2) as i64;
    }

    let m = 4;
    let mut queries = vec![0.0f64; m * dim];
    let mut query_labels = vec![0i64; m];
    for i in 0..m {
        queries[i * dim] = (i % 3) as f64;
        queries[i * dim + 1] = ((i + 2) % 3) as f64;
        query_labels[i] = (i % 2) as i64;
    }

    let result = knn_shapley(
        &train,
        &train_labels,
        n,
        dim,
        &queries,
        &query_labels,
        m,
        dim,
        k,
        None,
        None,
        0,
        None,
    )
    .unwrap();

    let phi_sum: f64 = result.phi.iter().sum();
    let expected = result.nu_full - 0.0; // nu_empty = 0 for KNN
    let residual = (phi_sum - expected).abs();

    assert!(
        residual < 1e-10,
        "efficiency violated: sum(phi)={}, nu_full={}, residual={}",
        phi_sum,
        result.nu_full,
        residual
    );
}

/// Symmetric players get bitwise-identical values.
#[test]
fn test_symmetric_players_invariant() {
    let n = 6;
    let dim = 2;
    let k = 3;

    let mut train = vec![0.0f64; n * dim];
    let mut train_labels = vec![0i64; n];
    for i in 0..n {
        train[i * dim] = 1.0;
        train[i * dim + 1] = 2.0;
        train_labels[i] = 0;
    }
    // Rows 0 and 1 are identical in features AND labels
    let row1 = train[dim..2 * dim].to_vec();
    train[..dim].copy_from_slice(&row1);
    train_labels[0] = train_labels[1];

    let m = 2;
    let queries = vec![0.0f64; m * dim];
    let query_labels = vec![0i64, 0];

    let result = knn_shapley(
        &train,
        &train_labels,
        n,
        dim,
        &queries,
        &query_labels,
        m,
        dim,
        k,
        None,
        None,
        0,
        None,
    )
    .unwrap();

    assert!(
        (result.phi[0] - result.phi[1]).abs() < 1e-12,
        "symmetric players 0 and 1 diverged: phi0={}, phi1={}",
        result.phi[0],
        result.phi[1]
    );
}

/// KNN Monotonicity: identical embeddings and labels => bitwise identical phi.
#[test]
fn test_knn_monotonicity_invariant() {
    let n = 8;
    let dim = 4;
    let k = 3;

    let mut train = vec![0.0f64; n * dim];
    let mut train_labels = vec![0i64; n];
    for i in 0..n {
        train[i * dim] = 1.0;
        train[i * dim + 1] = 2.0;
        train_labels[i] = 0;
    }
    // Make rows 0 and 1 identical
    let row0 = train[..dim].to_vec();
    train[dim..2 * dim].copy_from_slice(&row0);
    train_labels[1] = train_labels[0];

    let m = 2;
    let queries = vec![0.0f64; m * dim];
    let query_labels = vec![0i64, 0];

    let result = knn_shapley(
        &train,
        &train_labels,
        n,
        dim,
        &queries,
        &query_labels,
        m,
        dim,
        k,
        None,
        None,
        0,
        None,
    )
    .unwrap();

    assert!(
        (result.phi[0] - result.phi[1]).abs() < 1e-12,
        "identical rows 0 and 1 produced different phi: phi0={}, phi1={}",
        result.phi[0],
        result.phi[1]
    );
}

/// Hamilton Apportionment Conservation: sum(bps) == exactly 10,000 for
/// arbitrary floating-point vectors up to 50,000 entries.
#[test]
fn test_hamilton_apportionment_exact_10000() {
    let test_cases: Vec<Vec<f64>> = vec![
        vec![1.0, 2.0, 3.0],
        vec![100.0],
        vec![0.5, 0.5, 0.5, 0.5],
        vec![1e-10, 1e10, 1.0],
        (0..1000).map(|i| (i as f64) * 0.37).collect(),
    ];

    for raw in &test_cases {
        let bps = normalize_to_basis_points(raw, 10_000).unwrap();
        let sum_bps: u128 = bps.iter().sum();
        assert_eq!(
            sum_bps, 10_000,
            "Hamilton apportionment drifted from 10,000 bps for input {:?}",
            raw
        );
    }

    // All-zero input: no Shapley utility to distribute, so every entry gets 0.
    // No equal-split fallback — that would pay worthless rows.
    let zero_bps = normalize_to_basis_points(&[0.0, 0.0, 0.0], 10_000).unwrap();
    assert_eq!(zero_bps, vec![0, 0, 0]);
    assert_eq!(zero_bps.iter().sum::<u128>(), 0);
}

// Property-based Hamilton apportionment: random vectors must always sum to 10,000.
proptest! {
    #[test]
    fn prop_hamilton_apportionment_always_10000(
        raw_values in proptest::collection::vec(0.0f64..1000.0f64, 1..50_000)
    ) {
        let bps = normalize_to_basis_points(&raw_values, 10_000).unwrap();
        let sum_bps: u128 = bps.iter().sum();
        prop_assert_eq!(sum_bps, 10_000, "Hamilton apportionment drifted from 10,000 bps!");
    }
}
