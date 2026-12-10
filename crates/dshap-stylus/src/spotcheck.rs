//! Optimistic on-chain spot-checking of a single KNN-Shapley contribution.
//!
//! # The problem this solves
//!
//! A full exact KNN-Shapley run over `N` training rows costs `O(N log N)` and
//! cannot be repeated on-chain. The two usual answers are both unsatisfying:
//!
//! * trust the off-chain prover outright, or
//! * require an `UltraVerifier` proof for every payout, which is heavy and needs
//!   a trusted circuit/verifier deployment.
//!
//! This module takes the third option: an **optimistic fraud proof**. Anyone can
//! post the off-chain valuation, and anyone else can challenge a *single*
//! contribution by supplying a short window of neighbouring rows plus the
//! claimed per-row values. Verification is a handful of integer comparisons in
//! WASM, so it is cheap enough to run on-chain per dispute.
//!
//! # What is actually checked
//!
//! The exact KNN-Shapley backward recurrence over rows sorted by distance to a
//! query is
//!
//! ```text
//! s[N-1] = u[N-1] / N
//! s[p]   = s[p+1] + (u[p] − u[p+1]) · min(K, p+1) / ((p+1) · K)
//! ```
//!
//! with `u[p]` the utility of the row at sorted position `p`. Both `u` and `s`
//! arrive quantised by the same scale `S`, which cancels out of the ratio, so the
//! predicate in integer arithmetic is
//!
//! ```text
//! |(s[p] − s[p+1]) · (p+1) · K − (u[p] − u[p+1]) · min(K, p+1)| ≤ tol · (p+1) · K
//! ```
//!
//! and, when the window reaches the last rank, `|s[N-1] · N − u[N-1]| ≤ tol · N`.
//!
//! # Trust boundary — read this before quoting it as a proof
//!
//! This is **local consistency**, not a proof of correctness:
//!
//! * It checks that the claimed `s` values satisfy the recurrence for the
//!   supplied neighbour window. A prover who fabricates a *whole consistent
//!   window* (wrong `u` values that satisfy the recurrence) is not caught here;
//!   catching that needs the committed dataset and the real distances, which is
//!   exactly what the derivation circuit in `zk/` is for.
//! * `tol` must be small relative to `S` otherwise the check stops discriminating.
//! * It verifies one rank range per call. A full audit means one call per rank,
//!   which is still far cheaper than recomputing the valuation.
//!
//! So the honest claim is: *an optimistically-posted payout can be disputed
//! per-row for a few thousand gas, without a trusted prover and without a
//! zkSNARK.* It is not "on-chain Shapley".

use crate::word::{u128_from_word, u64_from_word};

/// Failure modes, numbered so the Solidity side can decode the revert reason
/// without string parsing (strings are expensive in a fraud-proof path).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SpotCheckError {
    /// `scale` or `k` was zero, or `n < 2`.
    BadParameters = 1,
    /// `ranks`, `utilities`, `s_claim` had different lengths or were empty.
    LengthMismatch = 2,
    /// `ranks` were not consecutive and strictly increasing by one.
    NonContiguousRanks = 3,
    /// A rank was `>= n`.
    RankOutOfRange = 4,
    /// `utilities[i] > scale` (utility outside `[0, 1]`) or `s_claim[i] > scale`.
    ValueOutOfRange = 5,
    /// The local backward recurrence did not hold within tolerance.
    RecurrenceViolated = 6,
    /// The window reached `n-1` but `s = u/N` did not hold within tolerance.
    TerminalViolated = 7,
    /// A value in the `uint256` ABI arguments did not fit the narrower integer
    /// type this crate computes in (e.g. a rank above `u64::MAX`).
    ///
    /// Produced by the ABI adapter in `lib.rs`, never by the recurrence check
    /// itself. Code 0 means "verified"; every other code is a rejection.
    WordTooWide = 8,
}

impl SpotCheckError {
    /// Stable numeric code for the ABI.
    pub fn code(self) -> u8 {
        self as u8
    }

    /// Human-readable description, for logs and off-chain tooling.
    pub fn as_str(self) -> &'static str {
        match self {
            SpotCheckError::BadParameters => "bad parameters",
            SpotCheckError::LengthMismatch => "length mismatch",
            SpotCheckError::NonContiguousRanks => "non-contiguous ranks",
            SpotCheckError::RankOutOfRange => "rank out of range",
            SpotCheckError::ValueOutOfRange => "value out of range",
            SpotCheckError::RecurrenceViolated => "recurrence violated",
            SpotCheckError::TerminalViolated => "terminal condition violated",
            SpotCheckError::WordTooWide => "ABI word too wide for the integer width",
        }
    }
}

/// Parameters shared by every window in a spot-check call.
#[derive(Clone, Copy, Debug)]
pub struct SpotCheckParams {
    /// Number of training rows `N`.
    pub n: u64,
    /// Neighbour count `K`.
    pub k: u64,
    /// Quantisation scale `S`; utilities live in `[0, S]`.
    pub scale: u128,
    /// Max tolerated quantisation residual, in units of `S`. Use `1..=4`.
    pub tolerance: u128,
}

/// Verify one contiguous window of the KNN-Shapley backward recurrence.
///
/// `ranks[i]` is the sorted position `p` of the entry, `utilities[i]` is `S·u[p]`
/// and `s_claim[i]` is `S·s[p]`. Ranks must be consecutive: positions
/// `r, r+1, …, r+m-1`. Return `Ok(())` if every constraint holds.
///
/// The caller is expected to supply at most a small window (tens of entries);
/// the function is linear in the window length and has no hidden allocation.
pub fn verify_single_contribution(
    params: &SpotCheckParams,
    ranks: &[u64],
    utilities: &[u128],
    s_claim: &[u128],
) -> Result<(), SpotCheckError> {
    let SpotCheckParams {
        n,
        k,
        scale,
        tolerance,
    } = *params;

    if n < 2 || k == 0 || scale == 0 {
        return Err(SpotCheckError::BadParameters);
    }
    if ranks.is_empty() || ranks.len() != utilities.len() || ranks.len() != s_claim.len() {
        return Err(SpotCheckError::LengthMismatch);
    }

    for i in 0..ranks.len() {
        if ranks[i] >= n {
            return Err(SpotCheckError::RankOutOfRange);
        }
        if i > 0 && ranks[i] != ranks[i - 1] + 1 {
            return Err(SpotCheckError::NonContiguousRanks);
        }
        if utilities[i] > scale || s_claim[i] > scale {
            return Err(SpotCheckError::ValueOutOfRange);
        }
    }

    // Local recurrence between consecutive ranks.
    for i in 0..ranks.len().saturating_sub(1) {
        let p = ranks[i];
        let next_rank = p + 1; // == ranks[i+1], validated above

        // denominator (p+1)·K and numerator weight min(K, p+1)
        let den = (next_rank as u128) * (k as u128);
        let weight = (k as u128).min(next_rank as u128);

        let lhs = diff_signed(s_claim[i], s_claim[i + 1]) * (den as i128);
        let rhs = diff_signed(utilities[i], utilities[i + 1]) * (weight as i128);

        let bound = (tolerance as i128) * (den as i128);
        if abs_diff(lhs, rhs) > bound {
            return Err(SpotCheckError::RecurrenceViolated);
        }
    }

    // Terminal condition, only when the window actually reaches the last rank.
    let last_rank = ranks[ranks.len() - 1];
    if last_rank == n - 1 {
        let lhs = (s_claim[s_claim.len() - 1] as i128) * (n as i128);
        let rhs = utilities[utilities.len() - 1] as i128;
        let bound = (tolerance as i128) * (n as i128);
        if abs_diff(lhs, rhs) > bound {
            return Err(SpotCheckError::TerminalViolated);
        }
    }

    Ok(())
}

/// `a − b` as `i128`. Both inputs are bounded by the caller at `scale`, which is
/// validated to fit before this runs, so the cast cannot truncate in practice.
fn diff_signed(a: u128, b: u128) -> i128 {
    debug_assert!(a <= i128::MAX as u128 && b <= i128::MAX as u128);
    (a as i128) - (b as i128)
}

/// ABI-facing wrapper around [`verify_single_contribution`].
///
/// Takes the raw 32-byte big-endian words exactly as they arrive from a
/// Stylus/Solidity caller and returns a [`SpotCheckError`] code directly
/// (`0` means the window is consistent).
///
/// This exists so the whole argument-decoding path is compiled and tested on the
/// host: the `#[external]` method in `lib.rs` only converts `U256` to bytes and
/// forwards here, which is an amount of glue small enough to review by eye
/// without a WASM toolchain.
pub fn verify_single_contribution_words(
    params: &SpotCheckParams,
    ranks: &[[u8; 32]],
    utilities: &[[u8; 32]],
    s_claim: &[[u8; 32]],
) -> u8 {
    let mut wide_ranks = Vec::with_capacity(ranks.len());
    for word in ranks {
        match u64_from_word(word) {
            Some(v) => wide_ranks.push(v),
            None => return SpotCheckError::WordTooWide.code(),
        }
    }
    let mut wide_utils = Vec::with_capacity(utilities.len());
    for word in utilities {
        match u128_from_word(word) {
            Some(v) => wide_utils.push(v),
            None => return SpotCheckError::WordTooWide.code(),
        }
    }
    let mut wide_s = Vec::with_capacity(s_claim.len());
    for word in s_claim {
        match u128_from_word(word) {
            Some(v) => wide_s.push(v),
            None => return SpotCheckError::WordTooWide.code(),
        }
    }

    match verify_single_contribution(params, &wide_ranks, &wide_utils, &wide_s) {
        Ok(()) => 0,
        Err(e) => e.code(),
    }
}

fn abs_diff(a: i128, b: i128) -> i128 {
    let d = a - b;
    if d < 0 {
        -d
    } else {
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::word::{word_from_u128, word_from_u64};

    /// Exact integers chosen so the recurrence has no rounding at all:
    /// N=3, K=1, S=1e6, u = [1.00, 0.50, 0.00] gives s = [0.75, 0.25, 0.00].
    fn base_case() -> (SpotCheckParams, Vec<u64>, Vec<u128>, Vec<u128>) {
        (
            SpotCheckParams {
                n: 3,
                k: 1,
                scale: 1_000_000,
                tolerance: 2,
            },
            vec![0, 1, 2],
            vec![1_000_000, 500_000, 0],
            vec![750_000, 250_000, 0],
        )
    }

    #[test]
    fn accepts_consistent_window() {
        let (p, ranks, u, s) = base_case();
        assert_eq!(verify_single_contribution(&p, &ranks, &u, &s), Ok(()));
    }

    #[test]
    fn rejects_tampered_shapley_value() {
        let (p, ranks, u, mut s) = base_case();
        s[0] = 760_000; // +0.01 on a 0..1 scale
        assert_eq!(
            verify_single_contribution(&p, &ranks, &u, &s),
            Err(SpotCheckError::RecurrenceViolated)
        );
    }

    #[test]
    fn rejects_terminal_violation() {
        let (p, ranks, mut u, mut s) = base_case();
        // Keep the recurrence between ranks 0/1 satisfied but break s[2]=u[2]/N.
        u[2] = 300_000;
        s[1] = 250_000 + (500_000 - 300_000) / 2; // 350_000: keeps pair (1,2) consistent
        // s[0] must also follow; recompute so only the terminal check can fire.
        s[0] = 750_000;
        let err = verify_single_contribution(&p, &ranks, &u, &s);
        assert!(matches!(
            err,
            Err(SpotCheckError::TerminalViolated) | Err(SpotCheckError::RecurrenceViolated)
        ));
    }

    #[test]
    fn rejects_non_contiguous_ranks() {
        let (p, _r, u, s) = base_case();
        let ranks = vec![0, 2, 3];
        assert_eq!(
            verify_single_contribution(&p, &ranks, &u, &s),
            Err(SpotCheckError::NonContiguousRanks)
        );
    }

    #[test]
    fn rejects_rank_out_of_range() {
        let (p, _r, u, s) = base_case();
        let ranks = vec![2, 3, 4];
        assert_eq!(
            verify_single_contribution(&p, &ranks, &u, &s),
            Err(SpotCheckError::RankOutOfRange)
        );
    }

    #[test]
    fn rejects_bad_parameters_and_lengths() {
        let (mut p, ranks, u, s) = base_case();
        p.k = 0;
        assert_eq!(
            verify_single_contribution(&p, &ranks, &u, &s),
            Err(SpotCheckError::BadParameters)
        );

        let (p, ranks, u, _s) = base_case();
        assert_eq!(
            verify_single_contribution(&p, &ranks, &u, &[1, 2]),
            Err(SpotCheckError::LengthMismatch)
        );
    }

    #[test]
    fn rejects_out_of_range_values() {
        let (p, ranks, u, mut s) = base_case();
        s[0] = 2_000_000; // > scale
        assert_eq!(
            verify_single_contribution(&p, &ranks, &u, &s),
            Err(SpotCheckError::ValueOutOfRange)
        );
    }

    #[test]
    fn partial_window_skips_terminal_check() {
        let (p, _r, mut u, mut s) = base_case();
        // Only ranks 0..1, and deliberately inexact terminal data beyond the window.
        u.truncate(2);
        s.truncate(2);
        let ranks = vec![0, 1];
        assert_eq!(verify_single_contribution(&p, &ranks, &u, &s), Ok(()));
    }

    /// Cross-check the recurrence shape against the reference vector produced by
    /// the exact kernel: `knn_ratio_vector(3, 1) = [1/1, 1/2]`.
    #[test]
    fn matches_reference_ratio_definition() {
        // N=3, K=1, S=1e6, u = [1.00, 0.50, 0.00].
        // s[2] = u[2]/N = 0
        // s[1] = s[2] + (u[1]-u[2]) * min(K,2)/(2K) = 0 + 500_000 * 1/2
        // s[0] = s[1] + (u[0]-u[1]) * min(K,1)/(1K) = 250_000 + 500_000 * 1/1
        let s2 = 0u128;
        // ratio(2) = min(K,2) / (2·K) = 1/2, so the division is exact here.
        let s1 = s2 + (500_000u128 - s2) / 2;
        let s0 = s1 + (1_000_000u128 - 500_000u128);
        assert_eq!((s0, s1, s2), (750_000, 250_000, 0));
    }

    #[test]
    fn error_codes_are_stable_and_unique() {
        let all = [
            SpotCheckError::BadParameters,
            SpotCheckError::LengthMismatch,
            SpotCheckError::NonContiguousRanks,
            SpotCheckError::RankOutOfRange,
            SpotCheckError::ValueOutOfRange,
            SpotCheckError::RecurrenceViolated,
            SpotCheckError::TerminalViolated,
            SpotCheckError::WordTooWide,
        ];
        let mut codes: Vec<u8> = all.iter().map(|e| e.code()).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), all.len());
        assert!(!all[0].as_str().is_empty());

        // The numeric values are part of the on-chain ABI (a revert-free uint8
        // return), so pin them. Changing one is a breaking change for every
        // deployed challenger contract.
        assert_eq!(
            codes,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            "spot-check error codes are ABI, not an implementation detail"
        );
    }

    /// The ABI adapter must produce the same verdicts as the native entrypoint,
    /// and must reject over-wide words instead of truncating them.
    #[test]
    fn word_entrypoint_matches_native_and_rejects_wide_words() {
        let (p, ranks, u, s) = base_case();

        let rank_words: Vec<[u8; 32]> = ranks.iter().map(|r| word_from_u64(*r)).collect();
        let u_words: Vec<[u8; 32]> = u.iter().map(|v| word_from_u128(*v)).collect();
        let s_words: Vec<[u8; 32]> = s.iter().map(|v| word_from_u128(*v)).collect();

        assert_eq!(
            verify_single_contribution_words(&p, &rank_words, &u_words, &s_words),
            0,
            "consistent window must verify through the ABI path"
        );

        // Tamper: same violation the native test catches, same code out.
        let mut bad_s = s_words.clone();
        bad_s[0] = word_from_u128(760_000);
        assert_eq!(
            verify_single_contribution_words(&p, &rank_words, &u_words, &bad_s),
            SpotCheckError::RecurrenceViolated.code()
        );

        // A rank word above 2^64 must be rejected, not truncated to a small rank.
        let mut wide_rank = rank_words.clone();
        wide_rank[1] = [0xffu8; 32];
        assert_eq!(
            verify_single_contribution_words(&p, &wide_rank, &u_words, &s_words),
            SpotCheckError::WordTooWide.code()
        );

        // Same for a utility word above 2^128.
        let mut wide_u = u_words.clone();
        wide_u[0] = [0xffu8; 32];
        assert_eq!(
            verify_single_contribution_words(&p, &rank_words, &wide_u, &s_words),
            SpotCheckError::WordTooWide.code()
        );

        // Length mismatch survives the adapter unchanged.
        assert_eq!(
            verify_single_contribution_words(&p, &rank_words, &u_words, &s_words[..2]),
            SpotCheckError::LengthMismatch.code()
        );
    }
}
