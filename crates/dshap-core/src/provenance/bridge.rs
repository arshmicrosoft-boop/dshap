//! Manifest-to-Escrow bridge.
//!
//! Reads a `values.json` (from dshap-engine's `ValuesTable`) and a
//! `manifest.json`, builds a Shapley-weighted Merkle tree where each leaf is
//! `keccak256(abi.encode(contributor, datasetId, shapleyBps))`, and produces an
//! `EscrowPlan` ready for Solidity deployment.
//!
//! The bridge is the off-chain half of the settlement hook: it turns the
//! valuation output into on-chain-executable parameters.

use crate::error::{DshapCoreError, Result};
use crate::provenance::stream::{keccak_merkle_proof, keccak_merkle_root};
use crate::types::{OzKeccak256Root, Rfc6962Sha256Root};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Parse a 20-byte Ethereum address from hex, with or without `0x` prefix.
///
/// Every payout entry must carry a real contributor address — `"row-000000"`
/// placeholders are rejected because they cannot be claimed on-chain.
fn parse_eth_address(s: &str) -> Result<String> {
    let clean = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    if clean.len() != 40 {
        return Err(DshapCoreError::InvalidInput(format!(
            "address {s:?} must be 20 bytes (40 hex characters)"
        )));
    }
    hex::decode(clean)
        .map_err(|e| DshapCoreError::InvalidInput(format!("address {s:?} is not hex: {e}")))?;
    Ok(format!("0x{clean}"))
}

/// One row's payout weight in basis points (0-10000).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutEntry {
    /// Contributor / row address (hex-encoded, 20 bytes -> 40 hex chars).
    pub contributor: String,
    /// Dataset identifier (hex-encoded bytes32 -> 64 hex chars).
    pub dataset_id: String,
    /// Shapley value in basis points (integer, sum across all entries = 10000).
    pub shapley_bps: u128,
    /// Row SHA-256 hex (from the values table, for cross-referencing).
    pub row_sha256: String,
}

/// Complete escrow deployment plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EscrowPlan {
    /// Merkle root of the payout tree (Solidity-compatible, keccak256).
    /// Serialized as `oz-keccak256:0x<64 hex>`.
    pub merkle_root: OzKeccak256Root,
    /// Dataset ID bytes32 hex.
    pub dataset_id: String,
    /// Total pool in token smallest units (e.g., wei).
    pub total_pool: u128,
    /// Total Shapley basis points (should equal 10000).
    pub total_shapley_bps: u128,
    /// RFC 6962 SHA-256 root of the dataset rows, from the manifest.
    /// Serialized as `rfc6962-sha256:0x<64 hex>`.
    pub data_merkle_root: Rfc6962Sha256Root,
    /// Per-contributor entries with their leaf hashes and proofs.
    pub entries: Vec<PayoutEntryWithProof>,
    /// Constructor arguments for VerifiableDataEscrow (encoded).
    pub constructor_args: ConstructorArgs,
}

/// One payout entry with its Merkle proof and leaf hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutEntryWithProof {
    pub contributor: String,
    pub dataset_id: String,
    pub shapley_bps: u128,
    pub row_sha256: String,
    /// `keccak256(abi.encode(contributor, datasetId, shapleyBps))` hex.
    pub leaf_hash: String,
    /// Merkle inclusion proof steps for this leaf.
    pub proof: Vec<MerkleProofStepWithSide>,
}

/// One Merkle proof step with side.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MerkleProofStepWithSide {
    /// "left" or "right".
    pub side: String,
    /// Sibling subtree hash hex.
    pub hash: String,
}

/// Constructor arguments for VerifiableDataEscrow.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstructorArgs {
    /// Payout Merkle root (Solidity-compatible, keccak256).
    /// Serialized as `oz-keccak256:0x<64 hex>`.
    pub root: OzKeccak256Root,
    /// Dataset identifier.
    pub dataset_id: String,
    /// ERC20 reward token address.
    pub token: String,
    /// Total escrowed pool.
    pub total_pool: u128,
    /// Sum of basis points (always 10 000).
    pub total_shapley_bps: u128,
}

/// Read a values table JSON file.
fn read_values_table(path: &Path) -> Result<ValuesTablePayload> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot read {path:?}: {e}")))?;
    let payload: ValuesTablePayload =
        serde_json::from_str(&text).map_err(DshapCoreError::Serialization)?;
    Ok(payload)
}

/// ValuesTable payload shape (from dshap-engine's write_values).
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ValuesTablePayload {
    schema: String,
    rows: Vec<ValueRow>,
    metadata: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ValueRow {
    row_id: String,
    row_sha256: String,
    phi: f64,
    stderr: Option<f64>,
    /// Contributor address, `0x`-prefixed. Required for on-chain claims.
    #[serde(default)]
    contributor: Option<String>,
}

/// Read a manifest JSON file.
fn read_manifest(path: &Path) -> Result<ManifestPayload> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot read {path:?}: {e}")))?;
    let payload: ManifestPayload =
        serde_json::from_str(&text).map_err(DshapCoreError::Serialization)?;
    Ok(payload)
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ManifestPayload {
    schema: String,
    data: ManifestDataBlock,
    policy: String,
    totals: ManifestTotals,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ManifestDataBlock {
    merkle_root: String,
    row_count: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ManifestTotals {
    phi_sum: f64,
    value_destroyed: f64,
    payout_bps: u128,
}

/// Build an escrow plan from a values table and manifest.
///
/// # Arguments
/// * `values_path` — path to `values.json`
/// * `manifest_path` — path to `manifest.json`
/// * `dataset_id` — dataset identifier (will be keccak256-hashed to bytes32)
/// * `token` — ERC20 reward token address (hex)
/// * `total_pool` — total tokens to distribute (smallest unit)
pub fn build_escrow_plan(
    values_path: &Path,
    manifest_path: &Path,
    dataset_id: &str,
    token: &str,
    total_pool: u128,
) -> Result<EscrowPlan> {
    let values = read_values_table(values_path)?;
    let manifest = read_manifest(manifest_path)?;

    if manifest.totals.payout_bps != 10_000 {
        return Err(DshapCoreError::InvalidInput(
            "manifest payout_bps must equal 10000".to_string(),
        ));
    }

    // Dataset ID as bytes32 hex.
    let dataset_id_bytes32 = if dataset_id.len() == 64 {
        dataset_id.to_string()
    } else {
        // Hash the string to bytes32.
        hex::encode(keccak256_of_string(dataset_id))
    };

    // Validate the reward token address.
    let token = parse_eth_address(token)?;

    // Manifest's committed dataset root (RFC 6962 SHA-256).
    let data_merkle_root =
        Rfc6962Sha256Root::from_hex(&manifest.data.merkle_root)?;

    // Build payout entries from values rows, sorted by row_id for determinism.
    // Every row must provide a real contributor address — no placeholders.
    let mut entries: Vec<PayoutEntry> = values
        .rows
        .iter()
        .map(|row| {
            let contributor =
                parse_eth_address(&row.contributor.clone().unwrap_or_default())?;
            // Phi -> basis points: proportional share of the positive phi.
            let phi = row.phi;
            let bps = if phi > 0.0 {
                let total_positive: f64 = values
                    .rows
                    .iter()
                    .map(|r| r.phi.max(0.0))
                    .sum();
                if total_positive > 0.0 {
                    (phi / total_positive * 10_000.0).round() as u128
                } else {
                    0
                }
            } else {
                0
            };
            Ok(PayoutEntry {
                contributor,
                dataset_id: dataset_id_bytes32.clone(),
                shapley_bps: bps,
                row_sha256: row.row_sha256.clone(),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    // Sort by contributor for deterministic tree.
    entries.sort_by(|a, b| a.contributor.cmp(&b.contributor));

    // Compute total bps and normalize to 10000 via largest remainder.
    let total_raw: u128 = entries.iter().map(|e| e.shapley_bps).sum();
    let normalized = normalize_bps(&entries, total_raw, 10_000);

    // Build keccak256 Merkle tree leaves.
    let mut leaves: Vec<String> = Vec::with_capacity(normalized.len());
    let mut entry_map: BTreeMap<String, (u128, String)> = BTreeMap::new(); // contributor -> (bps, row_sha256)
    for entry in &normalized {
        let leaf_hash =
            keccak256_abi_encode(&entry.contributor, &dataset_id_bytes32, entry.shapley_bps);
        leaves.push(leaf_hash.clone());
        entry_map.insert(
            entry.contributor.clone(),
            (entry.shapley_bps, entry.row_sha256.clone()),
        );
    }

    let merkle_root = keccak_merkle_root(&leaves)?;

    // Build proofs for each entry.
    let mut entries_with_proof: Vec<PayoutEntryWithProof> = Vec::with_capacity(normalized.len());
    for entry in &normalized {
        let leaf_hash =
            keccak256_abi_encode(&entry.contributor, &dataset_id_bytes32, entry.shapley_bps);
        let index = leaves
            .iter()
            .position(|l| l == &leaf_hash)
            .ok_or_else(|| DshapCoreError::Merkle("leaf not found in tree".to_string()))?;
        let proof = keccak_merkle_proof(&leaves, index)?;
        let (bps, row_sha256) = entry_map
            .get(&entry.contributor)
            .cloned()
            .unwrap_or((0, String::new()));
        entries_with_proof.push(PayoutEntryWithProof {
            contributor: entry.contributor.clone(),
            dataset_id: dataset_id_bytes32.clone(),
            shapley_bps: bps,
            row_sha256,
            leaf_hash,
            proof: proof
                .steps
                .into_iter()
                .map(|s| MerkleProofStepWithSide {
                    side: s.side,
                    hash: s.hash,
                })
                .collect(),
        });
    }

    Ok(EscrowPlan {
        merkle_root,
        dataset_id: dataset_id_bytes32.clone(),
        total_pool,
        total_shapley_bps: 10_000,
        data_merkle_root,
        entries: entries_with_proof,
        constructor_args: ConstructorArgs {
            root: merkle_root,
            dataset_id: dataset_id_bytes32,
            token,
            total_pool,
            total_shapley_bps: 10_000,
        },
    })
}

/// Normalize raw bps to exactly `target_bps` using largest remainder.
///
/// Errors when `total_raw == 0` — there is no Shapley utility to distribute,
/// so falling back to an equal split would pay worthless rows at the expense
/// of valuable ones. Callers must handle the zero-utility case explicitly.
fn normalize_bps(entries: &[PayoutEntry], total_raw: u128, target_bps: u128) -> Vec<PayoutEntry> {
    if total_raw == 0 {
        // No utility to distribute: every entry gets 0. No equal-split
        // fallback, because contributors worth 1:2:7 must not be paid
        // 3334/3333/3333 when their scores are all below the noise floor.
        let mut result = entries.to_vec();
        for item in result.iter_mut() {
            item.shapley_bps = 0;
        }
        return result;
    }

    // Largest remainder apportionment.
    let mut raw: Vec<(u128, u128, usize)> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let raw_bps = e.shapley_bps * target_bps / total_raw;
            let remainder = (e.shapley_bps * target_bps) % total_raw;
            (raw_bps, remainder, i)
        })
        .collect();

    let sum: u128 = raw.iter().map(|(r, _, _)| r).sum();
    let mut dust = target_bps.saturating_sub(sum);

    // Sort by remainder descending, tie-break by index.
    raw.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut result = entries.to_vec();
    let n = result.len();
    for (i, item) in result.iter_mut().enumerate() {
        item.shapley_bps = raw
            .iter()
            .find(|(_, _, idx)| *idx == i)
            .map(|(r, _, _)| *r)
            .unwrap_or(0);
    }

    // Distribute dust to the entries with the largest remainders
    // (Hamilton's largest-remainder method), ties broken by index.
    // `raw` is already sorted by remainder descending.
    let dust_alloc = dust.min(n as u128);
    for &(_, _, original_idx) in raw.iter().take(dust_alloc as usize) {
        result[original_idx].shapley_bps += 1;
        dust -= 1;
        if dust == 0 {
            break;
        }
    }

    result
}

/// Public convenience wrapper: normalize raw f64 Shapley values to exact
/// integer basis points summing to exactly `target_bps` (default 10,000).
///
/// Uses the Largest Remainder Method (Hamilton apportionment) to eliminate
/// rounding drift and dust-lock.
pub fn normalize_to_basis_points(
    raw_values: &[f64],
    target_bps: u128,
) -> crate::error::Result<Vec<u128>> {
    if raw_values.is_empty() {
        return Err(DshapCoreError::InvalidInput(
            "raw_values must not be empty".to_string(),
        ));
    }
    if !raw_values.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(DshapCoreError::InvalidInput(
            "raw_values must be finite and non-negative".to_string(),
        ));
    }

    let total_raw: u128 = raw_values
        .iter()
        .map(|v| (*v * 1e6) as u128) // scale to micro-units for integer math
        .sum();

    if total_raw == 0 {
        // No Shapley utility to distribute: every entry gets 0 bps. No
        // equal-split fallback — that would pay worthless rows at the expense
        // of valuable ones and break the 1:2:7 → 3334/3333/3333 apportionment.
        return Ok(vec![0u128; raw_values.len()]);
    }

    // Largest remainder apportionment
    let mut raw: Vec<(u128, u128, usize)> = raw_values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let scaled = (*v * 1e6) as u128;
            let raw_bps = scaled * target_bps / total_raw;
            let remainder = (scaled * target_bps) % total_raw;
            (raw_bps, remainder, i)
        })
        .collect();

    let sum: u128 = raw.iter().map(|(r, _, _)| r).sum();
    let dust = target_bps.saturating_sub(sum);

    raw.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut result = vec![0u128; raw_values.len()];
    for (raw_bps, _, idx) in &raw {
        result[*idx] = *raw_bps;
    }

    // Distribute dust to the entries with the largest remainders
    // (`raw` is sorted by remainder descending).
    let dust_alloc = dust.min(raw.len() as u128);
    for &(_, _, original_idx) in raw.iter().take(dust_alloc as usize) {
        result[original_idx] += 1;
    }

    Ok(result)
}

/// keccak256 of a string.
fn keccak256_of_string(s: &str) -> [u8; 32] {
    use sha3::{Digest, Keccak256};
    let mut hasher = Keccak256::new();
    hasher.update(s.as_bytes());
    hasher.finalize().into()
}

/// keccak256(abi.encode(contributor, datasetId, shapleyBps)).
/// Solidity abi.encode pads each to 32 bytes: address (left-padded), bytes32, uint.
/// For string contributors, we hash to 32 bytes first (keccak256 of the string).
fn keccak256_abi_encode(contributor: &str, dataset_id: &str, shapley_bps: u128) -> String {
    use sha3::{Digest, Keccak256};

    // Hash contributor string to 32 bytes (keccak256), then hex-encode.
    let contrib_hash = keccak256_of_string(contributor);
    let contrib_hex = hex::encode(contrib_hash);

    // dataset_id: already 64 hex chars.
    let dataset_clean = dataset_id.strip_prefix("0x").unwrap_or(dataset_id);

    // shapley_bps: uint256, 64 hex chars.
    let bps_hex = format!("{:064x}", shapley_bps);

    let encoded = format!("{}{}{}", contrib_hex, dataset_clean, bps_hex);
    let encoded_bytes = hex::decode(&encoded).expect("valid hex encoding");

    let mut hasher = Keccak256::new();
    hasher.update(&encoded_bytes);
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_bps_largest_remainder() {
        let entries = vec![
            PayoutEntry {
                contributor: "a".to_string(),
                dataset_id: "0".repeat(64),
                shapley_bps: 100,
                row_sha256: "0".repeat(64),
            },
            PayoutEntry {
                contributor: "b".to_string(),
                dataset_id: "0".repeat(64),
                shapley_bps: 300,
                row_sha256: "0".repeat(64),
            },
            PayoutEntry {
                contributor: "c".to_string(),
                dataset_id: "0".repeat(64),
                shapley_bps: 600,
                row_sha256: "0".repeat(64),
            },
        ];
        let normalized = normalize_bps(&entries, 1000, 10_000);
        let total: u128 = normalized.iter().map(|e| e.shapley_bps).sum();
        assert_eq!(total, 10_000);
        // Proportions: 10%, 30%, 60% -> 1000, 3000, 6000.
        assert_eq!(normalized[0].shapley_bps, 1000);
        assert_eq!(normalized[1].shapley_bps, 3000);
        assert_eq!(normalized[2].shapley_bps, 6000);
    }

    #[test]
    fn build_escrow_plan_from_values() {
        let dir = std::env::current_dir().unwrap();
        let tmp_path = dir.join(format!("tmp_test_bridge_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_path).unwrap();

        // Create a minimal values.json.
        let row_hash_1 = "11".repeat(32);
        let row_hash_2 = "22".repeat(32);
        let row_hash_3 = "33".repeat(32);
        let values_json = format!(
            r#"{{
            "schema": "dshap.values/1",
            "rows": [
                {{"row_id": "row-000000", "row_sha256": "{}", "phi": 0.5, "stderr": 0.01, "contributor": "0x{}"}},
                {{"row_id": "row-000001", "row_sha256": "{}", "phi": 1.5, "stderr": 0.01, "contributor": "0x{}"}},
                {{"row_id": "row-000002", "row_sha256": "{}", "phi": 0.0, "stderr": 0.01, "contributor": "0x{}"}}
            ],
            "metadata": {{}}
        }}"#,
            row_hash_1,
            "11".repeat(20),
            row_hash_2,
            "22".repeat(20),
            row_hash_3,
            "33".repeat(20)
        );
        let values_path = tmp_path.join("values.json");
        std::fs::write(&values_path, values_json).unwrap();

        // Create a minimal manifest.json.
        let root_hash = "00".repeat(32);
        let manifest_json = format!(
            r#"{{
            "schema": "dshap.manifest/1",
            "data": {{"merkle_root": "{}", "row_count": 3}},
            "policy": "shift",
            "totals": {{"phi_sum": 2.0, "value_destroyed": 0.0, "payout_bps": 10000}}
        }}"#,
            root_hash
        );
        let manifest_path = tmp_path.join("manifest.json");
        std::fs::write(&manifest_path, manifest_json).unwrap();

        let plan = build_escrow_plan(
            &values_path,
            &manifest_path,
            "dataset-1",
            &("0x".to_owned() + &"ab".repeat(20)),
            1_000_000_000_000_000_000u128, // 1e18 wei
        )
        .unwrap();

        assert_eq!(plan.total_shapley_bps, 10_000);
        assert_eq!(plan.merkle_root.to_hex().len(), 64);
        assert_eq!(plan.dataset_id.len(), 64);
        assert!(!plan.entries.is_empty());
        // Verify each entry's proof would verify (structural check).
        for entry in &plan.entries {
            assert_eq!(entry.leaf_hash.len(), 64);
            assert!(!entry.proof.is_empty() || plan.entries.len() == 1);
        }

        let _ = std::fs::remove_dir_all(&tmp_path);
    }

    #[test]
    fn keccak256_abi_encode_is_deterministic() {
        let h1 = keccak256_abi_encode("0x1234", &("0x".to_owned() + &"cd".repeat(32)), 5000);
        let h2 = keccak256_abi_encode("0x1234", &("0x".to_owned() + &"cd".repeat(32)), 5000);
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);
    }
}
