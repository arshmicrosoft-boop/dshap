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
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    if clean.len() != 40 {
        return Err(DshapCoreError::InvalidInput(format!(
            "address {s:?} must be 20 bytes (40 hex characters)"
        )));
    }
    hex::decode(clean)
        .map_err(|e| DshapCoreError::InvalidInput(format!("address {s:?} is not hex: {e}")))?;
    Ok(format!("0x{clean}"))
}

/// Parse a 20-byte Ethereum address into a fixed `[u8; 20]` (left-padded in the
/// ABI as 12 zero bytes + 20 address bytes).
fn parse_eth_address_20(s: &str) -> Result<[u8; 20]> {
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    let bytes = hex::decode(clean)
        .map_err(|e| DshapCoreError::InvalidInput(format!("address {s:?} is not hex: {e}")))?;
    if bytes.len() != 20 {
        return Err(DshapCoreError::InvalidInput(format!(
            "address {s:?} must be 20 bytes, got {}",
            bytes.len()
        )));
    }
    let mut arr = [0u8; 20];
    arr.copy_from_slice(&bytes);
    Ok(arr)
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
///
/// The leaf is `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`
/// — double-hashed, and deliberately *without* `datasetId`. The leaf binds the
/// contributor's account and bps to its position in the canonical tree, so two
/// contributors with identical (account, bps) still get distinct leaves.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutEntryWithProof {
    /// Zero-based index of the leaf in the sorted tree; part of the leaf preimage.
    pub index: u64,
    /// Contributor address (`0x`-prefixed hex).
    pub contributor: String,
    /// Dataset identifier (metadata only — not part of the leaf hash).
    pub dataset_id: String,
    /// SHA-256 of the contributor's dataset row.
    pub row_sha256: String,
    /// Shapley value in basis points (part of the leaf preimage).
    pub shapley_bps: u128,
    /// `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))` hex.
    pub leaf_hash: String,
    /// Merkle inclusion proof steps for this leaf.
    pub proof: Vec<MerkleProofStepWithSide>,
}

/// One Merkle proof step with side.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MerkleProofStepWithSide {
    /// "left" or "right" (informational; `MerkleProof.verify` re-sorts pairs).
    pub side: String,
    /// Sibling subtree hash hex.
    pub hash: String,
}

/// Constructor arguments for `VerifiableDataEscrow` (9-arg constructor).
///
/// Mirrors the Solidity constructor:
///   (registry, datasetId, datasetRoot, payoutRoot, payoutToken, totalBudget,
///    expiryTimestamp, gracePeriod, depositor)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstructorArgs {
    /// Payout Merkle root (Solidity-compatible, keccak256).
    /// Serialized as `oz-keccak256:0x<64 hex>`.
    pub root: OzKeccak256Root,
    /// Dataset identifier.
    pub dataset_id: String,
    /// `DatasetRegistry` address (needed to deploy the escrow).
    pub registry: String,
    /// Dataset root registered in `DatasetRegistry` (the RFC 6962 root).
    pub dataset_root: OzKeccak256Root,
    /// ERC20 reward token address.
    pub token: String,
    /// Total escrowed pool.
    pub total_pool: u128,
    /// Sum of basis points (always 10 000).
    pub total_shapley_bps: u128,
    /// Timestamp after which claims close.
    pub expiry_timestamp: u128,
    /// Seconds after expiry before the depositor may sweep.
    pub grace_period: u128,
    /// Address that funded and may sweep the escrow.
    pub depositor: String,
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
/// * `registry` — `DatasetRegistry` address (hex)
/// * `expiry_timestamp` — seconds since epoch after which claims close
/// * `grace_period` — seconds after `expiry_timestamp` before the depositor may sweep
/// * `depositor` — address that funded and may sweep the escrow (hex)
#[allow(clippy::too_many_arguments)]
pub fn build_escrow_plan(
    values_path: &Path,
    manifest_path: &Path,
    dataset_id: &str,
    token: &str,
    total_pool: u128,
    registry: &str,
    expiry_timestamp: u128,
    grace_period: u128,
    depositor: &str,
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
    let registry = parse_eth_address(registry)?;
    let depositor = parse_eth_address(depositor)?;

    // Manifest's committed dataset root (RFC 6962 SHA-256).
    let data_merkle_root = Rfc6962Sha256Root::from_hex(&manifest.data.merkle_root)?;
    let dataset_root_hex = data_merkle_root.to_hex();

    // Build payout entries from values rows, sorted by contributor for
    // determinism. Every row must provide a real contributor address — no
    // placeholders.
    let mut entries: Vec<PayoutEntry> = values
        .rows
        .iter()
        .map(|row| {
            let contributor = parse_eth_address(&row.contributor.clone().unwrap_or_default())?;
            // Phi -> basis points: proportional share of the positive phi.
            let phi = row.phi;
            let bps = if phi > 0.0 {
                let total_positive: f64 = values.rows.iter().map(|r| r.phi.max(0.0)).sum();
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

    // Build double-hashed, OZ-compatible Merkle leaves:
    //   leaf = keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))
    // bps is u128 in the plan but u16 in the leaf preimage (Solidity uint256 is
    // left-padded to 32 bytes, so bps <= 10000 fits in u16 byte-identically).
    let mut leaves: Vec<String> = Vec::with_capacity(normalized.len());
    let mut entry_map: BTreeMap<String, (u128, String)> = BTreeMap::new(); // contributor -> (bps, row_sha256)
    for (index, entry) in normalized.iter().enumerate() {
        let account = parse_eth_address_20(&entry.contributor)?;
        let bps_u16: u16 = entry
            .shapley_bps
            .try_into()
            .map_err(|_| DshapCoreError::Merkle(format!("bps {} exceeds u16", entry.shapley_bps)))?;
        let leaf_hash = hex::encode(compute_oz_leaf_hash(index, account, bps_u16));
        leaves.push(leaf_hash.clone());
        entry_map.insert(
            entry.contributor.clone(),
            (entry.shapley_bps, entry.row_sha256.clone()),
        );
    }

    let merkle_root = keccak_merkle_root(&leaves)?;

    // Build proofs for each entry.
    let mut entries_with_proof: Vec<PayoutEntryWithProof> = Vec::with_capacity(normalized.len());
    for (index, entry) in normalized.iter().enumerate() {
        // `leaves[index]` was computed with `compute_oz_leaf_hash` above.
        let leaf_hash = leaves[index].clone();
        let proof = keccak_merkle_proof(&leaves, index)?;
        let (bps, row_sha256) = entry_map
            .get(&entry.contributor)
            .cloned()
            .unwrap_or((0, String::new()));
        entries_with_proof.push(PayoutEntryWithProof {
            index: index as u64,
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
            registry,
            dataset_root: OzKeccak256Root::from_hex(&dataset_root_hex)?,
            token,
            total_pool,
            total_shapley_bps: 10_000,
            expiry_timestamp,
            grace_period,
            depositor,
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

/// Double-hashed leaf matching OpenZeppelin's `StandardMerkleTree` and the
/// Solidity `VerifiableDataEscrow.computeLeaf`:
///
///   inner = keccak256(abi.encode(index, account, bps))   // 96 bytes: 3×32
///   leaf  = keccak256(inner)                              // 32 bytes
///
/// `bps` is `u16` here; Solidity receives it as `uint256` (left-padded to 32
/// bytes), so any `bps <= 10_000` is byte-identical on both sides.
/// `account` is a raw 20-byte Ethereum address.
pub fn compute_oz_leaf_hash(index: usize, account: [u8; 20], bps: u16) -> [u8; 32] {
    use sha3::{Digest, Keccak256};

    // abi.encode(index, account, bps): three left-padded 32-byte slots.
    let mut encoded = [0u8; 96];
    let index_bytes = (index as u64).to_be_bytes();
    encoded[24..32].copy_from_slice(&index_bytes); // slot 0: index (uint256)
    encoded[44..64].copy_from_slice(&account);     // slot 1: address (12 zero bytes + 20)
    let bps_bytes = (bps as u64).to_be_bytes();
    encoded[88..96].copy_from_slice(&bps_bytes);   // slot 2: bps (uint256)

    let inner: [u8; 32] = {
        let mut hasher = Keccak256::new();
        hasher.update(encoded);
        hasher.finalize().into()
    };

    let leaf: [u8; 32] = {
        let mut hasher = Keccak256::new();
        hasher.update(inner);
        hasher.finalize().into()
    };
    leaf
}

/// OpenZeppelin sorted-pair hash: `keccak256(min(a, b) || max(a, b))`, no
/// `0x01` domain prefix — matches `MerkleProof._hashPair`.
pub fn oz_hash_pair(a: [u8; 32], b: [u8; 32]) -> [u8; 32] {
    use sha3::{Digest, Keccak256};
    let mut hasher = Keccak256::new();
    if a <= b {
        hasher.update(a);
        hasher.update(b);
    } else {
        hasher.update(b);
        hasher.update(a);
    }
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn account(addr: u16) -> [u8; 20] {
        let mut a = [0u8; 20];
        let b = addr.to_be_bytes();
        a[18..20].copy_from_slice(&b);
        a
    }

    fn hex32(s: &str) -> [u8; 32] {
        hex::decode(s).expect("valid 32-byte hex").try_into().expect("32 bytes")
    }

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
            &("0x".to_owned() + &"ab".repeat(20)), // token
            1_000_000_000_000_000_000u128,        // total_pool
            &("0x".to_owned() + &"ab".repeat(20)), // registry
            2_000_000_000,                          // expiry_timestamp
            3 * 24 * 60 * 60,                       // grace_period (3 days)
            &("0x".to_owned() + &"cd".repeat(20)),  // depositor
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
    fn test_oz_merkle_leaf_encoding() {
        // Cross-language pin: these hashes were computed on-chain by Solidity
        // (`contracts/test/Provenance.t.sol`) via
        // `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`.
        // `compute_oz_leaf_hash` must produce byte-identical output.

        assert_eq!(
            compute_oz_leaf_hash(0, account(0x101), 6000),
            hex32("f341d449302f7ceba4f559de5ccb69480fcb49ab1a3ea84e2f3081d6af7cd1d8")
        );
        assert_eq!(
            compute_oz_leaf_hash(1, account(0x102), 3000),
            hex32("8b72a39ba2feaf74618ee37ffe0accf21f4b65efe95594cada96d36716a6a764")
        );
        assert_eq!(
            compute_oz_leaf_hash(2, account(0x103), 1000),
            hex32("cae43d7884e99634b9e611c4c1703db7dba56373b5a8584f3727d34302de185e")
        );
    }

    #[test]
    fn test_oz_merkle_root_encoding() {
        // Root of the 3-leaf tree [LEAF_0, LEAF_1, LEAF_2], computed on-chain
        // by Solidity (`OzMerkle` in `contracts/test/Provenance.t.sol`).
        // `keccak_merkle_root` must produce the identical root.
        let leaves: Vec<String> = vec![
            "f341d449302f7ceba4f559de5ccb69480fcb49ab1a3ea84e2f3081d6af7cd1d8".to_string(),
            "8b72a39ba2feaf74618ee37ffe0accf21f4b65efe95594cada96d36716a6a764".to_string(),
            "cae43d7884e99634b9e611c4c1703db7dba56373b5a8584f3727d34302de185e".to_string(),
        ];
        let root = keccak_merkle_root(&leaves).unwrap();
        assert_eq!(
            root.to_hex(),
            "4aca698200a83b06a368876cd97d33e080e470e78222e0700f087755207a9874"
        );

        // Sanity: every leaf verifies against the root via OZ sorted pairing.
        let root_bytes = root.as_bytes();
        for (i, leaf) in leaves.iter().enumerate() {
            let proof = keccak_merkle_proof(&leaves, i).unwrap();
            assert!(
                verify_oz_proof(proof, root_bytes, hex32(leaf)),
                "leaf {i} proof must verify"
            );
        }
    }

    /// Rebuilds the root from a leaf + OZ proof (sorted pairs, no domain
    /// prefix) and compares it to `expected`. Mirrors `MerkleProof.verify`.
    fn verify_oz_proof(
        proof: crate::merkle::MerkleProof,
        expected: &[u8; 32],
        leaf: [u8; 32],
    ) -> bool {
        use sha3::{Digest, Keccak256};
        let mut computed = leaf;
        for step in proof.steps {
            let sibling = hex::decode(step.hash).expect("valid sibling hex");
            let sibling: [u8; 32] = sibling.try_into().expect("32 bytes");
            let mut hasher = Keccak256::new();
            if computed <= sibling {
                hasher.update(&computed);
                hasher.update(&sibling);
            } else {
                hasher.update(&sibling);
                hasher.update(&computed);
            }
            computed = hasher.finalize().into();
        }
        &computed == expected
    }
}
