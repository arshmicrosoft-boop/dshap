//! Domain-separated cryptographic root types.
//!
//! dshap uses four hash constructions that must never be mixed:
//!
//! | Type | Tree / use | Hash | Domain |
//! |------|-------------|------|--------|
//! | [`Rfc6962Sha256Root`] | Off-chain streaming manifest root | SHA-256 | `0x00` leaf / `0x01` node |
//! | [`Blake3ContentHash`] | Content addressing / row hashing | BLAKE3 | unkeyed hash of row bytes |
//! | [`OzKeccak256Root`] | Solidity escrows (`MerkleProof.sol`) | keccak256 | OpenZeppelin sorted-pair tree |
//! | [`PoseidonBn254Root`] | Noir ZK claim circuit | Poseidon (BN254) | `hash_2` over fixed depth-20 tree |
//!
//! All four are 32 bytes. Passing one where another is expected is the
//! classic multi-hash bug (an off-chain RFC 6962 root fed to an on-chain
//! `MerkleProof.verify` will simply never verify — or worse, a test mocks
//! the check and the mistake ships). These newtypes make that mistake a
//! **compile-time** error instead of a runtime surprise.
//!
//! Serialization is self-describing: [`Display`] and `Serialize` emit
//! `<urn>:0x<64 hex>` (e.g. `rfc6962-sha256:0x…`), and parsing accepts the
//! URN-prefixed form, a bare `0x…`, or bare hex. Mixing a URN from one
//! domain into a parser for another is rejected.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::error::{DshapCoreError, Result};

/// Length in bytes of every hash covered by this module.
pub const ROOT_LEN: usize = 32;

const HEX_LEN: usize = ROOT_LEN * 2;

/// Parse 32 bytes from hex, with optional `0x` prefix and optional URN prefix.
///
/// `expected_urn` is checked when present: `rfc6962-sha256:0x…` parses as an
/// `Rfc6962Sha256Root` but is rejected by [`Blake3ContentHash::from_str`].
fn parse_hex32(input: &str, expected_urn: &str) -> Result<[u8; 32]> {
    let trimmed = input.trim();
    let body = if let Some((scheme, rest)) = trimmed.split_once(':') {
        // Input carried a URN prefix: the scheme must match this type.
        if !scheme.eq_ignore_ascii_case(expected_urn) {
            return Err(DshapCoreError::InvalidInput(format!(
                "URN scheme '{scheme}' does not match expected '{expected_urn}'"
            )));
        }
        rest
    } else {
        trimmed
    };
    let hex_str = body
        .strip_prefix("0x")
        .or_else(|| body.strip_prefix("0X"))
        .unwrap_or(body);
    if hex_str.len() != HEX_LEN {
        return Err(DshapCoreError::InvalidInput(format!(
            "expected {HEX_LEN} hex characters, got {}",
            hex_str.len()
        )));
    }
    let bytes = hex::decode(hex_str)
        .map_err(|e| DshapCoreError::InvalidInput(format!("invalid hex: {e}")))?;
    let mut out = [0u8; ROOT_LEN];
    out.copy_from_slice(&bytes);
    Ok(out)
}

macro_rules! root_type {
    ($(#[$meta:meta])* $name:ident, $urn:literal) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
        pub struct $name([u8; ROOT_LEN]);

        impl $name {
            /// URN scheme for this domain, e.g. `rfc6962-sha256`.
            pub const URN: &'static str = $urn;

            /// Wrap raw bytes as this root.
            pub const fn from_bytes(bytes: [u8; ROOT_LEN]) -> Self {
                Self(bytes)
            }

            /// Borrow the raw bytes.
            pub const fn as_bytes(&self) -> &[u8; ROOT_LEN] {
                &self.0
            }

            /// Lower-case hex, no prefix.
            pub fn to_hex(&self) -> String {
                hex::encode(self.0)
            }

            /// Self-describing URN form: `<urn>:0x<64 hex>`.
            pub fn to_urn(&self) -> String {
                format!("{}:0x{}", Self::URN, self.to_hex())
            }

            /// Parse from a URN string, `0x`-prefixed hex, or bare hex.
            pub fn from_hex(s: &str) -> Result<Self> {
                parse_hex32(s, Self::URN).map(Self)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}(0x{})", stringify!($name), self.to_hex())
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.to_urn())
            }
        }

        impl AsRef<[u8]> for $name {
            fn as_ref(&self) -> &[u8] {
                &self.0
            }
        }

        impl From<[u8; ROOT_LEN]> for $name {
            fn from(bytes: [u8; ROOT_LEN]) -> Self {
                Self(bytes)
            }
        }

        impl FromStr for $name {
            type Err = DshapCoreError;
            fn from_str(s: &str) -> Result<Self> {
                Self::from_hex(s)
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
                serializer.serialize_str(&self.to_urn())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
                let s = String::deserialize(deserializer)?;
                Self::from_hex(&s).map_err(de::Error::custom)
            }
        }
    };
}

root_type! {
    /// Root of an RFC 6962 (Certificate Transparency style) SHA-256 Merkle
    /// tree — the off-chain streaming manifest commitment produced by the
    /// windowed ingestor and by `dshap.manifest.merkle_root`.
    Rfc6962Sha256Root, "rfc6962-sha256"
}

root_type! {
    /// BLAKE3 hash of a row's bytes — content addressing used by
    /// `hash_file_lines` and the Rust fast path. Not a tree root.
    Blake3ContentHash, "blake3"
}

root_type! {
    /// Root of a keccak256 OpenZeppelin `MerkleProof.sol`-compatible tree —
    /// what `DatasetRegistry.sol` / `VerifiableDataEscrow.sol` verify on-chain.
    /// Note the tree shape differs from RFC 6962 (domain-separated
    /// `0x01` nodes vs OZ's leaf-pair hashing); roots are NOT interchangeable.
    OzKeccak256Root, "oz-keccak256"
}

root_type! {
    /// Root of the Poseidon (BN254) depth-20 tree committed in
    /// `zk/src/main.nr` and verified by `ZkVerifiableDataEscrow.sol`.
    PoseidonBn254Root, "zk-poseidon"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> [u8; 32] {
        let mut b = [0u8; 32];
        for (i, byte) in b.iter_mut().enumerate() {
            *byte = i as u8;
        }
        b
    }

    #[test]
    fn urn_roundtrip_all_types() {
        let raw = sample();
        let rfc = Rfc6962Sha256Root::from_bytes(raw);
        let blake = Blake3ContentHash::from_bytes(raw);
        let oz = OzKeccak256Root::from_bytes(raw);
        let zk = PoseidonBn254Root::from_bytes(raw);
        for root in [rfc.to_urn(), blake.to_urn(), oz.to_urn(), zk.to_urn()] {
            assert!(
                root.starts_with("rfc6962-sha256:0x")
                    || root.starts_with("blake3:0x")
                    || root.starts_with("oz-keccak256:0x")
                    || root.starts_with("zk-poseidon:0x")
            );
        }
        assert_eq!(Rfc6962Sha256Root::from_hex(&rfc.to_urn()).unwrap(), rfc);
        assert_eq!(Blake3ContentHash::from_hex(&blake.to_urn()).unwrap(), blake);
        assert_eq!(OzKeccak256Root::from_hex(&oz.to_urn()).unwrap(), oz);
        assert_eq!(PoseidonBn254Root::from_hex(&zk.to_urn()).unwrap(), zk);
    }

    #[test]
    fn cross_type_urn_is_rejected() {
        let rfc = Rfc6962Sha256Root::from_bytes(sample());
        let urn = rfc.to_urn();
        assert!(Blake3ContentHash::from_hex(&urn).is_err());
        assert!(OzKeccak256Root::from_hex(&urn).is_err());
        assert!(PoseidonBn254Root::from_hex(&urn).is_err());
    }

    #[test]
    fn bare_and_prefixed_hex_accepted() {
        let raw = sample();
        let hex = hex::encode(raw);
        assert_eq!(Rfc6962Sha256Root::from_hex(&hex).unwrap().as_bytes(), &raw);
        let prefixed = format!("0x{hex}");
        assert_eq!(
            Rfc6962Sha256Root::from_hex(&prefixed).unwrap().as_bytes(),
            &raw
        );
    }

    #[test]
    fn rejects_garbage() {
        assert!(Rfc6962Sha256Root::from_hex("xyz").is_err());
        assert!(Rfc6962Sha256Root::from_hex(&"ab".repeat(31)).is_err());
        assert!(Rfc6962Sha256Root::from_hex(&"ab".repeat(33)).is_err());
        assert!(PoseidonBn254Root::from_hex("rfc6962-sha256:0x").is_err());
    }

    #[test]
    fn serde_roundtrip() {
        let root = OzKeccak256Root::from_bytes(sample());
        let json = serde_json::to_string(&root).unwrap();
        assert!(json.contains("oz-keccak256:0x"));
        let back: OzKeccak256Root = serde_json::from_str(&json).unwrap();
        assert_eq!(back, root);
        // Wrong-domain JSON payload must not parse.
        let wrong = format!("\"{}\"", Rfc6962Sha256Root::from_bytes(sample()).to_urn());
        assert!(serde_json::from_str::<OzKeccak256Root>(&wrong).is_err());
    }
}
