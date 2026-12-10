//! BN254 (alt_bn128) scalar field arithmetic, `Fr`.
//!
//! Self-contained Montgomery arithmetic over the 254-bit modulus
//!
//! ```text
//! p = 0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001
//! ```
//!
//! # Why hand-rolled
//!
//! The alternative is pulling `ark-ff` + `ark-bn254` into the Stylus contract.
//! That is roughly 200 KiB of dependencies for four functions, and WASM size is
//! charged on-chain at deploy time. This module is ~200 lines, has no
//! dependencies, and is validated against `ark-ff` in the test suite
//! (`ark-ff` stays a **dev**-dependency only, so it never enters the deployed
//! artifact).
//!
//! # Representation
//!
//! A value is four `u64` limbs, little-endian (`limbs[0]` is the least
//! significant word), stored in **Montgomery form** `a·R mod p` with
//! `R = 2^256`. Conversion happens in `from_u64` / `to_canonical_limbs` via a
//! single Montgomery multiplication, which is why `ZERO` and `ONE` are written
//! through `R`.
//!
//! # Invariants
//!
//! Every `Fr` produced by this module satisfies `value < p` in canonical form.
//! Addition and subtraction renormalise immediately, so the invariant holds
//! after every operation and callers never have to normalise by hand.

/// BN254 Fr modulus, little-endian limbs.
pub const MODULUS: [u64; 4] = [
    0x43e1_f593_f000_0001,
    0x2833_e848_79b9_7091,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];

/// `-p⁻¹ mod 2^64`, required by Montgomery reduction.
///
/// Derived at compile time from `MODULUS[0]` by Newton iteration, so it cannot
/// drift out of sync with the modulus.
const N0: u64 = neg_inv_mod_2_64(MODULUS[0]);

/// Compile-time modular inverse of `m` (odd) modulo `2^64`, negated.
const fn neg_inv_mod_2_64(m: u64) -> u64 {
    // Newton iteration: x ← x·(2 − m·x) doubles the number of correct bits.
    // Starting from x = m gives 3 correct bits, so six steps suffice for 64.
    let mut x = m;
    let mut i = 0;
    while i < 6 {
        x = x.wrapping_mul(2u64.wrapping_sub(m.wrapping_mul(x)));
        i += 1;
    }
    x.wrapping_neg()
}

/// Little-endian limb comparison: `true` when `a >= b`.
const fn ge(a: &[u64; 4], b: &[u64; 4]) -> bool {
    let mut i = 4;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

/// `a - b` with wrapping borrow, assuming `a >= b`.
const fn sub_limbs(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut r = [0u64; 4];
    let mut borrow = 0u64;
    let mut i = 0;
    while i < 4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        r[i] = d2;
        borrow = (b1 as u64) | (b2 as u64);
        i += 1;
    }
    r
}

/// Conditional subtraction of `p`, i.e. `a mod p` for `a < 2p`.
const fn renormalize(a: [u64; 4]) -> [u64; 4] {
    if ge(&a, &MODULUS) {
        sub_limbs(&a, &MODULUS)
    } else {
        a
    }
}

/// `2a mod p`, used to build the Montgomery constants at compile time.
const fn dbl_mod(a: [u64; 4]) -> [u64; 4] {
    let mut r = [0u64; 4];
    let mut carry = 0u64;
    let mut i = 0;
    while i < 4 {
        r[i] = (a[i] << 1) | carry;
        carry = a[i] >> 63;
        i += 1;
    }
    // `a < p < 2^254`, so `2a < 2^255` never overflows 256 bits.
    debug_assert!(carry == 0);
    renormalize(r)
}

/// `R mod p` where `R = 2^256`: start from 1 and double 256 times.
const ONE_MONT: [u64; 4] = {
    let mut x = [1u64, 0, 0, 0];
    let mut i = 0;
    while i < 256 {
        x = dbl_mod(x);
        i += 1;
    }
    x
};

/// `R² mod p`, the multiplier that takes a canonical value into Montgomery form.
const R2: [u64; 4] = {
    let mut x = ONE_MONT;
    let mut i = 0;
    while i < 256 {
        x = dbl_mod(x);
        i += 1;
    }
    x
};

/// An element of BN254 Fr in Montgomery form.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Fr(pub [u64; 4]);

// These are inherent methods rather than `std::ops` impls because every one of
// them is called from `const fn` initialisers, and operator traits are not
// `const` on stable Rust. Keeping them inherent is what lets `ONE_MONT`, `R2`
// and the round constants be derived at compile time instead of at runtime.
#[allow(clippy::should_implement_trait)]
impl Fr {
    pub const ZERO: Fr = Fr([0, 0, 0, 0]);
    /// One in Montgomery form, i.e. `R mod p`.
    pub const ONE: Fr = Fr(ONE_MONT);

    /// Embed a `u64`. Always exact: `u64::MAX < p`.
    pub const fn from_u64(v: u64) -> Fr {
        Fr(mont_mul(&[v, 0, 0, 0], &R2))
    }

    /// Convert canonical little-endian limbs into Montgomery form.
    ///
    /// Callers must pass a value `< p`; the constant tables are asserted to be
    /// in range by `poseidon::tests::constants_match_reference_library`.
    pub const fn from_canonical_limbs(limbs: [u64; 4]) -> Fr {
        Fr(mont_mul(&limbs, &R2))
    }

    /// Interpret 32 big-endian bytes as a field element, reducing modulo `p`.
    ///
    /// For values already `< p` (every hash output) the reduction is a no-op.
    pub fn from_be_bytes(bytes: &[u8; 32]) -> Fr {
        let mut limbs = [0u64; 4];
        let mut i = 0;
        while i < 4 {
            // Limb 3 is the most significant, so read the byte stream in order.
            let start = (3 - i) * 8;
            let mut w = 0u64;
            let mut b = 0;
            while b < 8 {
                w = (w << 8) | bytes[start + b] as u64;
                b += 1;
            }
            limbs[i] = w;
            i += 1;
        }
        // 2^256 / p < 4, so at most three conditional subtractions are needed.
        while ge(&limbs, &MODULUS) {
            limbs = sub_limbs(&limbs, &MODULUS);
        }
        Fr(mont_mul(&limbs, &R2))
    }

    /// Strict 32-byte big-endian decode that **rejects** non-canonical values.
    ///
    /// `from_be_bytes` reduces modulo `p`, which is what you want for hash
    /// outputs but is a malleability bug for anything an adversary supplies: two
    /// distinct byte strings would then denote the same field element. This
    /// variant returns `None` when the input is `>= p`, so on-chain verifiers can
    /// reject such encodings outright.
    pub fn try_from_be_bytes(bytes: &[u8; 32]) -> Option<Fr> {
        let mut limbs = [0u64; 4];
        let mut i = 0;
        while i < 4 {
            let start = (3 - i) * 8;
            let mut w = 0u64;
            let mut b = 0;
            while b < 8 {
                w = (w << 8) | bytes[start + b] as u64;
                b += 1;
            }
            limbs[i] = w;
            i += 1;
        }
        if ge(&limbs, &MODULUS) {
            return None;
        }
        Some(Fr(mont_mul(&limbs, &R2)))
    }

    /// Canonical (non-Montgomery) 32-byte big-endian encoding.
    pub fn to_be_bytes(self) -> [u8; 32] {
        let c = self.to_canonical_limbs();
        let mut out = [0u8; 32];
        let mut i = 0;
        while i < 4 {
            let start = (3 - i) * 8;
            let mut b = 0;
            while b < 8 {
                out[start + b] = (c[i] >> (8 * (7 - b))) as u8;
                b += 1;
            }
            i += 1;
        }
        out
    }

    /// Canonical little-endian limbs (`self · R⁻¹ mod p`).
    pub const fn to_canonical_limbs(self) -> [u64; 4] {
        mont_reduce_wide(mul_wide(&self.0, &[1, 0, 0, 0]))
    }

    pub fn is_zero(&self) -> bool {
        self.0 == [0, 0, 0, 0]
    }

    pub fn add(self, other: Fr) -> Fr {
        let mut r = [0u64; 4];
        let mut carry = 0u64;
        let mut i = 0;
        while i < 4 {
            let (s1, c1) = self.0[i].overflowing_add(other.0[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            r[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
            i += 1;
        }
        // Both operands are < p < 2^254, so the sum is < 2^255: no carry out.
        debug_assert!(carry == 0);
        Fr(renormalize(r))
    }

    pub fn sub(self, other: Fr) -> Fr {
        if ge(&self.0, &other.0) {
            Fr(sub_limbs(&self.0, &other.0))
        } else {
            // Wrap around the modulus: p - (other - self).
            let diff = sub_limbs(&other.0, &self.0);
            Fr(sub_limbs(&MODULUS, &diff))
        }
    }

    pub fn mul(self, other: Fr) -> Fr {
        Fr(mont_mul(&self.0, &other.0))
    }

    pub fn square(self) -> Fr {
        self.mul(self)
    }

    /// `self^5`, the Poseidon S-box. Three multiplications, no exponentiation loop.
    pub fn pow5(self) -> Fr {
        let x2 = self.square();
        let x4 = x2.square();
        x4.mul(self)
    }
}

/// Full 4x4 → 8 limb schoolbook product.
const fn mul_wide(a: &[u64; 4], b: &[u64; 4]) -> [u64; 8] {
    let mut r = [0u64; 8];
    let mut i = 0;
    while i < 4 {
        let mut carry: u128 = 0;
        let mut j = 0;
        while j < 4 {
            let cur = r[i + j] as u128 + (a[i] as u128) * (b[j] as u128) + carry;
            r[i + j] = cur as u64;
            carry = cur >> 64;
            j += 1;
        }
        // Push the final carry through the remaining high limbs.
        let mut k = i + 4;
        while carry != 0 && k < 8 {
            let cur = r[k] as u128 + carry;
            r[k] = cur as u64;
            carry = cur >> 64;
            k += 1;
        }
        debug_assert!(carry == 0);
        i += 1;
    }
    r
}

/// Montgomery reduction: `t · R⁻¹ mod p` for an 8-limb `t`.
const fn mont_reduce_wide(t: [u64; 8]) -> [u64; 4] {
    let mut wide = [0u64; 9];
    let mut i = 0;
    while i < 8 {
        wide[i] = t[i];
        i += 1;
    }

    let mut i = 0;
    while i < 4 {
        let m = wide[i].wrapping_mul(N0);
        let mut carry: u128 = 0;
        let mut j = 0;
        while j < 4 {
            let cur = wide[i + j] as u128 + (m as u128) * (MODULUS[j] as u128) + carry;
            wide[i + j] = cur as u64;
            carry = cur >> 64;
            j += 1;
        }
        // Propagate into the limbs above this window (at most one extra limb
        // per iteration, but loop defensively so carry chains stay correct).
        let mut k = i + 4;
        let mut c = carry as u64;
        while c != 0 && k < 9 {
            let cur = wide[k] as u128 + c as u128;
            wide[k] = cur as u64;
            c = (cur >> 64) as u64;
            k += 1;
        }
        i += 1;
    }

    let mut r = [wide[4], wide[5], wide[6], wide[7]];
    // The reduction leaves a value < 2p; a 2^256 limb means it exceeded the
    // 256-bit window, in which case subtracting p once is the correct fix.
    if wide[8] != 0 {
        r = sub_limbs(&r, &MODULUS);
    }
    renormalize(r)
}

/// Montgomery multiplication: `a · b · R⁻¹ mod p`.
const fn mont_mul(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    mont_reduce_wide(mul_wide(a, b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn be(hex: &str) -> Fr {
        let mut bytes = [0u8; 32];
        let s = hex.trim_start_matches("0x");
        let padded = format!("{:0>64}", s);
        for i in 0..32 {
            bytes[i] = u8::from_str_radix(&padded[i * 2..i * 2 + 2], 16).unwrap();
        }
        Fr::from_be_bytes(&bytes)
    }

    /// Canonical big-endian bytes for a limb array, so tests do not each
    /// re-derive the byte order.
    fn limbs_to_be_bytes(limbs: [u64; 4]) -> [u8; 32] {
        let mut bytes = [0u8; 32];
        for (i, limb) in limbs.iter().enumerate() {
            let start = (3 - i) * 8;
            bytes[start..start + 8].copy_from_slice(&limb.to_be_bytes());
        }
        bytes
    }

    /// Pin the modulus itself. Written as a single contiguous hex literal and
    /// split into limbs here, so the two representations are derived
    /// independently rather than copy-pasted.
    #[test]
    fn modulus_constant_matches_hex_literal() {
        const P_HEX: &str = "30644e72e131a029b85045b68181585d\
                              2833e84879b9709143e1f593f0000001";
        let hex: String = P_HEX.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(hex.len(), 64, "modulus must be 256 bits of hex");

        let mut limbs = [0u64; 4];
        for (i, limb) in limbs.iter_mut().enumerate() {
            // Limb 0 is least significant, so take the last 16 hex chars first.
            let end = 64 - i * 16;
            let start = end - 16;
            *limb = u64::from_str_radix(&hex[start..end], 16).unwrap();
        }
        assert_eq!(limbs, MODULUS);

        // And the decimal form from the BN254 spec, as a second witness.
        const P_DECIMAL: &str =
            "21888242871839275222246405745257275088548364400416034343698204186575808495617";
        let mut acc = [0u8; 32];
        let mut digits: Vec<u8> = P_DECIMAL.bytes().map(|b| b - b'0').collect();
        while !digits.is_empty() {
            let mut rem = 0u32;
            let mut next = Vec::with_capacity(digits.len());
            for d in digits.iter() {
                let cur = rem * 10 + *d as u32;
                let q = cur / 256;
                rem = cur % 256;
                if !next.is_empty() || q != 0 {
                    next.push(q as u8);
                }
            }
            acc.rotate_right(1);
            acc[0] = rem as u8;
            digits = next;
        }

        let mut dec_limbs = [0u64; 4];
        for (i, limb) in dec_limbs.iter_mut().enumerate() {
            let start = (3 - i) * 8;
            *limb = u64::from_be_bytes(acc[start..start + 8].try_into().unwrap());
        }
        assert_eq!(dec_limbs, MODULUS);
    }

    #[test]
    fn add_sub_mul_identities() {
        let a = be("0x1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef");
        let b = be("0x0fedcba9876543210fedcba9876543210fedcba9876543210fedcba987654321");
        assert_eq!(a.add(b).sub(b), a);
        assert_eq!(a.mul(Fr::ONE), a);
        assert_eq!(a.mul(Fr::ZERO), Fr::ZERO);
        assert_eq!(a.add(Fr::ZERO), a);
        // (a + b)^2 = a^2 + 2ab + b^2
        let lhs = a.add(b).square();
        let rhs = a.square().add(a.mul(b).mul(Fr::from_u64(2))).add(b.square());
        assert_eq!(lhs, rhs);
    }

    #[test]
    fn sub_wraps_across_zero() {
        let a = Fr::from_u64(3);
        let b = Fr::from_u64(5);
        // 3 - 5 = p - 2
        let expected = Fr::ZERO.sub(Fr::from_u64(2));
        assert_eq!(a.sub(b), expected);
    }

    #[test]
    fn byte_roundtrip_is_canonical() {
        let a = be("0x2a");
        assert_eq!(a.to_be_bytes()[31], 42);
        assert_eq!(Fr::from_be_bytes(&a.to_be_bytes()), a);

        let big = be("0x2fffffffffffffffffffffffffffffffffffffffffffffffffffffff00000000");
        assert_eq!(Fr::from_be_bytes(&big.to_be_bytes()), big);
    }

    #[test]
    fn pow5_matches_repeated_multiplication() {
        let x = be("0xdeadbeef");
        let mut acc = Fr::ONE;
        for _ in 0..5 {
            acc = acc.mul(x);
        }
        assert_eq!(x.pow5(), acc);
    }

    #[test]
    fn reducing_overflowing_input_wraps_modulus() {
        // p + 7 encoded as 32 bytes must reduce to 7.
        let mut limbs = MODULUS;
        limbs[0] = limbs[0].wrapping_add(7);
        assert_eq!(Fr::from_be_bytes(&limbs_to_be_bytes(limbs)), Fr::from_u64(7));
    }

    /// Carry and renormalisation stress test. These identities hold in any
    /// commutative ring, so a limb or borrow bug breaks one of them long before
    /// it would be visible in a hash vector.
    #[test]
    fn randomized_ring_identities() {
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut next = || {
            let mut limbs = [0u64; 4];
            for limb in limbs.iter_mut() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *limb = state;
            }
            // Keep the top limb below p's top limb so the value is canonical.
            limbs[3] &= 0x0fff_ffff_ffff_ffff;
            Fr::from_canonical_limbs(limbs)
        };

        for _ in 0..200 {
            let a = next();
            let b = next();
            let c = next();

            assert_eq!(a.add(b), b.add(a), "add commutes");
            assert_eq!(a.mul(b), b.mul(a), "mul commutes");
            assert_eq!(a.mul(b).mul(c), a.mul(b.mul(c)), "mul associates");
            assert_eq!(a.add(b).mul(c), a.mul(c).add(b.mul(c)), "distributes");
            assert_eq!(a.add(b).sub(b), a, "sub inverts add");
            assert_eq!(a.square(), a.mul(a), "square");
            assert_eq!(Fr::from_be_bytes(&a.to_be_bytes()), a, "byte roundtrip");
            assert_eq!(Fr::from_canonical_limbs(a.to_canonical_limbs()), a, "limb roundtrip");
        }
    }

    /// `mul_wide` must produce the full 512-bit product, so the upper half has
    /// to be populated for operands near the top of the field.
    #[test]
    fn mul_wide_populates_upper_half() {
        let a = Fr::from_canonical_limbs([u64::MAX; 4]);
        let b = Fr::from_canonical_limbs([u64::MAX; 4]);
        let wide = mul_wide(&a.0, &b.0);
        assert!(
            wide[4..].iter().any(|limb| *limb != 0),
            "upper half of the 4x4 product is all zeros"
        );
    }
}
