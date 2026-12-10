// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {console2} from "forge-std/console2.sol";
import {PoseidonSolidity} from "./bench/PoseidonSolidity.sol";

/**
 * @notice Two jobs, in this order of importance:
 *
 * 1. **Parity.** `PoseidonSolidity` must produce exactly the digest the Rust
 *    implementation produces for the same inputs. Without this test the gas
 *    baseline would be a strawman measuring a function that computes the wrong
 *    thing — a real hazard in benchmark write-ups, and the reason the baseline
 *    is generated from the same constant table rather than hand-written.
 *
 * 2. **Gas.** Measure it, print it, and let `BENCHMARKS.md` quote the number.
 *
 * The expected digests are the values the Rust side pins:
 *   - `0x0d54e193…1990` is the `light-poseidon` README vector for the field
 *     elements `0x0101…01` and `0x0202…02`
 *     (`crates/dshap-stylus/src/poseidon.rs::pinned_vector_two_inputs`).
 *   - The zero-input digest is pinned here because it is the cheapest
 *     path (`_sbox(0) == 0` short-circuit) and therefore a misleading gas
 *     outlier if quoted alone.
 */
contract PoseidonSolidityTest is Test {
    /// @dev BN254 Fr modulus, for readability at call sites.
    uint256 internal constant P =
        0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001;

    /// @notice Cross-language vector: same inputs the Rust test pins.
    function test_Hash2_MatchesRustPinnedVector() public {
        uint256 a = uint256(bytes32(hex"0101010101010101010101010101010101010101010101010101010101010101"));
        uint256 b = uint256(bytes32(hex"0202020202020202020202020202020202020202020202020202020202020202"));

        uint256 got = PoseidonSolidity.hash2(a, b);
        assertEq(
            bytes32(got),
            bytes32(0x0d54e1938f8a8c1c7deb5e0355f26319207b84fe9ca2ce1b26e735c829821990),
            "Solidity Poseidon disagrees with the Rust implementation"
        );
    }

    /// @notice A non-trivial vector, so parity is not proven on one lucky input.
    /// @dev Values are `keccak256("dshap/poseidon/a")` and
    ///      `keccak256("dshap/poseidon/b")` reduced into the field.
    function test_Hash2_MatchesRustOnKeccakDerivedInputs() public {
        uint256 a = uint256(keccak256("dshap/poseidon/a")) % P;
        uint256 b = uint256(keccak256("dshap/poseidon/b")) % P;

        // Pinned from the Rust implementation; see
        // crates/dshap-stylus/src/poseidon.rs (regenerate with
        // `cargo test -p dshap-stylus -- --nocapture` if the parameter set ever
        // changes, which it must not without a version bump).
        uint256 got = PoseidonSolidity.hash2(a, b);
        assertEq(bytes32(got), bytes32(RUST_VECTOR_KECCAK_INPUTS), "keccak-derived vector mismatch");
    }

    /// @notice The S-box short-circuit must not change results.
    function test_Hash2_ZeroInputsIsNotZero() public {
        uint256 got = PoseidonSolidity.hash2(0, 0);
        assertTrue(got != 0, "Poseidon(0,0) must not collapse to zero");
        assertEq(bytes32(got), bytes32(RUST_VECTOR_ZERO_INPUTS), "zero-input vector mismatch");
    }

    function test_FieldConstantsAreConsistent() public {
        assertEq(PoseidonSolidity.WIDTH, 3);
        assertEq(PoseidonSolidity.FULL_ROUNDS, 8);
        assertEq(PoseidonSolidity.PARTIAL_ROUNDS, 57);
        assertEq(PoseidonSolidity.TOTAL_ROUNDS, 65);
    }

    /// @notice Print the measured cost so `BENCHMARKS.md` can quote it.
    /// @dev Runs with `forge test --match-test test_ReportGas -vv`. Uses
    ///      `-vv` console output rather than a stored number so the benchmark
    ///      document can be regenerated rather than trusted.
    ///
    ///      Three numbers are reported, because one number would hide a choice:
    ///
    ///      * `hash2` — the self-contained baseline, including filling the
    ///        204-word constant table into memory.
    ///      * `tableFill` — just that fill, so the reader can subtract it.
    ///      * `hash2Core` — the permutation with the table already in memory.
    ///        This is the fairest single figure for "what does the arithmetic
    ///        cost", and the one closest to a hand-unrolled contract.
    function test_ReportGas() public {
        uint256 a = uint256(keccak256("dshap/poseidon/a")) % P;
        uint256 b = uint256(keccak256("dshap/poseidon/b")) % P;

        uint256 g0 = gasleft();
        uint256 h = PoseidonSolidity.hash2(a, b);
        uint256 hash2Gas = g0 - gasleft();

        uint256 g1 = gasleft();
        uint256[195] memory ark = PoseidonSolidity._ark();
        uint256[9] memory m = PoseidonSolidity._mds();
        uint256 fillGas = g1 - gasleft();

        uint256 g2 = gasleft();
        uint256 core = PoseidonSolidity.hash2WithTable(a, b, ark, m);
        uint256 coreGas = g2 - gasleft();

        // The decomposition must be consistent, otherwise the three numbers are
        // measuring different things and none of them can be quoted.
        assertEq(h, core, "core and hash2 must agree");
        assertApproxEqRel(hash2Gas, coreGas + fillGas, 0.02e18, "decomposition does not add up");

        console2.log("PoseidonSolidity.hash2 (with table fill) gas:", hash2Gas);
        console2.log("PoseidonSolidity table fill gas:           ", fillGas);
        console2.log("PoseidonSolidity.hash2 core (table warm)  :", coreGas);
    }

    /// @dev Rust-pinned digests, from
    ///      `crates/dshap-stylus/src/poseidon.rs::pinned_vectors_for_solidity_baseline`.
    ///      A mismatch means one language's parameter set, state layout, or round
    ///      schedule drifted — and because the Rust side asserts the same
    ///      literals, the drift cannot be fixed by only editing this file.
    bytes32 internal constant RUST_VECTOR_KECCAK_INPUTS =
        0x1a72f689fce09f16e4cbca7bc0ca663f83b113468f75bacaa70286ad3b53c7c0;
    bytes32 internal constant RUST_VECTOR_ZERO_INPUTS =
        0x2098f5fb9e239eab3ceac3f27b81e481dc3124d55ffed523a839ee8446b64864;
}
