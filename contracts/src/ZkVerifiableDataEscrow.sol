// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {VerifiableDataEscrow} from "./VerifiableDataEscrow.sol";
import {IUltraVerifier} from "./IUltraVerifier.sol";

/**
 * @title ZkVerifiableDataEscrow
 * @notice A `VerifiableDataEscrow` whose claims stay locked until an on-chain
 *         proof attests that `payoutRoot` really was derived from
 *         `datasetRoot`.
 *
 * @dev The parent escrow trusts the operator to publish a payout tree that
 *      matches the committed dataset. That trust is acceptable when the
 *      depositor is the party at risk, but not when a third party funds the
 *      escrow and the operator runs the valuation. This subclass removes the
 *      operator from the trust path for the *derivation* step: the verifier
 *      checks `[datasetRoot, payoutRoot]` and claims open only if it passes.
 *
 * ## Honest scope of the guarantee
 *
 * 1. **There is no circuit for this layout in this repository.** `zk/src/main.nr`
 *    implements the 5-input anonymous-claim circuit (see
 *    `AnonymousClaimEscrow`), not a 2-input `[datasetRoot, payoutRoot]`
 *    derivation proof. Wiring this contract up therefore requires writing and
 *    auditing that circuit. Until then this is an integration point plus a
 *    tested gate, not a working ZK settlement system. Tests use a mock
 *    verifier.
 * 2. The verifier is trusted. A malicious verifier that returns true always
 *    reduces this contract to the parent escrow.
 * 3. The public inputs do not include `address(this)` or `totalBudget`, so one
 *    valid proof can be replayed into any other escrow constructed with the
 *    same `(datasetRoot, payoutRoot)` pair. That is harmless for the payout
 *    tree itself (the same tree pays the same shares from a different budget)
 *    but it means the proof does not bind the funding. Adding
 *    `address(this)`/`totalBudget` to the public inputs is the fix, and it
 *    requires the circuit change in (1).
 */
contract ZkVerifiableDataEscrow is VerifiableDataEscrow {
    IUltraVerifier public immutable verifier;

    /// @notice True once a valid derivation proof has been accepted.
    bool public zkProofVerified;

    event ZkProofVerified(bytes32 indexed datasetRoot, bytes32 indexed payoutRoot);

    error ZkProofNotVerified();
    error InvalidZkProof();
    error AlreadyZkVerified();

    constructor(
        address _registry,
        bytes32 _datasetId,
        bytes32 _datasetRoot,
        bytes32 _payoutRoot,
        address _payoutToken,
        uint256 _totalBudget,
        uint256 _expiryTimestamp,
        uint256 _gracePeriod,
        address _depositor,
        address _verifier
    )
        VerifiableDataEscrow(
            _registry,
            _datasetId,
            _datasetRoot,
            _payoutRoot,
            _payoutToken,
            _totalBudget,
            _expiryTimestamp,
            _gracePeriod,
            _depositor,
            // The ZK variant replaces the Merkle payout proof with a
            // UltraVerifier proof, so the Stylus Merkle verifier is unused here.
            address(0)
        )
    {
        if (_verifier == address(0)) revert ZeroAddress();
        verifier = IUltraVerifier(_verifier);
    }

    /**
     * @notice Verify the proof binding `datasetRoot` to `payoutRoot`.
     * @dev Callable by anyone and only once. The external verifier call is
     *      behind `nonReentrant` because it is attacker-controlled code.
     */
    function verifyShapleyProof(bytes calldata proof) external nonReentrant {
        if (zkProofVerified) revert AlreadyZkVerified();

        bytes32[] memory publicInputs = new bytes32[](2);
        publicInputs[0] = datasetRoot;
        publicInputs[1] = payoutRoot;

        if (!verifier.verify(proof, publicInputs)) revert InvalidZkProof();

        zkProofVerified = true;
        emit ZkProofVerified(datasetRoot, payoutRoot);
    }

    /**
     * @notice Claim, but only after `verifyShapleyProof` has succeeded.
     * @dev No `nonReentrant` here on purpose: the modifier lives on
     *      `super.claim`, and OZ's guard reverts on nested entry.
     */
    function claim(
        uint256 index,
        address account,
        uint256 bps,
        bytes32[] calldata proof
    ) public override {
        if (!zkProofVerified) revert ZkProofNotVerified();
        super.claim(index, account, bps, proof);
    }
}
