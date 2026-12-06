// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title IDatasetRegistry
 * @dev Minimal interface for the dataset provenance registry.
 *
 * VerifiableDataEscrow depends only on this interface (not the full
 * DatasetRegistry contract) to avoid a circular import, since
 * DatasetRegistry.sol itself imports VerifiableDataEscrow.sol.
 */
interface IDatasetRegistry {
    /**
     * @dev Check whether a dataset's committed root is finalized and safe for
     * claims. A root is finalized when it is not under an active challenge, or
     * when it was challenged but the challenge was rejected. A root whose
     * challenge was upheld is invalidated and must not be paid against.
     * @param datasetId   Dataset identifier
     * @param merkleRoot  The Merkle root the escrow was constructed with
     * @return            True if claims against this root are permitted
     */
    function isRootFinalized(
        bytes32 datasetId,
        bytes32 merkleRoot
    ) external view returns (bool);
}
